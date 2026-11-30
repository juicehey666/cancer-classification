#!/usr/bin/env python3
"""
Sprint A2 — Decoupled Multi-Scale Box Coordinate Refinement (Zero Extra FP Boxes):
Fixes the trade-off discovered in Sprint A1 where multi-scale WBF boosted AP@75/85/90
by +2% to +4.7% across 5/5 folds, but lost mAP@50 / MalAP@50 due to off-scale `p_det`,
`s_loc` dilution, and extra unmerged duplicate boxes.

Method:
  - Keep R3_Primary's EXACT 640 2-view candidate set, EXACT 640 `s_loc`, and EXACT 640 `p_det_cl_tta`.
  - Refine ONLY each candidate's bounding box coordinates `b*` using high-overlap (`IoU >= match_iou`)
    multi-scale detections (`{576, 640, 704} x {orig, fliplr}`), weighted by `s_loc ** power`.
  - Re-score refined boxes with Stage 2 `ConvNeXt-Small Tight` EMA and evaluate on 5-fold OOF.
"""

import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = "/home/stu1/research/isicdm"
sys.path.insert(0, os.path.join(ROOT, "src"))
from eval_det import (
    compute_iou_matrix,
    evaluate_predictions,
    load_gt_from_splits,
    xywh_norm_to_xyxy_px,
)
from eval_fliplr_tta import run_yolo_predict_flipped
from eval_official import eval_ultralytics_native
from infer_testB import run_yolo_predict_orig
from sprint_a_multiscale_tta import get_high_ious
from train_stage2_cls import (
    SpecialistClassifier,
    deduplicate_stage1_boxes,
    predict_probs,
)

SPLITS_CSV = os.path.join(ROOT, "splits", "splits_5fold.csv")
IMG_DIR = os.path.join(ROOT, "datasetA_train", "images")
LBL_DIR = os.path.join(ROOT, "datasetA_train", "labels")
S1_WEIGHTS = os.path.join(ROOT, "outputs", "yolo11m_640_v1", "weights")
S2_WEIGHTS = os.path.join(ROOT, "outputs", "s2_convnexts_tight", "weights")
R3_SCORES_JSON = os.path.join(ROOT, "outputs", "r3_fliplr_tta", "oof_box_scores_tta.json")
OUT_DIR = os.path.join(ROOT, "outputs", "sprint_a_tta")


def refine_box_coords(base_box, aux_view_lists, w, h, match_iou=0.65, power=1.0, base_mult=2.0):
    """
    Refine `base_box` ([xc, yc, bw, bh] from 640 2-view WBF) using matching boxes from
    `aux_view_lists` (each view contributes at most 1 best matching box with IoU >= match_iou).
    """
    base_xyxy = xywh_norm_to_xyxy_px(base_box["bbox"], w, h)
    w0 = (max(base_box["s_loc"], 1e-4) ** power) * base_mult
    coords = [np.array(base_box["bbox"], dtype=np.float64)]
    weights = [w0]

    for vlist in aux_view_lists:
        best_b, best_iou = None, 0.0
        for ab in vlist:
            axy = xywh_norm_to_xyxy_px(ab["bbox"], w, h)
            iou = float(compute_iou_matrix(base_xyxy[None, :], axy[None, :])[0, 0])
            if iou >= match_iou and iou > best_iou:
                best_iou = iou
                best_b = ab
        if best_b is not None:
            coords.append(np.array(best_b["bbox"], dtype=np.float64))
            weights.append(max(float(best_b["s_loc"]), 1e-4) ** power)

    ws = np.array(weights, dtype=np.float64)
    cs = np.stack(coords, axis=0)
    avg = (ws[:, None] * cs).sum(axis=0) / ws.sum()
    xc, yc, bw, bh = avg.tolist()
    x1 = float(np.clip(xc - bw / 2.0, 0.0, 1.0))
    y1 = float(np.clip(yc - bh / 2.0, 0.0, 1.0))
    x2 = float(np.clip(xc + bw / 2.0, 0.0, 1.0))
    y2 = float(np.clip(yc + bh / 2.0, 0.0, 1.0))
    bw_c = float(np.clip(x2 - x1, 1e-4, 1.0))
    bh_c = float(np.clip(y2 - y1, 1e-4, 1.0))
    xc_c = float(np.clip(0.5 * (x1 + x2), 0.0, 1.0))
    yc_c = float(np.clip(0.5 * (y1 + y2), 0.0, 1.0))
    return [xc_c, yc_c, bw_c, bh_c]


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)
    with open(R3_SCORES_JSON) as f:
        r3_box_scores = json.load(f)

    img_cache = {}
    fold_imgs = {k: [] for k in range(5)}
    with open(SPLITS_CSV) as f:
        for r in csv.DictReader(f):
            fn = r["filename"]
            fold_imgs[int(r["fold"])].append(fn)
            bgr = cv2.imread(os.path.join(IMG_DIR, fn), cv2.IMREAD_COLOR)
            img_cache[fn] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    aux_scales = [576, 704, 768]
    aux_cache = {fn: {} for fn in gt_records}
    print(f"Extracting auxiliary box-refinement views {aux_scales} x (orig, fliplr)...")
    for fold in range(5):
        f_list = fold_imgs[fold]
        f_paths = [os.path.join(IMG_DIR, fn) for fn in f_list]
        wp = os.path.join(S1_WEIGHTS, f"fold_{fold}", "weights", "last.pt")
        for sz in aux_scales:
            po = run_yolo_predict_orig(wp, f_paths, imgsz=sz, device=0)
            pf = run_yolo_predict_flipped(wp, f_paths, imgsz=sz, device=0)
            for fn in f_list:
                w, h = gt_records[fn]["w"], gt_records[fn]["h"]
                aux_cache[fn][(sz, "o")] = deduplicate_stage1_boxes(po[fn], w, h, iou_thr=0.55)
                aux_cache[fn][(sz, "f")] = deduplicate_stage1_boxes(pf[fn], w, h, iou_thr=0.55)

    s2_models = []
    for fold in range(5):
        ckpt = torch.load(os.path.join(S2_WEIGHTS, f"fold_{fold}_ema.pt"), map_location="cpu", weights_only=False)
        m = SpecialistClassifier("convnext_small.fb_in22k_ft_in1k_384", use_pixel_ar=False).to(device)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        s2_models.append((m, ckpt["ar_mean"], ckpt["ar_std"]))

    specs = [
        ("R3_Exact_Baseline",             [],           0.65, 1.0, False),
        ("Decoupled_640+704_iou65_p1",    [704],        0.65, 1.0, True),
        ("Decoupled_640+704_iou70_p2",    [704],        0.70, 2.0, True),
        ("Decoupled_576+640+704_iou65_p1",[576, 704],   0.65, 1.0, True),
        ("Decoupled_576+640+704_iou65_p2",[576, 704],   0.65, 2.0, True),
        ("Decoupled_576+640+704_keepS2",  [576, 704],   0.65, 2.0, False),
        ("Decoupled_640+704+768_iou65_p2",[704, 768],   0.65, 2.0, True),
    ]

    base_ev = None
    out_summary = {}
    print("\n=== Decoupled Multi-Scale Coordinate Refinement (5-Fold OOF) ===")
    for name, scs, miou, pw, rescore_s2 in specs:
        pred_map = {}
        for fold in range(5):
            f_list = fold_imgs[fold]
            fold_items = []
            for fn in f_list:
                w, h = gt_records[fn]["w"], gt_records[fn]["h"]
                aux_lists = []
                for sz in scs:
                    aux_lists.append(aux_cache[fn][(sz, "o")])
                    aux_lists.append(aux_cache[fn][(sz, "f")])
                for b in r3_box_scores[fn]:
                    new_bbox = refine_box_coords(b, aux_lists, w, h, match_iou=miou, power=pw) if scs else b["bbox"]
                    fold_items.append({
                        "filename": fn,
                        "bbox": new_bbox,
                        "s_loc": b["s_loc"],
                        "p_det_cl_tta": b["p_det_cl_tta"],
                        "orig_p_cls": b["p_mal_cls"],
                    })

            if rescore_s2 and scs:
                m, ar_m, ar_s = s2_models[fold]
                probs = predict_probs(m, fold_items, img_cache, "tight", 384, ar_m, ar_s, device, hflip_tta=True)
            else:
                probs = [it["orig_p_cls"] for it in fold_items]

            for fn in f_list:
                pred_map[fn] = []
            for it, p_cls in zip(fold_items, probs):
                pf = 0.5 * float(p_cls) + 0.5 * it["p_det_cl_tta"]
                cid = 1 if pf >= 0.50 else 0
                conf = float(it["s_loc"] * (pf if cid == 1 else (1.0 - pf)))
                pred_map[it["filename"]].append({"cls": cid, "bbox": it["bbox"], "conf": conf})

        ev = evaluate_predictions(gt_records, pred_map, op_confs=(0.25,))
        ov = ev["overall"]
        s_coco = 75.0 * ov["mAP50_95"] + 15.0 * ov["mAP50"] + 10.0 * ov["malignant_AP50"]
        ult = eval_ultralytics_native(gt_records, pred_map, min_conf=0.001, max_det=100)
        ap75, ap85, ap90 = get_high_ious(gt_records, pred_map)

        if base_ev is None:
            base_ev = ev
            f_str = "BASE"
        else:
            npos = sum(1 for k in range(5) if ev["per_fold"][str(k)]["mAP50_95"] > base_ev["per_fold"][str(k)]["mAP50_95"])
            f_str = f"{npos}/5"

        out_summary[name] = {
            "ult_score": ult["score_100"],
            "coco_score": s_coco,
            "ult_50_95": ult["mAP50_95"],
            "ult_50": ult["mAP50"],
            "ult_mal50": ult["mal_AP50"],
            "ap75": ap75,
            "ap85": ap85,
            "ap90": ap90,
            "folds_pos": f_str,
        }
        print(
            f"  {name:32s} | Ult={ult['score_100']:.3f} (50:95={ult['mAP50_95']:.4f}, 50={ult['mAP50']:.4f}, Mal={ult['mal_AP50']:.4f}) "
            f"| COCO={s_coco:.3f} | AP75/85/90={ap75:.4f}/{ap85:.4f}/{ap90:.4f} | folds+={f_str}"
        )
        if ult["score_100"] > out_summary["R3_Exact_Baseline"]["ult_score"]:
            with open(os.path.join(OUT_DIR, f"oof_{name}.json"), "w") as f:
                json.dump({"predictions": pred_map}, f)

    with open(os.path.join(OUT_DIR, "sprint_a2_decoupled.json"), "w") as f:
        json.dump(out_summary, f, indent=2)
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
