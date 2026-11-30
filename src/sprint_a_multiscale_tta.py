#!/usr/bin/env python3
"""
Sprint A (Zero-Retraining Localization & mAP@50:95 Sprint on Dataset A 5-Fold OOF):
Tests physically principled multi-scale + horizontal-flip WBF TTA and WBF box-averaging
geometry on locked fixed-epoch `YOLO11m-640 last.pt` + Cluster-Max Pre-NMS + `ConvNeXt-Small Tight` EMA.

Target metric: Official 100-pt Score = 75 * mAP@50:95 + 15 * mAP@50 + 10 * MalAP@50
(evaluated under BOTH exact Ultralytics native `ap_per_class` and COCO 101-pt `eval_det.py`,
plus per-fold consistency across all 5 folds).
"""

import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = "/home/stu1/research/isicdm"
sys.path.insert(0, os.path.join(ROOT, "src"))
from eval_det import (
    AP_IOU_THRS,
    compute_class_ap_at_ious,
    compute_iou_matrix,
    evaluate_predictions,
    load_gt_from_splits,
    xywh_norm_to_xyxy_px,
)
from eval_fliplr_tta import (
    cluster_max_2cls,
    extract_raw_prenms_anchors_flipped_batch,
    run_yolo_predict_flipped,
)
from eval_official import eval_ultralytics_native
from eval_prenms_fusion import extract_raw_prenms_anchors_batch
from infer_testB import run_yolo_predict_orig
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
OUT_DIR = os.path.join(ROOT, "outputs", "sprint_a_tta")


def wbf_configurable(view_box_lists, w, h, iou_thr=0.55, coord_power=1.0):
    """
    N-view confidence-weighted box fusion with configurable clustering IoU and
    coordinate weight power (w_i = s_loc_i ** coord_power).
    """
    n_views = len(view_box_lists)
    all_boxes = []
    for v_idx, blist in enumerate(view_box_lists):
        for b in blist:
            all_boxes.append((float(b["s_loc"]), v_idx, b["bbox"], xywh_norm_to_xyxy_px(b["bbox"], w, h)))
    all_boxes.sort(key=lambda x: -x[0])

    clusters = []
    for score, v_idx, bbox, xyxy in all_boxes:
        best_c, best_iou = -1, 0.0
        for ci, cl in enumerate(clusters):
            iou = float(compute_iou_matrix(xyxy[None, :], cl["xyxy"][None, :])[0, 0])
            if iou >= iou_thr and iou > best_iou:
                best_iou, best_c = iou, ci
        if best_c >= 0:
            cl = clusters[best_c]
            cl["items"].append((score, v_idx, bbox))
            ws = np.array([max(it[0], 1e-4) ** coord_power for it in cl["items"]], dtype=np.float64)
            bs = np.array([it[2] for it in cl["items"]], dtype=np.float64)
            avg_b = (ws[:, None] * bs).sum(axis=0) / ws.sum()
            cl["bbox"] = avg_b.tolist()
            cl["xyxy"] = xywh_norm_to_xyxy_px(cl["bbox"], w, h)
        else:
            clusters.append({"items": [(score, v_idx, bbox)], "bbox": list(bbox), "xyxy": xyxy})

    out = []
    for cl in clusters:
        per_view_max = {}
        for score, v_idx, _ in cl["items"]:
            per_view_max[v_idx] = max(per_view_max.get(v_idx, 0.0), score)
        s_loc = sum(per_view_max.values()) / float(n_views)
        xc, yc, bw, bh = cl["bbox"]
        x1 = float(np.clip(xc - bw / 2.0, 0.0, 1.0))
        y1 = float(np.clip(yc - bh / 2.0, 0.0, 1.0))
        x2 = float(np.clip(xc + bw / 2.0, 0.0, 1.0))
        y2 = float(np.clip(yc + bh / 2.0, 0.0, 1.0))
        if (x2 - x1) <= 1e-4 or (y2 - y1) <= 1e-4:
            continue
        bw_c = float(np.clip(x2 - x1, 1e-4, 1.0))
        bh_c = float(np.clip(y2 - y1, 1e-4, 1.0))
        xc_c = float(np.clip(0.5 * (x1 + x2), 0.0, 1.0))
        yc_c = float(np.clip(0.5 * (y1 + y2), 0.0, 1.0))
        out.append({
            "bbox": [xc_c, yc_c, bw_c, bh_c],
            "s_loc": float(np.clip(s_loc, 0.0, 1.0)),
            "n_views_matched": len(per_view_max),
        })
    out.sort(key=lambda x: -x["s_loc"])
    return out[:100]


def get_high_ious(gt_records, pred_map):
    gt_by_img = {fn: [{"cls": g["cls"], "xyxy": xywh_norm_to_xyxy_px(g["bbox"], r["w"], r["h"])} for g in r["gts"]]
                 for fn, r in gt_records.items()}
    pr_by_img = {fn: [{"cls": int(p["cls"]), "conf": float(p["conf"]), "xyxy": xywh_norm_to_xyxy_px(p["bbox"], gt_records[fn]["w"], gt_records[fn]["h"])}
                      for p in pred_map.get(fn, [])] for fn in gt_records}
    ap0 = compute_class_ap_at_ious(gt_by_img, pr_by_img, 0, AP_IOU_THRS)
    ap1 = compute_class_ap_at_ious(gt_by_img, pr_by_img, 1, AP_IOU_THRS)
    return 0.5 * (ap0[0.75] + ap1[0.75]), 0.5 * (ap0[0.85] + ap1[0.85]), 0.5 * (ap0[0.90] + ap1[0.90])


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)
    img_cache = {}
    fold_imgs = {k: [] for k in range(5)}
    with open(SPLITS_CSV, "r") as f:
        for row in csv.DictReader(f):
            fn = row["filename"]
            fold_imgs[int(row["fold"])].append(fn)
            bgr = cv2.imread(os.path.join(IMG_DIR, fn), cv2.IMREAD_COLOR)
            img_cache[fn] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    scales = [576, 608, 640, 672, 704, 768]
    # Cache per-image, per-scale: dedup_o, dedup_f, raw_o, raw_f
    dedup_cache = {fn: {} for fn in gt_records}
    raw_cache = {fn: {} for fn in gt_records}

    print(f"[Step 1] Extracting multi-scale views {scales} x (orig, fliplr) across 5 folds...")
    for fold in range(5):
        f_list = fold_imgs[fold]
        f_paths = [os.path.join(IMG_DIR, fn) for fn in f_list]
        wp = os.path.join(S1_WEIGHTS, f"fold_{fold}", "weights", "last.pt")

        for sz in scales:
            po = run_yolo_predict_orig(wp, f_paths, imgsz=sz, device=0)
            pf = run_yolo_predict_flipped(wp, f_paths, imgsz=sz, device=0)
            for fn in f_list:
                w, h = gt_records[fn]["w"], gt_records[fn]["h"]
                dedup_cache[fn][(sz, "o")] = deduplicate_stage1_boxes(po[fn], w, h, iou_thr=0.55)
                dedup_cache[fn][(sz, "f")] = deduplicate_stage1_boxes(pf[fn], w, h, iou_thr=0.55)

        yolo = YOLO(wp)
        yolo.model.to(device).eval()
        for sz in scales:
            for start in range(0, len(f_list), 16):
                chunk_fns = f_list[start : start + 16]
                chunk_paths = [os.path.join(IMG_DIR, fn) for fn in chunk_fns]
                ro_b = extract_raw_prenms_anchors_batch(yolo, chunk_paths, imgsz=sz, device=device)
                rf_b = extract_raw_prenms_anchors_flipped_batch(yolo, chunk_paths, imgsz=sz, device=device)
                for fn, ro, rf in zip(chunk_fns, ro_b, rf_b):
                    raw_cache[fn][(sz, "o")] = ro
                    raw_cache[fn][(sz, "f")] = rf
        del yolo
        torch.cuda.empty_cache()
        print(f"  Fold {fold} extracted in {time.time() - t0:.1f}s")

    # Define candidate configurations to benchmark on 5-Fold OOF
    configs = [
        ("R3_base_640x2_iou55_p1",        [640],                0.55, 1.0),
        ("640x2_iou65_p1",                [640],                0.65, 1.0),
        ("640x2_iou65_p2",                [640],                0.65, 2.0),
        ("MS4_576_640_iou55_p1",          [576, 640],           0.55, 1.0),
        ("MS4_640_704_iou55_p1",          [640, 704],           0.55, 1.0),
        ("MS6_576_640_704_iou55_p1",      [576, 640, 704],      0.55, 1.0),
        ("MS6_576_640_704_iou65_p2",      [576, 640, 704],      0.65, 2.0),
        ("MS6_608_640_672_iou55_p1",      [608, 640, 672],      0.55, 1.0),
        ("MS6_608_640_672_iou65_p2",      [608, 640, 672],      0.65, 2.0),
        ("MS6_640_704_768_iou55_p1",      [640, 704, 768],      0.55, 1.0),
        ("MS8_576_608_640_672_iou60_p2",  [576, 608, 640, 672], 0.60, 2.0),
    ]

    # Load all 5 Stage 2 models once into CPU/GPU for super-fast evaluation
    s2_models = []
    for fold in range(5):
        ckpt = torch.load(os.path.join(S2_WEIGHTS, f"fold_{fold}_ema.pt"), map_location="cpu", weights_only=False)
        m = SpecialistClassifier("convnext_small.fb_in22k_ft_in1k_384", use_pixel_ar=False).to(device)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        s2_models.append((m, ckpt["ar_mean"], ckpt["ar_std"]))

    results_table = {}
    base_res = None

    print("\n[Step 2] Evaluating multi-scale WBF TTA configurations on 5-Fold OOF...")
    for cname, sc_list, w_iou, c_pow in configs:
        pred_map = {}
        for fold in range(5):
            f_list = fold_imgs[fold]
            fold_items = []
            for fn in f_list:
                w, h = gt_records[fn]["w"], gt_records[fn]["h"]
                views = []
                raw_views = []
                for sz in sc_list:
                    views.append(dedup_cache[fn][(sz, "o")])
                    views.append(dedup_cache[fn][(sz, "f")])
                    raw_views.append(raw_cache[fn][(sz, "o")])
                    raw_views.append(raw_cache[fn][(sz, "f")])
                fused = wbf_configurable(views, w, h, iou_thr=w_iou, coord_power=c_pow)
                for b in fused:
                    c_xyxy = xywh_norm_to_xyxy_px(b["bbox"], w, h)
                    p_dets = []
                    for rxy, rsc in raw_views:
                        p0, p1 = cluster_max_2cls(c_xyxy, rxy, rsc, iou_thr=0.55)
                        p_dets.append(p1 / (p0 + p1 + 1e-8))
                    fold_items.append({"filename": fn, **b, "p_det": float(np.mean(p_dets))})

            m, ar_m, ar_s = s2_models[fold]
            probs = predict_probs(m, fold_items, img_cache, "tight", 384, ar_m, ar_s, device, hflip_tta=True)
            for fn in f_list:
                pred_map[fn] = []
            for b, p_cls in zip(fold_items, probs):
                pf = 0.5 * float(p_cls) + 0.5 * b["p_det"]
                cid = 1 if pf >= 0.50 else 0
                conf = float(b["s_loc"] * (pf if cid == 1 else (1.0 - pf)))
                pred_map[b["filename"]].append({"cls": cid, "bbox": b["bbox"], "conf": conf})

        coco_ev = evaluate_predictions(gt_records, pred_map, op_confs=(0.25,))
        ov = coco_ev["overall"]
        s_coco = 75.0 * ov["mAP50_95"] + 15.0 * ov["mAP50"] + 10.0 * ov["malignant_AP50"]
        ult = eval_ultralytics_native(gt_records, pred_map, min_conf=0.001, max_det=100)
        ap75, ap85, ap90 = get_high_ious(gt_records, pred_map)

        if base_res is None:
            base_res = coco_ev
            pos_folds = "BASE"
        else:
            n_pos = sum(
                1 for k in range(5)
                if coco_ev["per_fold"][str(k)]["mAP50_95"] > base_res["per_fold"][str(k)]["mAP50_95"]
            )
            pos_folds = f"{n_pos}/5"

        results_table[cname] = {
            "ult_score": ult["score_100"],
            "coco_score": s_coco,
            "ult_50_95": ult["mAP50_95"],
            "ult_50": ult["mAP50"],
            "ult_mal50": ult["mal_AP50"],
            "coco_50_95": ov["mAP50_95"],
            "coco_50": ov["mAP50"],
            "coco_mal50": ov["malignant_AP50"],
            "ap75": ap75,
            "ap85": ap85,
            "ap90": ap90,
            "pos_folds_50_95": pos_folds,
            "per_fold_50_95": [round(coco_ev["per_fold"][str(k)]["mAP50_95"], 4) for k in range(5)],
        }
        print(
            f"  {cname:30s} | Ult={ult['score_100']:.3f} (50:95={ult['mAP50_95']:.4f}, 50={ult['mAP50']:.4f}, Mal={ult['mal_AP50']:.4f}) "
            f"| COCO={s_coco:.3f} | AP75/85/90={ap75:.4f}/{ap85:.4f}/{ap90:.4f} | folds+={pos_folds}"
        )
        # Save best candidate predictions if higher than baseline
        if ult["score_100"] > results_table["R3_base_640x2_iou55_p1"]["ult_score"]:
            with open(os.path.join(OUT_DIR, f"oof_{cname}.json"), "w") as f:
                json.dump({"predictions": pred_map}, f)

    with open(os.path.join(OUT_DIR, "sprint_a_summary.json"), "w") as f:
        json.dump(results_table, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s -> {OUT_DIR}/sprint_a_summary.json")


if __name__ == "__main__":
    main()
