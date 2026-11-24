#!/usr/bin/env python3
"""
Round 2 Priority #3 complete 5-fold paired evaluation:
  - Strictly leak-free last.pt (epoch 80) 640 vs 1024 comparison
  - AP@50, AP@75, AP@90, mAP@50:95 (overall, benign, malignant, per-fold)
  - Paired small-lesion (Q1 pixel area) vs larger-lesion IoU & recall comparison
  - Diagnostic check on Fold 3 Imp75=9 anomaly
  - Full leak-free End-to-End Cluster-Max Pre-NMS + Stage 2 Tight (pw=1.0) 50/50 fusion
    on BOTH 640 last.pt and 1024 last.pt!
"""

import csv
import json
import os
import sys

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from ultralytics import YOLO

sys.path.insert(0, "/home/stu1/research/isicdm/src")
from eval_det import (
    compare_reports,
    compute_iou_matrix,
    evaluate_predictions,
    format_report,
    load_gt_from_splits,
    xywh_norm_to_xyxy_px,
)
from eval_prenms_fusion import (
    extract_raw_prenms_anchors_batch,
    fp_at_target_mal_tp,
    get_ap_75_90,
    lesion_status_map,
)
from train_stage2_cls import (
    SpecialistClassifier,
    deduplicate_stage1_boxes,
    predict_probs,
)

SPLITS_CSV = "/home/stu1/research/isicdm/splits/splits_5fold.csv"
IMG_DIR = "/home/stu1/research/isicdm/datasetA_train/images"
LBL_DIR = "/home/stu1/research/isicdm/datasetA_train/labels"
S1_640_LAST = "/home/stu1/research/isicdm/outputs/yolo11m_640_last80"
S1_640_WEIGHTS = "/home/stu1/research/isicdm/outputs/yolo11m_640_v1/weights"
S1_1024_LAST = "/home/stu1/research/isicdm/outputs/yolo11m_1024_last80"
S1_1024_WEIGHTS = "/home/stu1/research/isicdm/outputs/yolo11m_1024_last80/weights"
S2_TIGHT_WEIGHTS = "/home/stu1/research/isicdm/outputs/s2_convnexts_tight/weights"
OUT_DIR = "/home/stu1/research/isicdm/outputs/r2_640_vs_1024"


def run_cluster_prenms_fusion(s1_pred_dir, s1_weights_dir, imgsz, gt_records, img_cache, device):
    """
    Zero-leakage End-to-End Cluster-Max Pre-NMS + Stage 2 Tight (pw=1.0) 50/50 fusion
    using strictly last.pt (Stage 1) and fixed-epoch EMA (Stage 2).
    """
    fold_imgs = {k: [] for k in range(5)}
    with open(SPLITS_CSV, "r") as f:
        for row in csv.DictReader(f):
            fold_imgs[int(row["fold"])].append(row["filename"])

    with open(os.path.join(s1_pred_dir, "oof_preds.json")) as f:
        s1_preds = json.load(f)["predictions"]

    preds_agnms = {}
    preds_fused = {}
    box_scores_all = {}

    for fold in range(5):
        f_list = fold_imgs[fold]
        # 1. Deduplicate Stage 1 boxes & extract cluster-max pre-NMS 2-class scores from last.pt
        yolo = YOLO(os.path.join(s1_weights_dir, f"fold_{fold}", "weights", "last.pt"))
        yolo.model.to(device).eval()

        fold_box_items = []
        for start in range(0, len(f_list), 16):
            chunk_fns = f_list[start : start + 16]
            chunk_paths = [os.path.join(IMG_DIR, fn) for fn in chunk_fns]
            batch_raw = extract_raw_prenms_anchors_batch(yolo, chunk_paths, imgsz=imgsz, device=device)

            for fn, (raw_xyxy, raw_scores) in zip(chunk_fns, batch_raw):
                rec = gt_records[fn]
                w, h = rec["w"], rec["h"]
                dedup = deduplicate_stage1_boxes(s1_preds.get(fn, []), w, h, iou_thr=0.55)
                preds_agnms[fn] = [
                    {"cls": b["det_cls"], "bbox": b["bbox"], "conf": b["det_conf"]} for b in dedup
                ]
                for b in dedup:
                    c_xyxy = xywh_norm_to_xyxy_px(b["bbox"], w, h)
                    ious = compute_iou_matrix(c_xyxy[None, :], raw_xyxy)[0]
                    mask = ious >= 0.55
                    if mask.any():
                        cl_p0 = float(raw_scores[mask, 0].max())
                        cl_p1 = float(raw_scores[mask, 1].max())
                    else:
                        bi = int(np.argmax(ious))
                        cl_p0, cl_p1 = float(raw_scores[bi, 0]), float(raw_scores[bi, 1])
                    b["cl_raw_p0"] = cl_p0
                    b["cl_raw_p1"] = cl_p1
                    b["p_det_cl_raw"] = float(cl_p1 / (cl_p0 + cl_p1 + 1e-8))
                    fold_box_items.append({"filename": fn, **b})

        del yolo
        torch.cuda.empty_cache()

        # 2. Score all deduplicated boxes with Fold k Stage 2 Tight EMA checkpoint
        ckpt = torch.load(os.path.join(S2_TIGHT_WEIGHTS, f"fold_{fold}_ema.pt"), map_location="cpu", weights_only=False)
        model = SpecialistClassifier("convnext_small.fb_in22k_ft_in1k_384", use_pixel_ar=False).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        probs = predict_probs(
            model,
            fold_box_items,
            img_cache,
            crop_mode="tight",
            img_size=384,
            ar_mean=ckpt["ar_mean"],
            ar_std=ckpt["ar_std"],
            device=device,
            hflip_tta=True,
        )
        del model
        torch.cuda.empty_cache()

        for fn in f_list:
            preds_fused[fn] = []
            box_scores_all[fn] = []
        for b, p_cls in zip(fold_box_items, probs):
            fn = b["filename"]
            p_cls_f = float(p_cls)
            p_fuse = 0.5 * p_cls_f + 0.5 * b["p_det_cl_raw"]
            cls_pred = 1 if p_fuse >= 0.50 else 0
            conf_final = float(b["s_loc"] * (p_fuse if cls_pred == 1 else (1.0 - p_fuse)))
            preds_fused[fn].append({"cls": cls_pred, "bbox": b["bbox"], "conf": conf_final})
            box_scores_all[fn].append({**b, "p_mal_cls": p_cls_f, "p_fuse": float(p_fuse)})

    return s1_preds, preds_agnms, preds_fused, box_scores_all


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)
    img_cache = {}
    for fn in sorted(gt_records.keys()):
        bgr = cv2.imread(os.path.join(IMG_DIR, fn), cv2.IMREAD_COLOR)
        img_cache[fn] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    print("Running leak-free Cluster-Max Pre-NMS + Stage 2 Tight fusion on 640 last.pt...")
    p640_raw, p640_ag, p640_fuse, bs640 = run_cluster_prenms_fusion(
        S1_640_LAST, S1_640_WEIGHTS, 640, gt_records, img_cache, device
    )
    print("Running leak-free Cluster-Max Pre-NMS + Stage 2 Tight fusion on 1024 last.pt...")
    p1024_raw, p1024_ag, p1024_fuse, bs1024 = run_cluster_prenms_fusion(
        S1_1024_LAST, S1_1024_WEIGHTS, 1024, gt_records, img_cache, device
    )

    print("\n================ FULL 5-FOLD LEAK-FREE LAST.PT COMPARISON (N=637) ================")
    print(f"{'Model':28s} | {'mAP50':6s} | {'mAP5095':7s} | {'mAP75':6s} | {'mAP90':6s} | {'Mal50':6s} | {'Mal75':6s} | {'Mal90':6s} | {'MalP':6s} | {'MalR':6s} | {'TP/FP/FN':10s} | {'FP@120':6s}")
    print("-" * 135)
    evals = {}
    for name, pr in [
        ("640 last.pt (raw)", p640_raw),
        ("1024 last.pt (raw)", p1024_raw),
        ("640 last.pt (AgNMS)", p640_ag),
        ("1024 last.pt (AgNMS)", p1024_ag),
        ("640 last.pt + E_cl_prenms", p640_fuse),
        ("1024 last.pt + E_cl_prenms", p1024_fuse),
    ]:
        ev = evaluate_predictions(gt_records, pr, op_confs=(0.25, 0.50))
        evals[name] = ev
        ov = ev["overall"]
        m = ov["operating_points"]["0.25"]["malignant"]
        d = get_ap_75_90(gt_records, pr)
        fp120, _ = fp_at_target_mal_tp(gt_records, pr, 120)
        print(
            f"{name:28s} | {ov['mAP50']:.4f} | {ov['mAP50_95']:.4f}  | {d['mAP75']:.4f} | {d['mAP90']:.4f} | "
            f"{ov['malignant_AP50']:.4f} | {d['mal_AP75']:.4f} | {d['mal_AP90']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['tp']:3d}/{m['fp']:2d}/{m['fn']:2d}  | {str(fp120):6s}"
        )

    print("\n--- Per-Fold Raw: 1024 last.pt vs 640 last.pt ---")
    print(compare_reports(evals["640 last.pt (raw)"], evals["1024 last.pt (raw)"], op_key="0.25"))

    print("\n--- Per-Fold Fused: (1024 last.pt + E_cl_prenms) vs (640 last.pt + E_cl_prenms) ---")
    print(compare_reports(evals["640 last.pt + E_cl_prenms"], evals["1024 last.pt + E_cl_prenms"], op_key="0.25"))

    # Per-fold AP@75 & AP@90 for raw 640 vs 1024
    print("\n=== PER-FOLD AP@75 & AP@90 (640 last.pt vs 1024 last.pt RAW) ===")
    for fold in range(5):
        sub_gt = {k: v for k, v in gt_records.items() if v["fold"] == fold}
        d6 = get_ap_75_90(sub_gt, {k: p640_raw[k] for k in sub_gt})
        d10 = get_ap_75_90(sub_gt, {k: p1024_raw[k] for k in sub_gt})
        print(
            f"  Fold {fold}: mAP75 {d6['mAP75']:.4f} -> {d10['mAP75']:.4f} ({d10['mAP75']-d6['mAP75']:+.4f}) | "
            f"mAP90 {d6['mAP90']:.4f} -> {d10['mAP90']:.4f} ({d10['mAP90']-d6['mAP90']:+.4f}) | "
            f"MalAP75 {d6['mal_AP75']:.4f} -> {d10['mal_AP75']:.4f} | MalAP90 {d6['mal_AP90']:.4f} -> {d10['mal_AP90']:.4f}"
        )

    # Paired small-lesion vs larger-lesion IoU & recall analysis across ALL 637 images
    areas = {fn: (rec["gts"][0]["bbox"][2] * rec["w"]) * (rec["gts"][0]["bbox"][3] * rec["h"]) for fn, rec in gt_records.items()}
    q25 = np.percentile(list(areas.values()), 25)
    q50 = np.percentile(list(areas.values()), 50)

    def best_iou_map(pr, conf_thr=0.25):
        out = {}
        for fn, rec in gt_records.items():
            g_xyxy = xywh_norm_to_xyxy_px(rec["gts"][0]["bbox"], rec["w"], rec["h"])
            ps = [p for p in pr.get(fn, []) if p["conf"] >= conf_thr]
            if not ps:
                out[fn] = 0.0
            else:
                out[fn] = float(compute_iou_matrix(np.array([xywh_norm_to_xyxy_px(p["bbox"], rec["w"], rec["h"]) for p in ps]), g_xyxy[None, :]).max())
        return out

    iou640 = best_iou_map(p640_raw, 0.25)
    iou1024 = best_iou_map(p1024_raw, 0.25)

    print(f"\n=== PAIRED LESION-SIZE LOCALIZATION ANALYSIS (N=637, @conf>=0.25, Q1<={q25:.0f} px^2) ===")
    for label, cond in [
        (f"Small  (Q1 <= {q25:.0f} px^2)", lambda fn: areas[fn] <= q25),
        (f"Medium (Q2 {q25:.0f}-{q50:.0f})", lambda fn: q25 < areas[fn] <= q50),
        (f"Large  (Q3-Q4 > {q50:.0f})", lambda fn: areas[fn] > q50),
        ("ALL 637", lambda fn: True),
        ("ALL Fold 3 (n=128)", lambda fn: gt_records[fn]["fold"] == 3),
    ]:
        fns = [fn for fn in sorted(gt_records) if cond(fn)]
        a6 = np.array([iou640[fn] for fn in fns])
        a10 = np.array([iou1024[fn] for fn in fns])
        better = int((a10 > a6 + 0.01).sum())
        worse = int((a10 < a6 - 0.01).sum())
        print(
            f"  {label:28s} (n={len(fns):3d}): medIoU {np.median(a6):.4f}->{np.median(a10):.4f} | "
            f"meanIoU {np.mean(a6):.4f}->{np.mean(a10):.4f} | "
            f"R@75 {100*(a6>=0.75).mean():.1f}%->{100*(a10>=0.75).mean():.1f}% | "
            f"R@90 {100*(a6>=0.90).mean():.1f}%->{100*(a10>=0.90).mean():.1f}% | "
            f"paired(>1%): +{better}/-{worse}"
        )

    # Diagnostic on Fold 3 Imp75=9 anomaly: inspect mean/median IoU and worst IoU drops in Fold 3!
    f3_drops = sorted([(iou1024[fn] - iou640[fn], fn, gt_records[fn]["gts"][0]["cls"], iou640[fn], iou1024[fn], gt_records[fn]["w"], gt_records[fn]["h"]) for fn in gt_records if gt_records[fn]["fold"] == 3])
    print("\n=== FOLD 3 WORST 10 IoU DROPS (1024 last.pt - 640 last.pt) ===")
    for diff, fn, c, i6, i10, w, h in f3_drops[:10]:
        print(f"  {fn:20s} cls={c} ({w}x{h}) | IoU 640={i6:.3f} -> 1024={i10:.3f} (Δ={diff:+.3f})")

    # Save fused predictions for downstream inspection
    with open(os.path.join(OUT_DIR, "oof_preds_640_last80_e_cl_prenms.json"), "w") as f:
        json.dump({"meta": {"name": "640_last80_E_cl_prenms"}, "predictions": p640_fuse}, f, indent=2)
    with open(os.path.join(OUT_DIR, "oof_preds_1024_last80_e_cl_prenms.json"), "w") as f:
        json.dump({"meta": {"name": "1024_last80_E_cl_prenms"}, "predictions": p1024_fuse}, f, indent=2)


if __name__ == "__main__":
    main()
