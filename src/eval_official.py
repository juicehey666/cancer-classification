#!/usr/bin/env python3
"""
Official ISICDM 2026 Challenge 2 Scoring Engine Alignment Tool.
Implements exact official 100-point composite formula from official PDF:
    S_algo = 75 * mAP@50:95 + 15 * mAP@50 + 10 * Malignant_AP@50

Evaluates under BOTH:
  1. Standard COCO 101-point AP (eval_det.py, 6-decimal parity with pycocotools)
  2. Exact Ultralytics native `ap_per_class` (all-point AP + max mean-F1 threshold P/R)

Also audits candidate-threshold sensitivity (conf >= 0.001 vs 0.01 vs 0.05 vs Top-1/img)
on Dataset A 5-Fold OOF to verify optimal safe `predictions.csv` export settings.
"""

import json
import os
import sys

import numpy as np
from ultralytics.utils.metrics import ap_per_class

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.eval_det import (
    AP_IOU_THRS,
    compute_iou_matrix,
    evaluate_predictions,
    load_gt_from_splits,
    xywh_norm_to_xyxy_px,
)


def load_pred(rel_path):
    with open(os.path.join(ROOT, rel_path)) as f:
        d = json.load(f)
    return d["predictions"] if "predictions" in d else d


def class_agnostic_nms(pred_map, gt_records, iou_thr=0.55):
    out = {}
    for fn, rec in gt_records.items():
        w, h = rec["w"], rec["h"]
        dets = sorted(pred_map.get(fn, []), key=lambda x: -float(x["conf"]))
        kept, kxy = [], []
        for d in dets:
            xy = xywh_norm_to_xyxy_px(d["bbox"], w, h)
            if kxy and np.max(compute_iou_matrix(xy[None, :], np.array(kxy))[0]) >= iou_thr:
                continue
            kept.append(d)
            kxy.append(xy)
        out[fn] = kept
    return out


def eval_ultralytics_native(gt_records, pred_map, min_conf=0.001, max_det=100):
    """Exact Ultralytics DetMetrics / ap_per_class protocol (10 IoU thresholds, max mean-F1 P/R)."""
    tp_list, conf_list, pred_cls_list, target_cls_list = [], [], [], []

    for fn in sorted(gt_records.keys()):
        rec = gt_records[fn]
        w, h = rec["w"], rec["h"]
        gts = rec["gts"]
        gt_cls = np.array([g["cls"] for g in gts], dtype=np.int64)
        gt_xyxy = np.array([xywh_norm_to_xyxy_px(g["bbox"], w, h) for g in gts], dtype=np.float64) if gts else np.zeros((0, 4))
        target_cls_list.append(gt_cls)

        preds = [p for p in pred_map.get(fn, []) if float(p["conf"]) >= min_conf]
        preds.sort(key=lambda x: -float(x["conf"]))
        preds = preds[:max_det]
        if len(preds) == 0:
            continue

        p_conf = np.array([float(p["conf"]) for p in preds], dtype=np.float64)
        p_cls = np.array([int(p["cls"]) for p in preds], dtype=np.int64)
        p_xyxy = np.array([xywh_norm_to_xyxy_px(p["bbox"], w, h) for p in preds], dtype=np.float64)

        correct = np.zeros((len(preds), len(AP_IOU_THRS)), dtype=bool)
        if len(gt_xyxy) > 0:
            iou_mat = compute_iou_matrix(gt_xyxy, p_xyxy)  # (N_gt, N_pred)
            correct_class = gt_cls[:, None] == p_cls[None, :]
            for ti, thr in enumerate(AP_IOU_THRS):
                matches = np.nonzero((iou_mat >= thr) & correct_class)
                if len(matches[0]) > 0:
                    m = np.stack([matches[0], matches[1], iou_mat[matches[0], matches[1]]], axis=1)
                    if len(m) > 1:
                        m = m[m[:, 2].argsort()[::-1]]
                        m = m[np.unique(m[:, 1], return_index=True)[1]]
                        m = m[m[:, 2].argsort()[::-1]]
                        m = m[np.unique(m[:, 0], return_index=True)[1]]
                    correct[m[:, 1].astype(int), ti] = True

        tp_list.append(correct)
        conf_list.append(p_conf)
        pred_cls_list.append(p_cls)

    tp = np.concatenate(tp_list, axis=0)
    conf = np.concatenate(conf_list, axis=0)
    pred_cls = np.concatenate(pred_cls_list, axis=0)
    target_cls = np.concatenate(target_cls_list, axis=0)

    # Ultralytics ap_per_class returns: tp, fp, p, r, f1, ap, unique_classes, p_curve, r_curve, f1_curve, x, prec_values
    _, _, p, r, f1, ap, ucls, p_c, r_c, f1_c, x_conf, _ = ap_per_class(
        tp, conf, pred_cls, target_cls, plot=False
    )
    # ap shape: (nc, 10) for classes [0, 1]
    ap50 = ap[:, 0]
    ap5095 = ap.mean(axis=1)
    map50 = float(ap50.mean())
    map5095 = float(ap5095.mean())
    mal_ap50 = float(ap50[1])
    score_100 = 75.0 * map5095 + 15.0 * map50 + 10.0 * mal_ap50

    # Ultralytics best mean-F1 threshold
    mean_f1 = f1_c.mean(axis=0)
    best_i = int(np.argmax(mean_f1))
    best_conf = float(x_conf[best_i])
    return {
        "score_100": score_100,
        "mAP50_95": map5095,
        "mAP50": map50,
        "ben_AP50": float(ap50[0]),
        "mal_AP50": mal_ap50,
        "best_f1_conf": best_conf,
        "macro_P_bestF1": float(p.mean()),
        "macro_R_bestF1": float(r.mean()),
        "mal_P_bestF1": float(p[1]),
        "mal_R_bestF1": float(r[1]),
        "ben_P_bestF1": float(p[0]),
        "ben_R_bestF1": float(r[0]),
    }


def filter_preds(pred_map, min_conf=0.001, top_k=100):
    out = {}
    for fn, ps in pred_map.items():
        f = sorted([p for p in ps if float(p["conf"]) >= min_conf], key=lambda x: -float(x["conf"]))[:top_k]
        out[fn] = f
    return out


def main():
    gt_rec = load_gt_from_splits("splits/splits_5fold.csv", "datasetA_train/labels")
    p_r0 = load_pred("outputs/yolo11m_640_last80/oof_preds.json")
    p_r1 = class_agnostic_nms(p_r0, gt_rec, iou_thr=0.55)
    p_r2 = load_pred("outputs/r2_640_vs_1024/oof_preds_640_last80_e_cl_prenms.json")
    p_r3 = load_pred("outputs/r3_fliplr_tta/oof_preds_640_last80_tta_e_cl_prenms.json")

    print("=== OFFICIAL 100-PT FORMULA ALIGNMENT (75*mAP@50:95 + 15*mAP@50 + 10*MalAP@50) ===")
    print("\n[1] COCO 101-pt vs Ultralytics Native All-Point AP (5-Fold OOF, N=637):")
    summary = {}
    for name, pm in [("R0_raw", p_r0), ("R1_AgNMS", p_r1), ("R2_NoTTA", p_r2), ("R3_Primary", p_r3)]:
        coco = evaluate_predictions(gt_rec, pm, op_confs=(0.25,))["overall"]
        s_coco = 75.0 * coco["mAP50_95"] + 15.0 * coco["mAP50"] + 10.0 * coco["malignant_AP50"]
        ult = eval_ultralytics_native(gt_rec, pm, min_conf=0.001, max_det=100)
        summary[name] = {"coco_100": s_coco, "coco": coco, "ultralytics": ult}
        print(
            f"  {name:11s} | COCO-101pt: Score={s_coco:.2f} (50:95={coco['mAP50_95']:.4f}, 50={coco['mAP50']:.4f}, Mal50={coco['malignant_AP50']:.4f})\n"
            f"              | Ultralytics: Score={ult['score_100']:.2f} (50:95={ult['mAP50_95']:.4f}, 50={ult['mAP50']:.4f}, Mal50={ult['mal_AP50']:.4f}) "
            f"| Best-F1@{ult['best_f1_conf']:.3f}: Macro P/R={ult['macro_P_bestF1']:.4f}/{ult['macro_R_bestF1']:.4f}, Mal P/R={ult['mal_P_bestF1']:.4f}/{ult['mal_R_bestF1']:.4f}"
        )

    print("\n[2] Export Filter Sensitivity on R3 Primary (Ultralytics Native Official Score):")
    for tag, mc, tk in [
        ("conf>=0.001, all (max100)", 0.001, 100),
        ("conf>=0.01,  all (max100)", 0.01, 100),
        ("conf>=0.05,  all (max100)", 0.05, 100),
        ("conf>=0.25,  all (max100)", 0.25, 100),
        ("conf>=0.001, top-1/img",    0.001, 1),
        ("conf>=0.001, top-2/img",    0.001, 2),
        ("conf>=0.001, top-3/img",    0.001, 3),
    ]:
        pf = filter_preds(p_r3, min_conf=mc, top_k=tk)
        n_boxes = sum(len(v) for v in pf.values())
        ult = eval_ultralytics_native(gt_rec, pf, min_conf=0.001, max_det=100)
        coco = evaluate_predictions(gt_rec, pf, op_confs=(0.25,))["overall"]
        s_coco = 75.0 * coco["mAP50_95"] + 15.0 * coco["mAP50"] + 10.0 * coco["malignant_AP50"]
        print(
            f"  {tag:26s} (boxes={n_boxes:4d}) | Ult Score={ult['score_100']:.3f} (50:95={ult['mAP50_95']:.4f}, 50={ult['mAP50']:.4f}, Mal={ult['mal_AP50']:.4f}) | COCO Score={s_coco:.3f}"
        )

    out_path = os.path.join(ROOT, "outputs", "r3_audit", "official_score_alignment.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {k: {"coco_100": v["coco_100"], "ultralytics": v["ultralytics"]} for k, v in summary.items()},
            f,
            indent=2,
        )
    print(f"\nSaved official alignment JSON -> {out_path}")


if __name__ == "__main__":
    main()
