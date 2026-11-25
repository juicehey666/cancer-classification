#!/usr/bin/env python3
"""
Reproducible statistical inference for ISICDM 2026 Challenge 2.
Unit of analysis: 625 independent image groups (duplicate/homologous clusters
from splits/splits_5fold.csv; patient ID unavailable and disclosed).

Computes:
  1. Pooled OOF vs 5-Fold Mean +/- SD (ddof=1) for R0, R1, R2, R3 (last.pt).
  2. Exact COCO 101-pt Stratified Group-Cluster Paired Bootstrap (B=3000, seed=2026)
     for R2->R3, R0->R3, and R1->R3 across mAP@50, mAP@50:95, and MalAP@50.
  3. Wilson 95% CIs for operating-point (@conf>=0.25) rates & exact McNemar's tests
     on paired lesion-level correctness and benign FP suppression.
"""

import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

ROOT = "/home/stu1/research/isicdm"
sys.path.insert(0, ROOT)
from src.eval_det import (
    AP_IOU_THRS,
    compute_iou_matrix,
    evaluate_predictions,
    load_gt_from_splits,
    xywh_norm_to_xyxy_px,
)

SPLITS_CSV = os.path.join(ROOT, "splits", "splits_5fold.csv")
LBL_DIR = os.path.join(ROOT, "datasetA_train", "labels")
OUT_JSON = os.path.join(ROOT, "outputs", "r3_audit", "stat_inference_summary.json")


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


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def precompute_class_detections(gt_records, pred_map, group_idx_by_fn, cls_id, min_conf=0.001, max_det=100):
    """
    Precompute per-detection (group_idx, tp_mat[10], fp_mat[10]) sorted by conf descending.
    Since COCO greedy matching operates independently per image and preserves within-image
    confidence ordering, TP/FP labels per detection are exact invariants under image/group weights.
    """
    all_dets = []
    n_groups = max(group_idx_by_fn.values()) + 1
    gt_per_group = np.zeros(n_groups, dtype=np.float64)

    for fn, rec in gt_records.items():
        g_idx = group_idx_by_fn[fn]
        w, h = rec["w"], rec["h"]
        c_gts = [xywh_norm_to_xyxy_px(g["bbox"], w, h) for g in rec["gts"] if g["cls"] == cls_id]
        gboxes = np.array(c_gts, dtype=np.float64) if c_gts else np.zeros((0, 4), dtype=np.float64)
        gt_per_group[g_idx] += len(c_gts)

        preds = [p for p in pred_map.get(fn, []) if int(p["cls"]) == cls_id and float(p["conf"]) >= min_conf]
        preds.sort(key=lambda x: -float(x["conf"]))
        preds = preds[:max_det]

        # Match per IoU threshold within this single image
        matched = np.zeros((len(AP_IOU_THRS), len(c_gts)), dtype=bool)
        for p in preds:
            pbox = xywh_norm_to_xyxy_px(p["bbox"], w, h)
            tp_vec = np.zeros(len(AP_IOU_THRS), dtype=np.float64)
            fp_vec = np.ones(len(AP_IOU_THRS), dtype=np.float64)
            if len(gboxes) > 0:
                ious = compute_iou_matrix(pbox[None, :], gboxes)[0]
                for ti, thr in enumerate(AP_IOU_THRS):
                    ious_unm = np.where(matched[ti], -1.0, ious)
                    bg = int(np.argmax(ious_unm))
                    if ious_unm[bg] >= thr:
                        tp_vec[ti] = 1.0
                        fp_vec[ti] = 0.0
                        matched[ti, bg] = True
            all_dets.append((float(p["conf"]), g_idx, tp_vec, fp_vec))

    all_dets.sort(key=lambda x: -x[0])
    det_groups = np.array([d[1] for d in all_dets], dtype=np.int32)
    tp_mat = np.array([d[2] for d in all_dets], dtype=np.float64)  # (M, 10)
    fp_mat = np.array([d[3] for d in all_dets], dtype=np.float64)  # (M, 10)
    return det_groups, tp_mat, fp_mat, gt_per_group


RECALL_PTS = np.linspace(0.0, 1.0, 101)


def fast_weighted_ap(det_groups, tp_mat, fp_mat, gt_per_group, group_weights):
    """Exact COCO 101-pt AP for all 10 IoU thresholds under integer group multiplicity weights."""
    total_gt = float(np.dot(gt_per_group, group_weights))
    if total_gt <= 0:
        return 0.0, 0.0
    w = group_weights[det_groups]
    mask = w > 0
    if not np.any(mask):
        return 0.0, 0.0
    w_m = w[mask][:, None]  # (K, 1)
    tp_cum = np.cumsum(tp_mat[mask] * w_m, axis=0)
    fp_cum = np.cumsum(fp_mat[mask] * w_m, axis=0)
    rec = tp_cum / total_gt
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    # Reverse cumulative max along axis 0 for envelope
    K = rec.shape[0]
    mrec = np.vstack([np.zeros((1, 10)), rec, np.ones((1, 10))])
    mpre = np.vstack([np.zeros((1, 10)), prec, np.zeros((1, 10))])
    mpre = np.maximum.accumulate(mpre[::-1, :], axis=0)[::-1, :]

    aps = np.zeros(10, dtype=np.float64)
    for ti in range(10):
        idxs = np.searchsorted(mrec[:, ti], RECALL_PTS, side="left")
        aps[ti] = np.mean(mpre[idxs, ti])
    return float(aps[0]), float(np.mean(aps))


def per_image_correctness_at_025(gt_records, pred_map):
    """For each image (1 GT lesion), return (1-to-1 top-matched correct bool, has_mal_fp bool)."""
    correct = {}
    mal_fp = {}
    for fn, rec in gt_records.items():
        w, h = rec["w"], rec["h"]
        g = rec["gts"][0]
        gxy = xywh_norm_to_xyxy_px(g["bbox"], w, h)
        preds = [p for p in pred_map.get(fn, []) if float(p["conf"]) >= 0.25]
        preds.sort(key=lambda x: -float(x["conf"]))

        # 1-to-1 greedy highest-conf match to GT at IoU >= 0.50 (matches eval_det CM)
        matched_cls = None
        for p in preds:
            pxy = xywh_norm_to_xyxy_px(p["bbox"], w, h)
            iou = compute_iou_matrix(pxy[None, :], gxy[None, :])[0, 0]
            if iou >= 0.50:
                matched_cls = int(p["cls"])
                break
        correct[fn] = (matched_cls == g["cls"])

        # Whether this image has >=1 malignant FP @0.25
        has_mfp = False
        mal_gt_taken = False
        for p in preds:
            if int(p["cls"]) != 1:
                continue
            pxy = xywh_norm_to_xyxy_px(p["bbox"], w, h)
            iou = compute_iou_matrix(pxy[None, :], gxy[None, :])[0, 0]
            if g["cls"] == 1 and iou >= 0.50 and not mal_gt_taken:
                mal_gt_taken = True
            else:
                has_mfp = True
        mal_fp[fn] = has_mfp
    return correct, mal_fp


def main():
    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)
    rows = []
    with open(SPLITS_CSV) as f:
        for r in csv.DictReader(f):
            rows.append(r)

    # Map 625 unique groups and stratify by (fold, cls)
    unique_groups = sorted(set(r["group_id"] for r in rows))
    g2i = {g: i for i, g in enumerate(unique_groups)}
    group_idx_by_fn = {r["filename"]: g2i[r["group_id"]] for r in rows}
    strata = defaultdict(list)
    seen_g = set()
    for r in rows:
        gid = r["group_id"]
        if gid not in seen_g:
            seen_g.add(gid)
            strata[(int(r["fold"]), int(r["cls"]))].append(g2i[gid])
    strata_arrays = [np.array(v, dtype=np.int32) for _, v in sorted(strata.items())]
    n_groups = len(unique_groups)
    print(f"Loaded {len(rows)} images -> {n_groups} unique groups across {len(strata_arrays)} (fold, cls) strata.")

    preds = {
        "R0": load_pred("outputs/yolo11m_640_last80/oof_preds.json"),
        "R2": load_pred("outputs/r2_640_vs_1024/oof_preds_640_last80_e_cl_prenms.json"),
        "R3": load_pred("outputs/r3_fliplr_tta/oof_preds_640_last80_tta_e_cl_prenms.json"),
    }
    preds["R1"] = class_agnostic_nms(preds["R0"], gt_records, iou_thr=0.55)

    # 1. Exact eval_det summary + Fold Mean +/- SD
    summary = {"meta": {"n_images": len(rows), "n_groups": n_groups, "B": 3000, "seed": 2026}, "models": {}, "paired_bootstrap": {}, "mcnemar": {}}
    precomp = {}

    for name, pmap in preds.items():
        res = evaluate_predictions(gt_records, pmap, op_confs=(0.25,))
        ov = res["overall"]
        op = ov["operating_points"]["0.25"]
        cm = op["confusion_matrix"]["matrix"]
        m50_f = [res["per_fold"][str(i)]["mAP50"] for i in range(5)]
        m5095_f = [res["per_fold"][str(i)]["mAP50_95"] for i in range(5)]
        mal50_f = [res["per_fold"][str(i)]["malignant_AP50"] for i in range(5)]

        # Precompute & verify 100% parity on unit weights
        pc0 = precompute_class_detections(gt_records, pmap, group_idx_by_fn, 0)
        pc1 = precompute_class_detections(gt_records, pmap, group_idx_by_fn, 1)
        precomp[name] = (pc0, pc1)
        w1 = np.ones(n_groups, dtype=np.float64)
        b50, b5095 = fast_weighted_ap(*pc0, w1)
        m50, m5095 = fast_weighted_ap(*pc1, w1)
        assert abs(0.5 * (b50 + m50) - ov["mAP50"]) < 1e-10, f"Parity fail mAP50 for {name}"
        assert abs(0.5 * (b5095 + m5095) - ov["mAP50_95"]) < 1e-10, f"Parity fail mAP50:95 for {name}"

        matched_ok = cm[0][0] + cm[1][1]
        matched_tot = cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1]
        mal_d = op["malignant"]
        summary["models"][name] = {
            "pooled_oof": {
                "mAP50": ov["mAP50"],
                "mAP50_95": ov["mAP50_95"],
                "benign_AP50": ov["benign_AP50"],
                "malignant_AP50": ov["malignant_AP50"],
            },
            "fold_mean_sd": {
                "mAP50": [float(np.mean(m50_f)), float(np.std(m50_f, ddof=1))],
                "mAP50_95": [float(np.mean(m5095_f)), float(np.std(m5095_f, ddof=1))],
                "malignant_AP50": [float(np.mean(mal50_f)), float(np.std(mal50_f, ddof=1))],
            },
            "per_fold": {
                str(i): {
                    "mAP50": m50_f[i],
                    "mAP50_95": m5095_f[i],
                    "malignant_AP50": mal50_f[i],
                }
                for i in range(5)
            },
            "op_025": {
                "cm": cm,
                "matched_cls_err": int(cm[0][1] + cm[1][0]),
                "matched_acc": matched_ok / matched_tot,
                "matched_acc_wilson95": list(wilson_ci(matched_ok, matched_tot)),
                "all_lesion_acc": matched_ok / 637.0,
                "all_lesion_acc_wilson95": list(wilson_ci(matched_ok, 637)),
                "mal_tp": mal_d["tp"],
                "mal_fp": mal_d["fp"],
                "mal_fn": mal_d["fn"],
                "mal_precision": mal_d["precision"],
                "mal_precision_wilson95": list(wilson_ci(mal_d["tp"], mal_d["tp"] + mal_d["fp"])),
                "mal_recall": mal_d["recall"],
                "mal_recall_wilson95": list(wilson_ci(mal_d["tp"], mal_d["tp"] + mal_d["fn"])),
            },
        }
    print("Vectorized COCO 101-pt parity verified to < 1e-10 for all 4 models!")

    # 2. Stratified Group-Cluster Paired Bootstrap (B=3000, seed=2026)
    B = 3000
    rng = np.random.default_rng(2026)
    boot_vals = {m: {"mAP50": np.zeros(B), "mAP50_95": np.zeros(B), "MalAP50": np.zeros(B)} for m in preds}

    for b in range(B):
        gw = np.zeros(n_groups, dtype=np.float64)
        for s_arr in strata_arrays:
            picks = rng.choice(s_arr, size=len(s_arr), replace=True)
            np.add.at(gw, picks, 1.0)
        for name, (pc0, pc1) in precomp.items():
            b50, b5095 = fast_weighted_ap(*pc0, gw)
            m50, m5095 = fast_weighted_ap(*pc1, gw)
            boot_vals[name]["mAP50"][b] = 0.5 * (b50 + m50)
            boot_vals[name]["mAP50_95"][b] = 0.5 * (b5095 + m5095)
            boot_vals[name]["MalAP50"][b] = m50

    for base in ("R0", "R1", "R2"):
        key = f"{base}_to_R3"
        summary["paired_bootstrap"][key] = {}
        print(f"\n=== Paired Stratified Group Bootstrap ({key}, B={B}, 625 groups) ===")
        for met, ov_k in [("mAP50", "mAP50"), ("mAP50_95", "mAP50_95"), ("MalAP50", "malignant_AP50")]:
            point = summary["models"]["R3"]["pooled_oof"][ov_k] - summary["models"][base]["pooled_oof"][ov_k]
            diffs = boot_vals["R3"][met] - boot_vals[base][met]
            lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
            # Two-sided bootstrap p-value (proportion crossing zero)
            p_pos = float(np.mean(diffs <= 0.0))
            p_neg = float(np.mean(diffs >= 0.0))
            p_two = min(1.0, 2.0 * min(p_pos, p_neg))
            summary["paired_bootstrap"][key][met] = {
                "delta": float(point),
                "ci95": [lo, hi],
                "p_boot_two_sided": p_two,
            }
            print(f"  Δ{met:8s} = {point:+.4f}  (95% CI: [{lo:+.4f}, {hi:+.4f}], p_boot={p_two:.4f})")

    # 3. Exact McNemar's tests at @conf >= 0.25 (all-lesion 1-to-1 correctness & image-level mal FP)
    corr_map = {}
    mfp_map = {}
    for name, pmap in preds.items():
        corr_map[name], mfp_map[name] = per_image_correctness_at_025(gt_records, pmap)

    print("\n=== Exact Paired McNemar Tests (@conf >= 0.25, N=637 images) ===")
    for base in ("R0", "R1", "R2"):
        key = f"{base}_to_R3"
        b_wrong_r3_right = sum(1 for fn in gt_records if (not corr_map[base][fn]) and corr_map["R3"][fn])
        b_right_r3_wrong = sum(1 for fn in gt_records if corr_map[base][fn] and (not corr_map["R3"][fn]))
        n_disc = b_wrong_r3_right + b_right_r3_wrong
        p_acc = float(binomtest(b_wrong_r3_right, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0

        fp_removed = sum(1 for fn in gt_records if mfp_map[base][fn] and (not mfp_map["R3"][fn]))
        fp_added = sum(1 for fn in gt_records if (not mfp_map[base][fn]) and mfp_map["R3"][fn])
        n_fp_disc = fp_removed + fp_added
        p_fp = float(binomtest(fp_removed, n_fp_disc, 0.5).pvalue) if n_fp_disc > 0 else 1.0

        summary["mcnemar"][key] = {
            "lesion_correctness": {"r3_fixed": b_wrong_r3_right, "r3_broken": b_right_r3_wrong, "p_exact": p_acc},
            "image_mal_fp": {"r3_removed_fp": fp_removed, "r3_added_fp": fp_added, "p_exact": p_fp},
        }
        print(
            f"  {key}: Lesion Correctness (+{b_wrong_r3_right} fixed / -{b_right_r3_wrong} broken, p={p_acc:.4g}) | "
            f"Img Mal-FP (-{fp_removed} removed / +{fp_added} added, p={p_fp:.4g})"
        )

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full statistical summary to {OUT_JSON}")


if __name__ == "__main__":
    main()
