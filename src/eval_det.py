#!/usr/bin/env python3
"""
Transparent, reproducible local detection evaluator and malignant error decomposer
for ISICDM 2026 Challenge 2 (Breast Ultrasound Nodule Detection & Classification).

Records exact matching IoU, max_det, operating thresholds, and AP integration method.
Supports:
  1. Standard COCO 101-point AP (mAP@50, mAP@50:95, benign AP, malignant AP)
     retaining low-confidence candidates (conf >= 0.001, max_det = 100).
  2. Operating-point Precision, Recall, F1, TP/FP/FN, Confusion Matrix at pre-fixed
     confidence thresholds (default: 0.25 and 0.50).
  3. Malignant 3-Way Error Decomposition:
       - TP_precise: matched as malignant with IoU >= 0.75
       - TP_imprecise: matched as malignant with 0.50 <= IoU < 0.75
       - FN_cls_confusion: no malignant match at IoU >= 0.50, but matched by benign box at IoU >= 0.50
       - FN_loc_miss: no box of any class overlapping GT malignant box at IoU >= 0.50
  4. Per-fold breakdown & side-by-side experiment comparison (delta TP_mal, delta FP, per-fold delta).

Prediction JSON format:
{
  "meta": {...},
  "predictions": {
    "benign (1).Jpg": [
      {"cls": 0, "bbox": [xc, yc, bw, bh], "conf": 0.91},
      ...
    ]
  }
}
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

EVAL_VERSION = "isicdm2026-eval-v1.0 (COCO-101pt-AP, greedy-conf-match)"
CLASS_NAMES = {0: "benign", 1: "malignant"}
AP_IOU_THRS = np.round(np.arange(0.50, 0.96, 0.05), 2)


def xywh_norm_to_xyxy_px(bbox, w, h):
    xc, yc, bw, bh = bbox
    x1 = (xc - bw / 2.0) * w
    y1 = (yc - bh / 2.0) * h
    x2 = (xc + bw / 2.0) * w
    y2 = (yc + bh / 2.0) * h
    return np.array([x1, y1, x2, y2], dtype=np.float64)


def compute_iou_matrix(boxes_a, boxes_b):
    """boxes_a: (M, 4), boxes_b: (N, 4) in xyxy pixel coords."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-12)


def coco_ap_101(recalls, precisions):
    """Standard COCO 101-point interpolated AP."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    recall_pts = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for r in recall_pts:
        idxs = np.where(mrec >= r)[0]
        if len(idxs) > 0:
            ap += mpre[idxs[0]]
    return float(ap / 101.0)


def compute_class_ap_at_ious(gt_by_img, pred_by_img, cls_id, iou_thrs=AP_IOU_THRS, max_det=100, min_conf=0.001):
    """Compute per-IoU AP for a single class across a set of images."""
    all_dets = []  # (conf, img_name, box_xyxy)
    total_gt = 0
    gt_boxes_map = {}

    for img_name, gts in gt_by_img.items():
        c_gts = [g["xyxy"] for g in gts if g["cls"] == cls_id]
        gt_boxes_map[img_name] = np.array(c_gts, dtype=np.float64) if c_gts else np.zeros((0, 4), dtype=np.float64)
        total_gt += len(c_gts)

        preds = [p for p in pred_by_img.get(img_name, []) if p["cls"] == cls_id and p["conf"] >= min_conf]
        preds.sort(key=lambda x: -x["conf"])
        preds = preds[:max_det]
        for p in preds:
            all_dets.append((p["conf"], img_name, p["xyxy"]))

    if total_gt == 0:
        return {float(t): float("nan") for t in iou_thrs}

    all_dets.sort(key=lambda x: -x[0])
    num_dets = len(all_dets)
    if num_dets == 0:
        return {float(t): 0.0 for t in iou_thrs}

    # Precompute IoU of each detection with all GT boxes of same class in that image
    aps = {}
    for thr in iou_thrs:
        matched = {img_name: np.zeros(len(boxes), dtype=bool) for img_name, boxes in gt_boxes_map.items()}
        tp = np.zeros(num_dets, dtype=np.float64)
        fp = np.zeros(num_dets, dtype=np.float64)

        for d_idx, (_, img_name, pbox) in enumerate(all_dets):
            gboxes = gt_boxes_map[img_name]
            if len(gboxes) == 0:
                fp[d_idx] = 1.0
                continue
            ious = compute_iou_matrix(pbox[None, :], gboxes)[0]
            # COCO greedy matching: highest IoU unmatched GT above thr
            ious_unmatched = np.where(matched[img_name], -1.0, ious)
            best_g = int(np.argmax(ious_unmatched))
            if ious_unmatched[best_g] >= thr:
                tp[d_idx] = 1.0
                matched[img_name][best_g] = True
            else:
                fp[d_idx] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / total_gt
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
        aps[float(thr)] = coco_ap_101(recalls, precisions)

    return aps


def evaluate_operating_point(gt_by_img, pred_by_img, conf_thr=0.25, match_iou=0.50, strict_iou=0.75, max_det=100):
    """
    Evaluate P/R/F1, confusion matrix, and malignant 3-way error decomposition
    at a fixed confidence threshold.
    """
    per_cls = {0: {"tp": 0, "fp": 0, "fn": 0}, 1: {"tp": 0, "fp": 0, "fn": 0}}
    # Confusion matrix rows: GT (0=benign, 1=malignant, 2=background)
    # Confusion matrix cols: Pred (0=benign, 1=malignant, 2=missed)
    cm = np.zeros((3, 3), dtype=int)

    mal_decomp = {
        "total_mal_gt": 0,
        "tp_precise_iou75": 0,
        "tp_imprecise_iou50_75": 0,
        "fn_cls_confusion": 0,
        "fn_loc_miss": 0,
        "details": [],
    }

    for img_name in sorted(gt_by_img.keys()):
        gts = gt_by_img[img_name]
        preds = [p for p in pred_by_img.get(img_name, []) if p["conf"] >= conf_thr]
        preds.sort(key=lambda x: -x["conf"])
        preds = preds[:max_det]

        # Class-specific greedy matching for standard detection P/R
        for c in (0, 1):
            c_gts = [g["xyxy"] for g in gts if g["cls"] == c]
            c_preds = [p for p in preds if p["cls"] == c]
            gt_matched = np.zeros(len(c_gts), dtype=bool)
            for p in c_preds:
                if len(c_gts) == 0:
                    per_cls[c]["fp"] += 1
                    continue
                ious = compute_iou_matrix(p["xyxy"][None, :], np.array(c_gts))[0]
                ious_unm = np.where(gt_matched, -1.0, ious)
                best_g = int(np.argmax(ious_unm))
                if ious_unm[best_g] >= match_iou:
                    per_cls[c]["tp"] += 1
                    gt_matched[best_g] = True
                else:
                    per_cls[c]["fp"] += 1
            per_cls[c]["fn"] += int((~gt_matched).sum())

        # Class-agnostic matching for confusion matrix & malignant error decomposition
        # Match predictions (highest conf first) to GT boxes at match_iou
        gt_boxes = np.array([g["xyxy"] for g in gts], dtype=np.float64) if gts else np.zeros((0, 4))
        gt_cls = [g["cls"] for g in gts]
        pred_matched_to_gt = {}
        gt_best_same = {i: (0.0, None) for i in range(len(gts))}
        gt_best_any = {i: (0.0, None) for i in range(len(gts))}

        # Track best overlapping predictions per GT for error decomposition
        for p in preds:
            if len(gt_boxes) == 0:
                continue
            ious = compute_iou_matrix(p["xyxy"][None, :], gt_boxes)[0]
            for gi, iou_val in enumerate(ious):
                if iou_val > gt_best_any[gi][0]:
                    gt_best_any[gi] = (float(iou_val), p)
                if p["cls"] == gt_cls[gi] and iou_val > gt_best_same[gi][0]:
                    gt_best_same[gi] = (float(iou_val), p)

        # Confusion matrix via greedy 1-to-1 matching by confidence
        gt_taken = np.zeros(len(gts), dtype=bool)
        for p in preds:
            if len(gt_boxes) == 0:
                cm[2, p["cls"]] += 1
                continue
            ious = compute_iou_matrix(p["xyxy"][None, :], gt_boxes)[0]
            ious_unm = np.where(gt_taken, -1.0, ious)
            best_g = int(np.argmax(ious_unm))
            if ious_unm[best_g] >= match_iou:
                cm[gt_cls[best_g], p["cls"]] += 1
                gt_taken[best_g] = True
                pred_matched_to_gt[best_g] = p
            else:
                cm[2, p["cls"]] += 1
        for gi in range(len(gts)):
            if not gt_taken[gi]:
                cm[gt_cls[gi], 2] += 1

        # Malignant 3-way error decomposition
        for gi, g in enumerate(gts):
            if g["cls"] != 1:
                continue
            mal_decomp["total_mal_gt"] += 1
            best_same_iou, best_same_p = gt_best_same[gi]
            best_any_iou, best_any_p = gt_best_any[gi]

            if best_same_iou >= strict_iou:
                cat = "tp_precise_iou75"
            elif best_same_iou >= match_iou:
                cat = "tp_imprecise_iou50_75"
            elif best_any_iou >= match_iou:
                cat = "fn_cls_confusion"
            else:
                cat = "fn_loc_miss"

            mal_decomp[cat] += 1
            mal_decomp["details"].append({
                "image": img_name,
                "category": cat,
                "best_mal_iou": round(best_same_iou, 4),
                "best_mal_conf": round(best_same_p["conf"], 4) if best_same_p else 0.0,
                "best_any_iou": round(best_any_iou, 4),
                "best_any_cls": best_any_p["cls"] if best_any_p else -1,
                "best_any_conf": round(best_any_p["conf"], 4) if best_any_p else 0.0,
            })

    summary = {"conf_thr": conf_thr, "match_iou": match_iou, "strict_iou": strict_iou, "max_det": max_det}
    for c, name in CLASS_NAMES.items():
        tp, fp, fn = per_cls[c]["tp"], per_cls[c]["fp"], per_cls[c]["fn"]
        p_val = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p_val * r_val / (p_val + r_val) if (p_val + r_val) > 0 else 0.0
        summary[name] = {"tp": tp, "fp": fp, "fn": fn, "precision": p_val, "recall": r_val, "f1": f1}

    tot_tp = per_cls[0]["tp"] + per_cls[1]["tp"]
    tot_fp = per_cls[0]["fp"] + per_cls[1]["fp"]
    tot_fn = per_cls[0]["fn"] + per_cls[1]["fn"]
    p_micro = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    r_micro = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    p_macro = 0.5 * (summary["benign"]["precision"] + summary["malignant"]["precision"])
    r_macro = 0.5 * (summary["benign"]["recall"] + summary["malignant"]["recall"])
    summary["overall_micro"] = {"tp": tot_tp, "fp": tot_fp, "fn": tot_fn, "precision": p_micro, "recall": r_micro}
    summary["overall_macro"] = {"precision": p_macro, "recall": r_macro}
    summary["confusion_matrix"] = {
        "rows": ["GT_benign", "GT_malignant", "GT_background"],
        "cols": ["Pred_benign", "Pred_malignant", "Missed"],
        "matrix": cm.tolist(),
    }
    summary["malignant_decomposition"] = mal_decomp
    return summary


def evaluate_predictions(gt_records, pred_raw, op_confs=(0.25, 0.50), max_det=100, ap_min_conf=0.001):
    """
    gt_records: dict[img_name] -> {"w": W, "h": H, "fold": int, "gts": [{"cls": int, "bbox": [xc,yc,bw,bh]}]}
    pred_raw: dict[img_name] -> [{"cls": int, "bbox": [xc,yc,bw,bh], "conf": float}]
    """
    gt_by_img = {}
    pred_by_img = {}
    fold_imgs = defaultdict(list)

    for img_name, rec in gt_records.items():
        w, h = rec["w"], rec["h"]
        fold_imgs[rec.get("fold", -1)].append(img_name)
        gt_by_img[img_name] = [
            {"cls": g["cls"], "xyxy": xywh_norm_to_xyxy_px(g["bbox"], w, h)}
            for g in rec["gts"]
        ]
        pred_by_img[img_name] = [
            {"cls": int(p["cls"]), "conf": float(p["conf"]), "xyxy": xywh_norm_to_xyxy_px(p["bbox"], w, h)}
            for p in pred_raw.get(img_name, [])
        ]

    def run_subset(img_list):
        sub_gt = {k: gt_by_img[k] for k in img_list}
        sub_pr = {k: pred_by_img[k] for k in img_list}
        ap0 = compute_class_ap_at_ious(sub_gt, sub_pr, 0, AP_IOU_THRS, max_det=max_det, min_conf=ap_min_conf)
        ap1 = compute_class_ap_at_ious(sub_gt, sub_pr, 1, AP_IOU_THRS, max_det=max_det, min_conf=ap_min_conf)
        ap50_0, ap50_1 = ap0[0.5], ap1[0.5]
        ap5095_0 = float(np.mean(list(ap0.values())))
        ap5095_1 = float(np.mean(list(ap1.values())))
        res = {
            "num_images": len(img_list),
            "mAP50": 0.5 * (ap50_0 + ap50_1),
            "mAP50_95": 0.5 * (ap5095_0 + ap5095_1),
            "benign_AP50": ap50_0,
            "benign_AP50_95": ap5095_0,
            "malignant_AP50": ap50_1,
            "malignant_AP50_95": ap5095_1,
            "operating_points": {},
        }
        for cthr in op_confs:
            res["operating_points"][f"{cthr:.2f}"] = evaluate_operating_point(
                sub_gt, sub_pr, conf_thr=cthr, match_iou=0.50, strict_iou=0.75, max_det=max_det
            )
        return res

    overall = run_subset(sorted(gt_by_img.keys()))
    per_fold = {}
    for f_id in sorted(fold_imgs.keys()):
        if f_id >= 0:
            per_fold[str(f_id)] = run_subset(sorted(fold_imgs[f_id]))

    return {
        "eval_version": EVAL_VERSION,
        "protocol": {
            "ap_iou_thrs": AP_IOU_THRS.tolist(),
            "ap_min_conf": ap_min_conf,
            "max_det": max_det,
            "op_confs": list(op_confs),
            "match_iou": 0.50,
            "strict_iou": 0.75,
        },
        "overall": overall,
        "per_fold": per_fold,
    }


def load_gt_from_splits(splits_csv, lbl_dir):
    gt_records = {}
    with open(splits_csv, "r") as f:
        for row in csv.DictReader(f):
            fn = row["filename"]
            stem = os.path.splitext(fn)[0]
            gts = []
            with open(os.path.join(lbl_dir, stem + ".txt"), "r") as lf:
                for line in lf:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        gts.append({"cls": int(parts[0]), "bbox": list(map(float, parts[1:5]))})
            gt_records[fn] = {
                "w": int(row["width"]),
                "h": int(row["height"]),
                "fold": int(row["fold"]),
                "gts": gts,
            }
    return gt_records


def format_report(res, op_key="0.25"):
    ov = res["overall"]
    op = ov["operating_points"][op_key]
    md = op["malignant_decomposition"]
    lines = []
    lines.append(f"Eval Engine: {res['eval_version']}")
    lines.append(
        f"Protocol: AP conf>={res['protocol']['ap_min_conf']}, max_det={res['protocol']['max_det']}, "
        f"match_IoU={res['protocol']['match_iou']}, strict_IoU={res['protocol']['strict_iou']}"
    )
    lines.append(
        f"\n[OVERALL OOF (N={ov['num_images']})] "
        f"mAP@50={ov['mAP50']:.4f} | mAP@50:95={ov['mAP50_95']:.4f} | "
        f"Benign AP50={ov['benign_AP50']:.4f} (AP50:95={ov['benign_AP50_95']:.4f}) | "
        f"Malignant AP50={ov['malignant_AP50']:.4f} (AP50:95={ov['malignant_AP50_95']:.4f})"
    )
    for k_str, op_data in ov["operating_points"].items():
        b = op_data["benign"]
        m = op_data["malignant"]
        om = op_data["overall_macro"]
        oc = op_data["overall_micro"]
        d = op_data["malignant_decomposition"]
        lines.append(
            f"  @conf>={k_str}: Macro P={om['precision']:.4f} R={om['recall']:.4f} | "
            f"Micro P={oc['precision']:.4f} R={oc['recall']:.4f} | "
            f"Benign P={b['precision']:.4f} R={b['recall']:.4f} (TP={b['tp']} FP={b['fp']} FN={b['fn']}) | "
            f"Malignant P={m['precision']:.4f} R={m['recall']:.4f} (TP={m['tp']} FP={m['fp']} FN={m['fn']})"
        )
        lines.append(
            f"    Malignant Error Decomp (n={d['total_mal_gt']}): "
            f"Precise(IoU>=0.75)={d['tp_precise_iou75']}, "
            f"Imprecise(0.50<=IoU<0.75)={d['tp_imprecise_iou50_75']}, "
            f"ClsConfusion(IoU>=0.50->benign)={d['fn_cls_confusion']}, "
            f"LocMiss(no box IoU>=0.50)={d['fn_loc_miss']}"
        )

    lines.append(f"\n[Confusion Matrix @conf>={op_key}] (rows=GT [Ben, Mal, Bg], cols=Pred [Ben, Mal, Miss]):")
    for rname, row in zip(op["confusion_matrix"]["rows"], op["confusion_matrix"]["matrix"]):
        lines.append(f"  {rname:14s}: {row}")

    if res["per_fold"]:
        lines.append(f"\n[PER-FOLD BREAKDOWN (@conf>={op_key})]")
        lines.append("Fold |  mAP50 | mAP50:95 | MalAP50 | MalR   | MalP   | TP_m | FN_m | FP_m | ClsErr | LocMiss | Imp75")
        for f_id, fd in res["per_fold"].items():
            fop = fd["operating_points"][op_key]
            fm = fop["malignant"]
            fmd = fop["malignant_decomposition"]
            lines.append(
                f"  {f_id}  | {fd['mAP50']:.4f} |  {fd['mAP50_95']:.4f}  | {fd['malignant_AP50']:.4f}  | "
                f"{fm['recall']:.4f} | {fm['precision']:.4f} |  {fm['tp']:2d}  |  {fm['fn']:2d}  |  {fm['fp']:2d}  | "
                f"  {fmd['fn_cls_confusion']:2d}   |   {fmd['fn_loc_miss']:2d}    |  {fmd['tp_imprecise_iou50_75']:2d}"
            )
    return "\n".join(lines)


def compare_reports(base_res, cand_res, op_key="0.25"):
    b_ov, c_ov = base_res["overall"], cand_res["overall"]
    b_op, c_op = b_ov["operating_points"][op_key], c_ov["operating_points"][op_key]
    bm, cm = b_op["malignant"], c_op["malignant"]
    bo, co = b_op["overall_micro"], c_op["overall_micro"]
    lines = [
        f"\n=== EXPERIMENT COMPARISON (Candidate - Baseline, @conf>={op_key}) ===",
        f"ΔmAP@50={c_ov['mAP50']-b_ov['mAP50']:+.4f} | ΔmAP@50:95={c_ov['mAP50_95']-b_ov['mAP50_95']:+.4f} | "
        f"ΔMal_AP50={c_ov['malignant_AP50']-b_ov['malignant_AP50']:+.4f}",
        f"ΔTP_mal={cm['tp']-bm['tp']:+d} | ΔFN_mal={cm['fn']-bm['fn']:+d} | "
        f"ΔFP_mal={cm['fp']-bm['fp']:+d} | ΔFP_all={co['fp']-bo['fp']:+d}",
        "Per-fold Δ (mAP50 / mAP50:95 / MalAP50 / ΔTP_mal / ΔFP_mal):",
    ]
    for f_id in sorted(base_res["per_fold"].keys()):
        bf, cf = base_res["per_fold"][f_id], cand_res["per_fold"][f_id]
        bfm = bf["operating_points"][op_key]["malignant"]
        cfm = cf["operating_points"][op_key]["malignant"]
        lines.append(
            f"  Fold {f_id}: ΔmAP50={cf['mAP50']-bf['mAP50']:+.4f}, "
            f"ΔmAP50:95={cf['mAP50_95']-bf['mAP50_95']:+.4f}, "
            f"ΔMalAP50={cf['malignant_AP50']-bf['malignant_AP50']:+.4f}, "
            f"ΔTP_mal={cfm['tp']-bfm['tp']:+d}, ΔFP_mal={cfm['fp']-bfm['fp']:+d}"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--splits", default=os.path.join(_root, "splits", "splits_5fold.csv"))
    parser.add_argument("--labels", default=os.path.join(_root, "datasetA_train", "labels"))
    parser.add_argument("--pred", required=True, help="Prediction JSON file")
    parser.add_argument("--baseline", default=None, help="Optional baseline prediction JSON for diff comparison")
    parser.add_argument("--out-json", default=None, help="Optional output metrics JSON")
    parser.add_argument("--op-confs", nargs="+", type=float, default=[0.25, 0.50])
    parser.add_argument("--max-det", type=int, default=100)
    args = parser.parse_args()

    gt_records = load_gt_from_splits(args.splits, args.labels)
    with open(args.pred, "r") as f:
        pred_data = json.load(f)
    pred_map = pred_data["predictions"] if "predictions" in pred_data else pred_data

    res = evaluate_predictions(gt_records, pred_map, op_confs=tuple(args.op_confs), max_det=args.max_det)
    print(format_report(res, op_key=f"{args.op_confs[0]:.2f}"))

    if args.baseline:
        with open(args.baseline, "r") as f:
            b_data = json.load(f)
        b_map = b_data["predictions"] if "predictions" in b_data else b_data
        b_res = evaluate_predictions(gt_records, b_map, op_confs=tuple(args.op_confs), max_det=args.max_det)
        print(compare_reports(b_res, res, op_key=f"{args.op_confs[0]:.2f}"))

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"\nSaved evaluation report JSON to {args.out_json}")


if __name__ == "__main__":
    main()
