#!/usr/bin/env python3
"""
Round 2 Priority #1: Fix truncated post-NMS detector class scores in E (50/50 fusion).

Controlled apples-to-apples ablation:
  - Reuses exact 5-fold Stage 1 weights (yolo11m_640_v1/weights/fold_{k}/weights/best.pt)
  - Reuses exact Stage 2 Tight predictions (s2_convnexts_tight/oof_box_scores.json)
  - Keeps E's EXACT candidate boxes, EXACT s_loc, EXACT Tight p_mal_cls,
    EXACT 50/50 fusion weight (0.5), and EXACT class threshold (0.50).
  - ONLY replaces the detector's class input c1/(c0+c1) (which was binary 0 or 1 on
    848/913 boxes due to multi_label=False NMS) with the originating raw pre-NMS
    anchor's continuous 2-class scores: raw_p1 / (raw_p0 + raw_p1).

Also computes:
  - Exact anchor match verification (IoU & conf diff)
  - AP@50, AP@75, AP@90, mAP@50:95 (overall & per-class & per-fold)
  - Exact flip audit (how many old errors fixed vs old corrects broken, benign & malignant)
  - Retrospective matched-recall FP comparison at TP_mal = 120 and 124 (R0 vs E_old vs E_fixed)
"""

import json
import os
import sys

import cv2
import numpy as np
import torch
try:
    from sklearn.metrics import average_precision_score, roc_auc_score
except ImportError:  # Optional: only required for standalone evaluation diagnostics, not inference.
    average_precision_score = roc_auc_score = None
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
from eval_det import (
    AP_IOU_THRS,
    compare_reports,
    compute_class_ap_at_ious,
    compute_iou_matrix,
    evaluate_predictions,
    format_report,
    load_gt_from_splits,
    xywh_norm_to_xyxy_px,
)

SPLITS_CSV = os.path.join(_ROOT, "splits", "splits_5fold.csv")
IMG_DIR = os.path.join(_ROOT, "datasetA_train", "images")
LBL_DIR = os.path.join(_ROOT, "datasetA_train", "labels")
S1_DIR = os.path.join(_ROOT, "outputs", "yolo11m_640_v1")
S2_TIGHT_DIR = os.path.join(_ROOT, "outputs", "s2_convnexts_tight")
OUT_DIR = os.path.join(_ROOT, "outputs", "r2_prenms_fusion")


def extract_raw_prenms_anchors_batch(yolo_model, img_paths, imgsz=640, device="cuda"):
    """
    Run YOLO11 forward pass using the EXACT same preprocessing as `model.predict(source=chunk_paths)`
    (square LetterBox auto=False when batch > 1, matching train_yolo_cv.py bit-for-bit!).
    Returns list of (boxes_xyxy_orig, scores_2cls) per image.
    """
    stride = int(max(yolo_model.model.stride))
    same_shape = False  # chunk_paths in train_yolo_cv.py has mixed aspect ratios -> Ultralytics sets auto=False (square 640x640)
    bgrs = [cv2.imread(p, cv2.IMREAD_COLOR) for p in img_paths]
    same_shape = len({im.shape for im in bgrs}) == 1
    lb = LetterBox(new_shape=(imgsz, imgsz), auto=same_shape, stride=stride)
    ims = [lb(image=im) for im in bgrs]
    arr = np.stack(ims)[..., ::-1].transpose((0, 3, 1, 2))
    arr = np.ascontiguousarray(arr, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).to(device)

    with torch.no_grad():
        raw_out = yolo_model.model(tensor)
    preds = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out
    out = []
    for idx, bgr in enumerate(bgrs):
        orig_h, orig_w = bgr.shape[:2]
        p = preds[idx].transpose(0, 1).float().cpu()
        xywh = p[:, :4]
        scores = p[:, 4:6]
        xyxy = ops.xywh2xyxy(xywh)
        xyxy_orig = ops.scale_boxes(tensor.shape[2:], xyxy.clone(), (orig_h, orig_w)).numpy()
        out.append((xyxy_orig, scores.numpy()))
    return out


def match_box_to_prenms_anchor(cand_xyxy, det_cls, det_conf, raw_xyxy, raw_scores):
    """
    Find the exact raw pre-NMS anchor that produced `cand_xyxy` with `(det_cls, det_conf)`.
    Scores anchors by exact IoU and confidence closeness to the recorded det_conf.
    """
    ious = compute_iou_matrix(cand_xyxy[None, :], raw_xyxy)[0]
    # Filter to high-IoU anchors first (or top-50 by IoU)
    top_idx = np.argsort(-ious)[:50]
    top_ious = ious[top_idx]
    top_confs = raw_scores[top_idx, det_cls]
    conf_diffs = np.abs(top_confs - det_conf)

    # Combined exact-origin criterion: maximize IoU while minimizing |raw_score[det_cls] - det_conf|
    # Exact originating anchor should have IoU > 0.999 and conf_diff < 1e-4
    score = top_ious - 2.0 * conf_diffs
    best_local = int(np.argmax(score))
    best_anchor = int(top_idx[best_local])
    return (
        float(raw_scores[best_anchor, 0]),
        float(raw_scores[best_anchor, 1]),
        float(top_ious[best_local]),
        float(conf_diffs[best_local]),
    )


def get_ap_75_90(gt_records, pred_raw):
    gt_by_img, pred_by_img = {}, {}
    for fn, rec in gt_records.items():
        w, h = rec["w"], rec["h"]
        gt_by_img[fn] = [{"cls": g["cls"], "xyxy": xywh_norm_to_xyxy_px(g["bbox"], w, h)} for g in rec["gts"]]
        pred_by_img[fn] = [
            {"cls": int(p["cls"]), "conf": float(p["conf"]), "xyxy": xywh_norm_to_xyxy_px(p["bbox"], w, h)}
            for p in pred_raw.get(fn, [])
        ]
    ap0 = compute_class_ap_at_ious(gt_by_img, pred_by_img, 0, AP_IOU_THRS, max_det=100, min_conf=0.001)
    ap1 = compute_class_ap_at_ious(gt_by_img, pred_by_img, 1, AP_IOU_THRS, max_det=100, min_conf=0.001)
    return {
        "mAP75": 0.5 * (ap0[0.75] + ap1[0.75]),
        "mAP90": 0.5 * (ap0[0.90] + ap1[0.90]),
        "mal_AP75": ap1[0.75],
        "mal_AP90": ap1[0.90],
        "ben_AP75": ap0[0.75],
        "ben_AP90": ap0[0.90],
    }


def fp_at_target_mal_tp(gt_records, pred_raw, target_tp):
    """Retrospective OOF comparison: sort all malignant predictions by conf and count FPs when TP_mal reaches target_tp."""
    all_mal_dets = []
    gt_mal_map = {}
    for fn, rec in gt_records.items():
        w, h = rec["w"], rec["h"]
        g = rec["gts"][0]
        gt_mal_map[fn] = xywh_norm_to_xyxy_px(g["bbox"], w, h) if g["cls"] == 1 else None
        preds = [p for p in pred_raw.get(fn, []) if p["cls"] == 1 and p["conf"] >= 0.001]
        preds.sort(key=lambda x: -x["conf"])
        for p in preds[:100]:
            all_mal_dets.append((float(p["conf"]), fn, xywh_norm_to_xyxy_px(p["bbox"], w, h)))
    all_mal_dets.sort(key=lambda x: -x[0])

    matched = set()
    tp, fp = 0, 0
    for conf, fn, box in all_mal_dets:
        gbox = gt_mal_map[fn]
        if gbox is not None and fn not in matched:
            iou = compute_iou_matrix(box[None, :], gbox[None, :])[0, 0]
            if iou >= 0.50:
                tp += 1
                matched.add(fn)
                if tp == target_tp:
                    return fp, conf
                continue
        fp += 1
    return None, None


def lesion_status_map(gt_records, pred_raw, conf_thr=0.25):
    """For each GT lesion, classify its status at conf_thr: 'correct', 'cls_err', or 'missed'."""
    status = {}
    for fn, rec in sorted(gt_records.items()):
        w, h = rec["w"], rec["h"]
        g = rec["gts"][0]
        g_xyxy = xywh_norm_to_xyxy_px(g["bbox"], w, h)
        ps = [p for p in pred_raw.get(fn, []) if p["conf"] >= conf_thr]
        ps.sort(key=lambda x: -x["conf"])
        matched_p = None
        for p in ps:
            pxyxy = xywh_norm_to_xyxy_px(p["bbox"], w, h)
            if compute_iou_matrix(pxyxy[None, :], g_xyxy[None, :])[0, 0] >= 0.50:
                matched_p = p
                break
        if matched_p is None:
            status[fn] = ("missed", g["cls"], -1, 0.0)
        elif matched_p["cls"] == g["cls"]:
            status[fn] = ("correct", g["cls"], matched_p["cls"], matched_p["conf"])
        else:
            status[fn] = ("cls_err", g["cls"], matched_p["cls"], matched_p["conf"])
    return status


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)
    with open(os.path.join(S2_TIGHT_DIR, "oof_box_scores.json")) as f:
        s2_box_scores = json.load(f)
    with open(os.path.join(S1_DIR, "oof_preds.json")) as f:
        r0_preds = json.load(f)["predictions"]
    with open(os.path.join(S1_DIR, "oof_preds_agnms055.json")) as f:
        r1_preds = json.load(f)["predictions"]

    # Group images by fold in exact splits_5fold.csv order (matching train_yolo_cv.py batch=16 chunks!)
    import csv
    fold_imgs = {k: [] for k in range(5)}
    with open(SPLITS_CSV, "r") as f:
        for row in csv.DictReader(f):
            fold_imgs[int(row["fold"])].append(row["filename"])

    enriched_box_scores = {}
    match_ious, match_cdiffs = [], []
    old_binary_cnt = 0
    new_binary_cnt = 0
    total_boxes = 0

    for fold in range(5):
        weight_p = os.path.join(S1_DIR, "weights", f"fold_{fold}", "weights", "best.pt")
        yolo = YOLO(weight_p)
        yolo.model.to(device).eval()
        f_list = fold_imgs[fold]
        print(f"Extracting exact bit-matched pre-NMS 2-class scores for Fold {fold} ({len(f_list)} imgs)...")

        for start in range(0, len(f_list), 16):
            chunk_fns = f_list[start : start + 16]
            chunk_paths = [os.path.join(IMG_DIR, fn) for fn in chunk_fns]
            batch_raw = extract_raw_prenms_anchors_batch(yolo, chunk_paths, imgsz=640, device=device)

            for fn, (raw_xyxy, raw_scores) in zip(chunk_fns, batch_raw):
                rec = gt_records[fn]
                w, h = rec["w"], rec["h"]
                out_list = []
                for b in s2_box_scores.get(fn, []):
                    total_boxes += 1
                    cand_xyxy = xywh_norm_to_xyxy_px(b["bbox"], w, h)
                    raw_p0, raw_p1, m_iou, m_cdiff = match_box_to_prenms_anchor(
                        cand_xyxy, int(b["det_cls"]), float(b["det_conf"]), raw_xyxy, raw_scores
                    )
                    match_ious.append(m_iou)
                    match_cdiffs.append(m_cdiff)

                    p_det_old = b["det_c1"] / (b["det_c0"] + b["det_c1"] + 1e-8)
                    p_det_raw = raw_p1 / (raw_p0 + raw_p1 + 1e-8)
                    if p_det_old <= 1e-5 or p_det_old >= 1.0 - 1e-5:
                        old_binary_cnt += 1
                    if p_det_raw <= 1e-5 or p_det_raw >= 1.0 - 1e-5:
                        new_binary_cnt += 1

                    out_list.append({
                        **b,
                        "raw_p0": raw_p0,
                        "raw_p1": raw_p1,
                        "p_det_old": float(p_det_old),
                        "p_det_raw": float(p_det_raw),
                        "anchor_match_iou": m_iou,
                        "anchor_match_cdiff": m_cdiff,
                    })
                enriched_box_scores[fn] = out_list

        del yolo
        torch.cuda.empty_cache()

    print("\n=== PRE-NMS ANCHOR MATCH VERIFICATION ===")
    print(f"Total candidate boxes: {total_boxes}")
    print(f"Anchor match IoU:   min={min(match_ious):.6f}, p01={np.percentile(match_ious,1):.6f}, med={np.median(match_ious):.6f}")
    print(f"Anchor match |Δconf|: max={max(match_cdiffs):.6f}, p99={np.percentile(match_cdiffs,99):.6f}, med={np.median(match_cdiffs):.6f}")
    print(f"Boxes with binary (0 or 1) det class score: OLD={old_binary_cnt}/{total_boxes} -> NEW(pre-NMS)={new_binary_cnt}/{total_boxes}")

    # Build E_old and E_fixed using IDENTICAL boxes, s_loc, p_mal_cls, weight=0.5, tau=0.50
    preds_e_old = {}
    preds_e_fixed = {}
    ys_box, ps_det_old, ps_det_raw, ps_e_old, ps_e_fixed = [], [], [], [], []

    for fn, rec in sorted(gt_records.items()):
        w, h = rec["w"], rec["h"]
        g = rec["gts"][0]
        g_xyxy = xywh_norm_to_xyxy_px(g["bbox"], w, h)
        cands = enriched_box_scores.get(fn, [])

        out_old, out_fix = [], []
        for b in cands:
            p_cls = b["p_mal_cls"]
            # E_old
            pf_old = 0.5 * p_cls + 0.5 * b["p_det_old"]
            c_old = 1 if pf_old >= 0.50 else 0
            conf_old = b["s_loc"] * (pf_old if c_old == 1 else (1.0 - pf_old))
            out_old.append({"cls": c_old, "bbox": b["bbox"], "conf": float(conf_old)})

            # E_fixed (ONLY p_det_old -> p_det_raw changed!)
            pf_fix = 0.5 * p_cls + 0.5 * b["p_det_raw"]
            c_fix = 1 if pf_fix >= 0.50 else 0
            conf_fix = b["s_loc"] * (pf_fix if c_fix == 1 else (1.0 - pf_fix))
            out_fix.append({"cls": c_fix, "bbox": b["bbox"], "conf": float(conf_fix)})

        preds_e_old[fn] = out_old
        preds_e_fixed[fn] = out_fix

        if cands:
            ious = compute_iou_matrix(np.array([xywh_norm_to_xyxy_px(b["bbox"], w, h) for b in cands]), g_xyxy[None, :])[:, 0]
            bi = int(np.argmax(ious))
            if ious[bi] >= 0.50:
                b = cands[bi]
                ys_box.append(g["cls"])
                ps_det_old.append(b["p_det_old"])
                ps_det_raw.append(b["p_det_raw"])
                ps_e_old.append(0.5 * b["p_mal_cls"] + 0.5 * b["p_det_old"])
                ps_e_fixed.append(0.5 * b["p_mal_cls"] + 0.5 * b["p_det_raw"])

    print("\n=== MATCHED-BOX PURE CLASSIFICATION RANKING (N=636) ===")
    print(f"  S1 det_old (post-NMS): ROC-AUC={roc_auc_score(ys_box, ps_det_old):.4f} | PR-AUC={average_precision_score(ys_box, ps_det_old):.4f}")
    print(f"  S1 det_raw (pre-NMS):  ROC-AUC={roc_auc_score(ys_box, ps_det_raw):.4f} | PR-AUC={average_precision_score(ys_box, ps_det_raw):.4f}")
    print(f"  E_old   (50/50 old):   ROC-AUC={roc_auc_score(ys_box, ps_e_old):.4f} | PR-AUC={average_precision_score(ys_box, ps_e_old):.4f}")
    print(f"  E_fixed (50/50 raw):   ROC-AUC={roc_auc_score(ys_box, ps_e_fixed):.4f} | PR-AUC={average_precision_score(ys_box, ps_e_fixed):.4f}")

    ev_r0 = evaluate_predictions(gt_records, r0_preds, op_confs=(0.25, 0.50))
    ev_r1 = evaluate_predictions(gt_records, r1_preds, op_confs=(0.25, 0.50))
    ev_old = evaluate_predictions(gt_records, preds_e_old, op_confs=(0.25, 0.50))
    ev_fix = evaluate_predictions(gt_records, preds_e_fixed, op_confs=(0.25, 0.50))

    print("\n==================== E_FIXED FULL 5-FOLD EVALUATION ====================")
    print(format_report(ev_fix, op_key="0.25"))

    print("\n=== AP@75 & AP@90 COMPARISON ===")
    for label, pr in [("R0 raw YOLO", r0_preds), ("R1 AgNMS", r1_preds), ("E_old (post-NMS)", preds_e_old), ("E_fixed (pre-NMS)", preds_e_fixed)]:
        d = get_ap_75_90(gt_records, pr)
        print(f"  {label:18s}: mAP75={d['mAP75']:.4f} (Ben={d['ben_AP75']:.4f}, Mal={d['mal_AP75']:.4f}) | mAP90={d['mAP90']:.4f} (Ben={d['ben_AP90']:.4f}, Mal={d['mal_AP90']:.4f})")

    print("\n--- E_FIXED vs E_OLD ---")
    print(compare_reports(ev_old, ev_fix, op_key="0.25"))
    print("\n--- E_FIXED vs R1 (AgNMS) ---")
    print(compare_reports(ev_r1, ev_fix, op_key="0.25"))
    print("\n--- E_FIXED vs R0 (Raw YOLO) ---")
    print(compare_reports(ev_r0, ev_fix, op_key="0.25"))

    # Exact flip audit at conf >= 0.25
    st_old = lesion_status_map(gt_records, preds_e_old, conf_thr=0.25)
    st_fix = lesion_status_map(gt_records, preds_e_fixed, conf_thr=0.25)
    fixed_cases, broken_cases = [], []
    for fn in sorted(gt_records.keys()):
        o, n = st_old[fn], st_fix[fn]
        if o[0] != "correct" and n[0] == "correct":
            fixed_cases.append((fn, gt_records[fn]["fold"], o[1], o[0], round(o[3], 3), round(n[3], 3)))
        elif o[0] == "correct" and n[0] != "correct":
            broken_cases.append((fn, gt_records[fn]["fold"], o[1], n[0], round(o[3], 3), round(n[3], 3)))

    print(f"\n=== EXACT LESION FLIP AUDIT (E_old -> E_fixed, @conf>=0.25) ===")
    print(f"Corrected (wrong/miss -> correct): {len(fixed_cases)} (Benign={sum(1 for x in fixed_cases if x[2]==0)}, Malignant={sum(1 for x in fixed_cases if x[2]==1)})")
    for x in fixed_cases:
        b0 = enriched_box_scores[x[0]][0]
        print(f"  [FIXED ] {x[0]:20s} fold={x[1]} gt={x[2]} | old={x[3]}({x[4]}) -> new=correct({x[5]}) | p_cls={b0['p_mal_cls']:.3f} det_old={b0['p_det_old']:.3f} det_raw={b0['p_det_raw']:.3f} (r0={b0['raw_p0']:.3f},r1={b0['raw_p1']:.3f})")
    print(f"Broken    (correct -> wrong/miss): {len(broken_cases)} (Benign={sum(1 for x in broken_cases if x[2]==0)}, Malignant={sum(1 for x in broken_cases if x[2]==1)})")
    for x in broken_cases:
        b0 = enriched_box_scores[x[0]][0]
        print(f"  [BROKEN] {x[0]:20s} fold={x[1]} gt={x[2]} | old=correct({x[4]}) -> new={x[3]}({x[5]}) | p_cls={b0['p_mal_cls']:.3f} det_old={b0['p_det_old']:.3f} det_raw={b0['p_det_raw']:.3f} (r0={b0['raw_p0']:.3f},r1={b0['raw_p1']:.3f})")

    # Retrospective matched-recall FP audit
    print("\n=== RETROSPECTIVE MATCHED-RECALL MALIGNANT FP AUDIT (OOF ranking only, NOT a test threshold) ===")
    for target in (116, 120, 124, 126):
        row = [f"TP_mal={target:3d}:"]
        for label, pr in [("R0", r0_preds), ("E_old", preds_e_old), ("E_fixed", preds_e_fixed)]:
            fp, thr = fp_at_target_mal_tp(gt_records, pr, target)
            row.append(f"{label}={fp} FP (thr={thr:.3f})" if fp is not None else f"{label}=N/A")
        print("  " + " | ".join(row))

    # Save enriched box scores & E_fixed predictions for downstream Priority #2 reuse
    with open(os.path.join(OUT_DIR, "oof_box_scores_prenms.json"), "w") as f:
        json.dump(enriched_box_scores, f, indent=2)
    with open(os.path.join(OUT_DIR, "oof_preds_e_fixed.json"), "w") as f:
        json.dump({"meta": {"name": "E_fixed_prenms_50_50"}, "predictions": preds_e_fixed}, f, indent=2)
    with open(os.path.join(OUT_DIR, "eval_e_fixed.json"), "w") as f:
        json.dump(ev_fix, f, indent=2)


if __name__ == "__main__":
    main()
