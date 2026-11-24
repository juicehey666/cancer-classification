#!/usr/bin/env python3
"""
Layer 2 & Layer 3 Option A diagnostic script:
  1. Render side-by-side visual review sheets for all 16 malignant FNs in R3
     (especially the 13 cases in 768x576) paired with same-resolution, similar-area
     correctly detected malignant nodules, showing:
       - Original image with GT (green) & R3 predicted box (red/blue) + scores
       - Actual Tight (1.20x) letterbox crop fed into ConvNeXt-Small
  2. Quantitative Option A audit of WBF single-view (matched_views==1) discounting:
     how many single-view boxes are true GT nodules vs background FPs, and exact
     sensitivity to discounting in 2-view WBF.
  3. Print exact R3 primary confusion matrix & metrics to keep reports 100% synced.
"""

import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "/home/stu1/research/isicdm/src")
from eval_det import (
    compute_iou_matrix,
    evaluate_predictions,
    load_gt_from_splits,
    xywh_norm_to_xyxy_px,
)
from train_stage2_cls import extract_letterbox_crop

SPLITS_CSV = "/home/stu1/research/isicdm/splits/splits_5fold.csv"
IMG_DIR = "/home/stu1/research/isicdm/datasetA_train/images"
LBL_DIR = "/home/stu1/research/isicdm/datasetA_train/labels"
R3_PREDS = "/home/stu1/research/isicdm/outputs/r3_fliplr_tta/oof_preds_640_last80_tta_e_cl_prenms.json"
R3_BOX_SCORES = "/home/stu1/research/isicdm/outputs/r3_fliplr_tta/oof_box_scores_tta.json"
OUT_DIR = "/home/stu1/research/isicdm/outputs/r3_audit"


def draw_panel(img_rgb, gt_bbox, pred_bbox, pred_cls, w_out=320, h_out=240):
    h, w = img_rgb.shape[:2]
    vis = img_rgb.copy()
    # GT in bright green
    gx1, gy1, gx2, gy2 = map(int, xywh_norm_to_xyxy_px(gt_bbox, w, h))
    cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (0, 255, 0), 3)
    # Pred in red (malignant) or cyan (benign)
    if pred_bbox is not None:
        px1, py1, px2, py2 = map(int, xywh_norm_to_xyxy_px(pred_bbox, w, h))
        col = (255, 60, 60) if pred_cls == 1 else (60, 180, 255)
        cv2.rectangle(vis, (px1, py1), (px2, py2), col, 2)
    return cv2.resize(vis, (w_out, h_out), interpolation=cv2.INTER_AREA)


def render_sheet(pairs, gt_records, out_path, title_prefix=""):
    """Each pair = (fn_info_missed, fn_info_matched_tp)."""
    ow, oh = 300, 225
    cw, ch = 225, 225
    header_h = 26
    pad = 8
    row_w = ow + cw + 20 + ow + cw + pad * 4
    row_h = oh + header_h + pad
    sheet = Image.new("RGB", (row_w, len(pairs) * row_h + pad), (22, 22, 26))
    draw = ImageDraw.Draw(sheet)

    for r_idx, (miss, tp) in enumerate(pairs):
        y0 = pad + r_idx * row_h
        # Left side: MISSED malignant
        for side_idx, (info, x_off, tag_col, tag_lbl) in enumerate([
            (miss, pad, (255, 110, 110), "MISSED MAL"),
            (tp, pad + ow + cw + 24, (110, 255, 130), "MATCHED TP"),
        ]):
            fn = info["fn"]
            bgr = cv2.imread(os.path.join(IMG_DIR, fn), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gt_b = gt_records[fn]["gts"][0]["bbox"]
            pb = info["bbox"]
            pcls = 1 if info["p_fuse"] >= 0.5 else 0
            orig_panel = draw_panel(rgb, gt_b, pb, pcls, ow, oh)
            crop_panel, _ = extract_letterbox_crop(rgb, pb if pb is not None else gt_b, "tight", out_size=cw)
            hdr = (
                f"[{tag_lbl}] {fn} ({info['res']}, A={info['area']}) | "
                f"IoU={info['iou']:.2f} loc={info['s_loc']:.2f} det={info['p_det']:.2f} cls={info['p_cls']:.2f} fuse={info['p_fuse']:.2f}"
            )
            draw.text((x_off, y0 + 4), hdr, fill=tag_col)
            sheet.paste(Image.fromarray(orig_panel), (x_off, y0 + header_h))
            sheet.paste(Image.fromarray(crop_panel), (x_off + ow + 4, y0 + header_h))

    sheet.save(out_path, quality=88)
    print(f"Saved visual audit sheet ({len(pairs)} pairs) -> {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)
    with open(R3_PREDS) as f:
        r3_preds = json.load(f)["predictions"]
    with open(R3_BOX_SCORES) as f:
        bs_tta = json.load(f)

    # 1. Print exact R3 CM & operating metrics
    ev = evaluate_predictions(gt_records, r3_preds, op_confs=(0.25, 0.50))
    op25 = ev["overall"]["operating_points"]["0.25"]
    print("=== EXACT R3 PRIMARY CONFUSION MATRIX (@conf>=0.25) ===")
    for rname, row in zip(op25["confusion_matrix"]["rows"], op25["confusion_matrix"]["matrix"]):
        print(f"  {rname:14s}: {row}")
    cm = op25["confusion_matrix"]["matrix"]
    matched_correct = cm[0][0] + cm[1][1]
    matched_tot = cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1]
    print(f"  Matched accuracy: {matched_correct}/{matched_tot} = {100*matched_correct/matched_tot:.2f}% | All-lesion accuracy: {matched_correct}/637 = {100*matched_correct/637:.2f}%")

    # 2. Collect all malignant cases (missed vs TP) for paired visual sheets
    missed_mal, tp_mal = [], []
    for fn, rec in sorted(gt_records.items()):
        w, h = rec["w"], rec["h"]
        g = rec["gts"][0]
        if g["cls"] != 1:
            continue
        g_xyxy = xywh_norm_to_xyxy_px(g["bbox"], w, h)
        area = int((g["bbox"][2] * w) * (g["bbox"][3] * h))
        cands = bs_tta.get(fn, [])
        ious = compute_iou_matrix(np.array([xywh_norm_to_xyxy_px(b["bbox"], w, h) for b in cands]), g_xyxy[None, :])[:, 0]
        bi = int(np.argmax(ious))
        b = cands[bi]
        info = {
            "fn": fn,
            "fold": rec["fold"],
            "res": f"{w}x{h}",
            "area": area,
            "iou": float(ious[bi]),
            "s_loc": float(b["s_loc"]),
            "p_det": float(b["p_det_cl_tta"]),
            "p_cls": float(b["p_mal_cls"]),
            "p_fuse": float(b["p_fuse"]),
            "bbox": b["bbox"],
        }
        ps25 = [p for p in r3_preds.get(fn, []) if p["conf"] >= 0.25 and p["cls"] == 1]
        hit = any(compute_iou_matrix(xywh_norm_to_xyxy_px(p["bbox"], w, h)[None, :], g_xyxy[None, :])[0, 0] >= 0.50 for p in ps25)
        (tp_mal if hit else missed_mal).append(info)

    # Pair each missed malignant with closest-area same-resolution TP malignant (without reuse)
    used_tp = set()
    paired_768, paired_other = [], []
    for m in sorted(missed_mal, key=lambda x: (x["res"] != "768x576", x["area"])):
        same_res_tps = [t for t in tp_mal if t["res"] == m["res"] and t["fn"] not in used_tp]
        same_res_tps.sort(key=lambda t: abs(t["area"] - m["area"]))
        tp_pick = same_res_tps[0]
        used_tp.add(tp_pick["fn"])
        if m["res"] == "768x576":
            paired_768.append((m, tp_pick))
        else:
            paired_other.append((m, tp_pick))

    render_sheet(paired_768[:7], gt_records, os.path.join(OUT_DIR, "hard_mal_768_sheet1.jpg"))
    render_sheet(paired_768[7:], gt_records, os.path.join(OUT_DIR, "hard_mal_768_sheet2.jpg"))
    render_sheet(paired_other, gt_records, os.path.join(OUT_DIR, "hard_mal_other_sheet.jpg"))

    # 3. Option A: Quantitative Audit of WBF matched_views==1 vs matched_views==2 discounting!
    v1_gt_mal, v1_gt_ben, v1_bg = [], [], []
    v2_gt_mal, v2_gt_ben, v2_bg = [], [], []
    for fn, rec in sorted(gt_records.items()):
        w, h = rec["w"], rec["h"]
        g = rec["gts"][0]
        g_xyxy = xywh_norm_to_xyxy_px(g["bbox"], w, h)
        for b in bs_tta.get(fn, []):
            iou = float(compute_iou_matrix(xywh_norm_to_xyxy_px(b["bbox"], w, h)[None, :], g_xyxy[None, :])[0, 0])
            mv = b["matched_views"]
            entry = (fn, b["s_loc"], b["p_fuse"], iou)
            if mv == 1:
                if iou >= 0.50:
                    (v1_gt_mal if g["cls"] == 1 else v1_gt_ben).append(entry)
                else:
                    v1_bg.append(entry)
            else:
                if iou >= 0.50:
                    (v2_gt_mal if g["cls"] == 1 else v2_gt_ben).append(entry)
                else:
                    v2_bg.append(entry)

    print("\n=== OPTION A: WBF MATCHED_VIEWS AUDIT (N=637, all candidates conf>=0.001) ===")
    print(f"  matched_views == 2 (consensus):  GT_mal={len(v2_gt_mal):3d}, GT_ben={len(v2_gt_ben):3d}, Background_FP={len(v2_bg):3d} (total={len(v2_gt_mal)+len(v2_gt_ben)+len(v2_bg)})")
    print(f"  matched_views == 1 (1-view only): GT_mal={len(v1_gt_mal):3d}, GT_ben={len(v1_gt_ben):3d}, Background_FP={len(v1_bg):3d} (total={len(v1_gt_mal)+len(v1_gt_ben)+len(v1_bg)})")
    if v1_gt_mal:
        print("    1-view GT_mal cases:", [(x[0], round(x[1], 3), round(x[2], 3), round(x[3], 3)) for x in v1_gt_mal])
    if v1_gt_ben:
        print("    1-view GT_ben cases:", [(x[0], round(x[1], 3), round(x[2], 3), round(x[3], 3)) for x in v1_gt_ben])
    v1_bg_high = [x for x in v1_bg if x[1] >= 0.25]
    v1_bg_would_pass_nodisc = [x for x in v1_bg if 2.0 * x[1] >= 0.25]
    print(f"    1-view Background_FP: >=0.25 after /2 discount = {len(v1_bg_high)} | would be >=0.25 WITHOUT /2 discount = {len(v1_bg_would_pass_nodisc)}")


if __name__ == "__main__":
    main()
