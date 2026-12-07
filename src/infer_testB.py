#!/usr/bin/env python3
"""R6 Champion inference and official Challenge 2 export.

Run with the standalone weights directory, for example::

    python src/infer_testB.py --test-dir /path/to/images --out-dir predictions \
        --weights-root ./weights --device cuda:0 --mode primary

Use --fold-map-csv for one held-out fold per image. Otherwise inference uses
all five folds, with an independent six-view variance estimate per checkpoint.
"""

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass

# Prevent optional update checks even when the environment has network access.
os.environ["YOLO_OFFLINE"] = "1"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from dfine_infer import (
    DFINE_FLOOR, VIEWS, box_to_xyxy, cast_state_dict_float32, extract_dfine_views, inference_tf32, xyxy_to_box,
)
from eval_det import compute_iou_matrix, xywh_norm_to_xyxy_px
from eval_fliplr_tta import (
    cluster_max_2cls,
    extract_raw_prenms_anchors_flipped_batch,
    run_yolo_predict_flipped,
)
from eval_prenms_fusion import extract_raw_prenms_anchors_batch
from export_r6_submission_weights import sha256_file
from stage2_anat4zone import load_anatomical_classifier, predict_anat4zone
from train_stage2_cls import SpecialistClassifier, deduplicate_stage1_boxes, predict_probs
from train_stage2_multitask_refiner import MultiTaskROIRefinerNet, predict_multitask_roi

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
CSV_HEADER = ["image_id", "class_id", "xc", "yc", "bw", "bh", "score"]
RTDETR_BG_FLOOR = 0.025
BACKBONE = "convnext_small.fb_in22k_ft_in1k_384"
DETECTOR_STREAMS = ("yv8m", "rtdetr", "s2026:dfinel", "s20270:dfinel")
STAGE2_BRANCHES = ("s2_tight", "s2_mask", "e4v2a_cnx", "e4v2b_swin")
WEIGHT_LAYOUT = {
    "yv8m": ("yolov8m", "fold_{fold}.pt"),
    "rtdetr": ("rtdetr_l", "fold_{fold}.pt"),
    "s2026:dfinel": ("dfinel_s2026", "fold_{fold}_ema.pt"),
    "s20270:dfinel": ("dfinel_s20270", "fold_{fold}_ema.pt"),
    "s2_tight": ("s2_convnext_tight", "fold_{fold}_ema.pt"),
    "s2_mask": ("s2_convnext_boxmask", "fold_{fold}_ema.pt"),
    "e4v2a_cnx": ("s2_e4v2a_cnx", "fold_{fold}_ema.pt"),
    "e4v2b_swin": ("s2_e4v2b_swin", "fold_{fold}_ema.pt"),
}
# E5-A results JSON, bias_calibration["E5a_4Stream_SepSeeds_SymEpistemic"].
# Signed GT-minus-predicted edges in pixels (left, top, right, bottom).
# Each median was fitted outside its held-out fold.
FOLD_MEDIAN_RESIDUAL_PX = (
    (1.365996608441094, 0.2998190943620719, 0.6762482090144886, -0.1058954398147609),
    (1.4654589161064466, 0.3159752698043563, 0.8147039157025517, -0.11351744833665034),
    (1.5014663245204076, 0.3367265047471313, 0.7998235442795192, -0.3181286860168555),
    (1.5086102069325449, 0.32338893393442447, 0.6027092890928145, -0.0915552066547316),
    (1.4562157985969009, 0.32785814340336916, 0.6352603740701426, -0.0864811769433178),
)
# 0.5 times the mean gives (+0.7298, +0.1604, +0.3529, -0.0716) px.
MEAN_MEDIAN_RESIDUAL_PX = (1.4595495709194788, 0.32075358925027064, 0.7057490664319033, -0.14311559155326323)


def extract_rtdetr_raw_queries_batch(rtdetr_model, img_paths, imgsz=640, flipped=False, device="cuda"):
    """Extract all 300 continuous 2-class query boxes & scores from RT-DETR decoder before top-k truncation."""
    bgrs = [cv2.imread(p, cv2.IMREAD_COLOR) for p in img_paths]
    if flipped:
        bgrs = [cv2.flip(im, 1) for im in bgrs]
    ims = [cv2.resize(im, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR) for im in bgrs]
    arr = np.stack(ims)[..., ::-1].transpose((0, 3, 1, 2))
    arr = np.ascontiguousarray(arr, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).to(device)

    with torch.no_grad():
        raw_out = rtdetr_model.model(tensor)
    dec_bboxes = raw_out[1][0][-1].float().cpu().numpy()
    dec_probs = torch.sigmoid(raw_out[1][1][-1]).float().cpu().numpy()
    out = []
    for idx, bgr in enumerate(bgrs):
        orig_h, orig_w = bgr.shape[:2]
        b_norm = dec_bboxes[idx].copy()
        sc = dec_probs[idx]
        if flipped:
            b_norm[:, 0] = 1.0 - b_norm[:, 0]
        x1 = (b_norm[:, 0] - b_norm[:, 2] / 2.0) * orig_w
        y1 = (b_norm[:, 1] - b_norm[:, 3] / 2.0) * orig_h
        x2 = (b_norm[:, 0] + b_norm[:, 2] / 2.0) * orig_w
        y2 = (b_norm[:, 1] + b_norm[:, 3] / 2.0) * orig_h
        xyxy = np.stack([x1, y1, x2, y2], axis=1)
        out.append((xyxy, sc))
    return out


def wbf_core_refined(view_box_lists, w, h, cluster_iou=0.55, core_iou=0.68, coord_power=2.0):
    """
    Two-tier WBF tailored for high-IoU mAP@50:95:
      1. Cluster across views at `cluster_iou=0.55` to eliminate duplicate split-box FPs.
      2. Compute `s_loc` as standard WBF mean over all `n_views`.
      3. Average coordinates strictly over tight core members (IoU >= core_iou with lead box),
         weighted by `s_loc ** coord_power`, and drop degenerate border boxes (<1e-4).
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
            iou = float(compute_iou_matrix(xyxy[None, :], cl["lead_xyxy"][None, :])[0, 0])
            if iou >= cluster_iou and iou > best_iou:
                best_iou, best_c = iou, ci
        if best_c >= 0:
            clusters[best_c]["items"].append((score, v_idx, bbox, xyxy))
        else:
            clusters.append({"lead_xyxy": xyxy, "items": [(score, v_idx, bbox, xyxy)]})

    out = []
    for cl in clusters:
        per_view_max = {}
        lead_xy = cl["lead_xyxy"]
        core_ws, core_bs = [], []
        for idx_it, (score, v_idx, bbox, xyxy) in enumerate(cl["items"]):
            per_view_max[v_idx] = max(per_view_max.get(v_idx, 0.0), score)
            iou_lead = float(compute_iou_matrix(xyxy[None, :], lead_xy[None, :])[0, 0])
            if idx_it == 0 or iou_lead >= core_iou:
                core_ws.append(max(score, 1e-4) ** coord_power)
                core_bs.append(bbox)

        ws = np.array(core_ws, dtype=np.float64)
        bs = np.array(core_bs, dtype=np.float64)
        avg_b = (ws[:, None] * bs).sum(axis=0) / ws.sum()
        s_loc = sum(per_view_max.values()) / float(n_views)

        xc, yc, bw, bh = avg_b.tolist()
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


def refine_box_coords(base_box, aux_view_lists, w, h, match_iou=0.65, power=2.0, base_mult=4.0):
    """Decoupled multi-scale pure coordinate refinement using matching aux views (IoU >= match_iou)."""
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


def wbf_multi_view(view_box_lists, w, h, iou_thr=0.55):
    """Standard N-view confidence-weighted box fusion (retained for unit tests & backward compatibility)."""
    return wbf_core_refined(view_box_lists, w, h, cluster_iou=iou_thr, core_iou=0.0, coord_power=1.0)


def run_yolo_predict_orig(weight_p, img_paths, imgsz=640, device=0):
    yolo = YOLO(weight_p)
    preds = {}
    for start in range(0, len(img_paths), 16):
        chunk = img_paths[start : start + 16]
        results = yolo.predict(
            source=chunk,
            imgsz=imgsz,
            conf=0.001,
            iou=0.60,
            max_det=100,
            device=device,
            verbose=False,
            augment=False,
        )
        for p_path, res in zip(chunk, results):
            fn = os.path.basename(p_path)
            items = []
            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                xywhn = boxes.xywhn.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                for b, c, k in zip(xywhn, confs, clss):
                    items.append({
                        "cls": int(k),
                        "bbox": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                        "conf": float(c),
                    })
            preds[fn] = items
    del yolo
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds


def resolve_weight_path(weights_root, kind, fold):
    folder, filename = WEIGHT_LAYOUT[kind]
    path = os.path.join(weights_root, folder, filename.format(fold=fold))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing {kind} fold {fold} checkpoint: {path}")
    return path


def validate_csv_on_disk(csv_path, expected_image_ids):
    """
    Strict read-back validator enforcing EVERY rule in Official PDF Section I(2) & III(1):
      - Exact header: image_id,class_id,xc,yc,bw,bh,score
      - Every image_id is in expected_image_ids (exact string match, e.g. '001'..'160')
      - class_id in {0, 1}
      - Finite floats: 0 <= xc, yc <= 1; 0 < bw, bh <= 1; 0 <= score <= 1
      - Zero exact duplicate rows
    """
    assert os.path.isfile(csv_path), f"Missing predictions.csv: {csv_path}"
    expected_set = set(expected_image_ids)
    errors = []
    seen_rows = set()
    row_count = 0
    imgs_with_pred = set()

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise AssertionError("predictions.csv is completely empty")
        if header != CSV_HEADER:
            errors.append(f"Invalid header: expected {CSV_HEADER}, got {header}")

        for line_no, row in enumerate(reader, start=2):
            if len(row) != 7:
                errors.append(f"Line {line_no}: expected 7 columns, got {len(row)} ({row})")
                continue
            row_key = tuple(row)
            if row_key in seen_rows:
                errors.append(f"Line {line_no}: exact duplicate row {row}")
                continue
            seen_rows.add(row_key)
            row_count += 1

            img_id, cls_s, xc_s, yc_s, bw_s, bh_s, sc_s = row
            if img_id not in expected_set:
                errors.append(f"Line {line_no}: unknown/malformed image_id '{img_id}'")
            else:
                imgs_with_pred.add(img_id)

            try:
                cls_v = int(cls_s)
                if str(cls_v) != cls_s or cls_v not in (0, 1):
                    errors.append(f"Line {line_no}: invalid class_id '{cls_s}'")
                xc, yc, bw, bh, sc = map(float, (xc_s, yc_s, bw_s, bh_s, sc_s))
            except Exception as exc:
                errors.append(f"Line {line_no}: parse error ({exc}) in {row}")
                continue

            if not all(np.isfinite([xc, yc, bw, bh, sc])):
                errors.append(f"Line {line_no}: NaN/Inf values {row}")
            elif not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0 and 0.0 <= sc <= 1.0):
                errors.append(f"Line {line_no}: out-of-range values {row}")

    assert len(errors) == 0, f"CSV READ-BACK VALIDATION FAILED ({len(errors)} errors): {errors[:5]}"
    return {"total_rows": row_count, "images_with_pred": len(imgs_with_pred), "expected_images": len(expected_set)}


def make_sanity_contact_sheet(vis_paths, out_path, n_cols=5, n_rows=4, cell_w=360, cell_h=270):
    """Build a crisp 4x5 visual contact sheet of 20 evenly spaced predictions for QA."""
    if not vis_paths:
        return
    n_target = min(len(vis_paths), n_cols * n_rows)
    idxs = np.linspace(0, len(vis_paths) - 1, n_target, dtype=int)
    canvas = np.full((n_rows * cell_h, n_cols * cell_w, 3), 18, dtype=np.uint8)
    for k, idx in enumerate(idxs):
        r, c = divmod(k, n_cols)
        img = cv2.imread(vis_paths[idx], cv2.IMREAD_COLOR)
        if img is None:
            continue
        ih, iw = img.shape[:2]
        scale = min((cell_w - 8) / float(iw), (cell_h - 28) / float(ih))
        nw, nh = int(round(iw * scale)), int(round(ih * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        x0 = c * cell_w + (cell_w - nw) // 2
        y0 = r * cell_h + 24 + (cell_h - 28 - nh) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
        cv2.putText(
            canvas,
            os.path.basename(vis_paths[idx]),
            (c * cell_w + 8, r * cell_h + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(out_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def validate_and_export(
    predictions,
    img_meta,
    out_dir,
    min_export_conf=0.001,
    write_conf=True,
    save_vis=False,
    img_dir=None,
    max_det_per_img=100,
):
    txt_dir = os.path.join(out_dir, "labels_txt")
    os.makedirs(txt_dir, exist_ok=True)
    vis_dir = os.path.join(out_dir, "vis_preview")
    if save_vis:
        os.makedirs(vis_dir, exist_ok=True)

    # 1. Pre-filter raw integrity check (catches missing filenames & NaN/Inf BEFORE conf filtering!)
    errors = []
    expected_fns = set(img_meta.keys())
    pred_fns = set(predictions.keys())
    missing_fns = sorted(expected_fns - pred_fns)
    extra_fns = sorted(pred_fns - expected_fns)
    if missing_fns:
        errors.append(f"Missing predictions for {len(missing_fns)} images: {missing_fns[:5]}")
    if extra_fns:
        errors.append(f"Unexpected predictions for {len(extra_fns)} unknown images: {extra_fns[:5]}")

    for fn in sorted(expected_fns & pred_fns):
        raw_ps = predictions[fn]
        if not isinstance(raw_ps, list):
            errors.append(f"{fn}: predictions entry is not a list")
            continue
        for idx_p, p in enumerate(raw_ps):
            try:
                cls = int(p["cls"])
                xc, yc, bw, bh = map(float, p["bbox"])
                conf = float(p["conf"])
            except Exception as exc:
                errors.append(f"{fn}[{idx_p}]: malformed prediction entry ({exc})")
                continue
            if cls not in (0, 1):
                errors.append(f"{fn}[{idx_p}]: invalid cls {cls}")
            if not all(np.isfinite([xc, yc, bw, bh, conf])):
                errors.append(f"{fn}[{idx_p}]: NaN/Inf in raw prediction {[xc, yc, bw, bh, conf]}")
            elif not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0 and 0.0 <= conf <= 1.0):
                errors.append(f"{fn}[{idx_p}]: out-of-range coords {[xc, yc, bw, bh, conf]}")

    assert len(errors) == 0, f"RAW PREDICTION VALIDATION FAILED ({len(errors)} errors): {errors[:5]}"

    # 2. Filter, sort, write official predictions.csv AND per-image TXT files
    n_imgs = len(img_meta)
    total_boxes_all = 0
    boxes_at_25 = 0
    ben_25, mal_25, empty_25 = 0, 0, 0
    top1_ben, top1_mal, empty_all = 0, 0, 0
    expected_line_counts = {}
    csv_rows = []
    seen_csv_rows = set()
    expected_ids = []
    vis_paths = []

    for fn in sorted(img_meta.keys()):
        stem = os.path.splitext(fn)[0]
        expected_ids.append(stem)
        ps = sorted(
            [p for p in predictions[fn] if float(p["conf"]) >= min_export_conf],
            key=lambda x: -float(x["conf"]),
        )[:max_det_per_img]
        lines = []
        n25 = 0
        if len(ps) == 0:
            empty_all += 1
        else:
            if int(ps[0]["cls"]) == 1:
                top1_mal += 1
            else:
                top1_ben += 1

        for p in ps:
            cls = int(p["cls"])
            xc, yc, bw, bh = map(float, p["bbox"])
            conf = float(p["conf"])
            row_tuple = (stem, str(cls), f"{xc:.6f}", f"{yc:.6f}", f"{bw:.6f}", f"{bh:.6f}", f"{conf:.6f}")
            if row_tuple in seen_csv_rows:
                continue  # Guarantee zero exact duplicate rows after 6-decimal rounding
            seen_csv_rows.add(row_tuple)
            csv_rows.append(row_tuple)

            if write_conf:
                lines.append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {conf:.6f}")
            else:
                lines.append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            total_boxes_all += 1
            if conf >= 0.25:
                n25 += 1
                boxes_at_25 += 1
                if cls == 0:
                    ben_25 += 1
                else:
                    mal_25 += 1
        if n25 == 0:
            empty_25 += 1

        txt_path = os.path.join(txt_dir, stem + ".txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        expected_line_counts[stem + ".txt"] = len(lines)

        if save_vis and img_dir:
            bgr = cv2.imread(os.path.join(img_dir, fn), cv2.IMREAD_COLOR)
            h, w = bgr.shape[:2]
            for p in ps:
                if p["conf"] < 0.25:
                    continue
                x1, y1, x2, y2 = map(int, xywh_norm_to_xyxy_px(p["bbox"], w, h))
                color = (0, 0, 255) if p["cls"] == 1 else (255, 160, 0)
                lbl = f"{'Mal' if p['cls']==1 else 'Ben'} {p['conf']:.2f}"
                cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
                cv2.putText(bgr, lbl, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            vp = os.path.join(vis_dir, fn)
            cv2.imwrite(vp, bgr)
            vis_paths.append(vp)

    # Write official predictions.csv (UTF-8 without BOM, LF line endings)
    csv_path = os.path.join(out_dir, "predictions.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(CSV_HEADER)
        writer.writerows(csv_rows)

    if save_vis and vis_paths:
        make_sanity_contact_sheet(vis_paths, os.path.join(out_dir, "sanity_grid_20.jpg"))

    # 3. Read-back verification of official predictions.csv
    csv_stats = validate_csv_on_disk(csv_path, expected_ids)
    assert csv_stats["total_rows"] == len(csv_rows), f"CSV row count mismatch: {csv_stats['total_rows']} vs {len(csv_rows)}"
    csv_sha = sha256_file(csv_path)

    # 4. Read-back verification of per-image TXT files on disk
    expected_cols = 6 if write_conf else 5
    readback_errors = []
    for txt_fn, exp_cnt in sorted(expected_line_counts.items()):
        txt_path = os.path.join(txt_dir, txt_fn)
        if not os.path.isfile(txt_path):
            readback_errors.append(f"Missing written file: {txt_fn}")
            continue
        with open(txt_path, "r", encoding="utf-8") as f:
            raw_lines = [l.strip() for l in f if l.strip()]
        if len(raw_lines) != exp_cnt:
            readback_errors.append(f"{txt_fn}: line count mismatch ({len(raw_lines)} vs {exp_cnt})")
        for li, line in enumerate(raw_lines):
            parts = line.split()
            if len(parts) != expected_cols:
                readback_errors.append(f"{txt_fn}:{li+1}: expected {expected_cols} cols, got {len(parts)}")
                continue
            cls_v = int(parts[0])
            vals = list(map(float, parts[1:]))
            if cls_v not in (0, 1) or not all(np.isfinite(vals)):
                readback_errors.append(f"{txt_fn}:{li+1}: invalid values {parts}")
            elif not (0.0 <= vals[0] <= 1.0 and 0.0 <= vals[1] <= 1.0 and 0.0 < vals[2] <= 1.0 and 0.0 < vals[3] <= 1.0):
                readback_errors.append(f"{txt_fn}:{li+1}: bbox out of range {vals[:4]}")
            elif write_conf and not (0.0 <= vals[4] <= 1.0):
                readback_errors.append(f"{txt_fn}:{li+1}: conf out of range {vals[4]}")

    assert len(readback_errors) == 0, f"TXT READ-BACK VALIDATION FAILED ({len(readback_errors)} errors): {readback_errors[:5]}"

    summary = {
        "n_images": n_imgs,
        "csv_path": csv_path,
        "csv_sha256": csv_sha,
        "total_rows_exported": total_boxes_all,
        "images_with_pred_all": csv_stats["images_with_pred"],
        "empty_imgs_all": empty_all,
        "top1_benign": top1_ben,
        "top1_malignant": top1_mal,
        "boxes_at_025": boxes_at_25,
        "benign_at_025": ben_25,
        "malignant_at_025": mal_25,
        "empty_imgs_at_025": empty_25,
        "min_export_conf": min_export_conf,
        "max_det_per_img": max_det_per_img,
    }
    print("\n================ OFFICIAL SUBMISSION INTEGRITY CHECK PASSED (PRE-FILTER + CSV & TXT READ-BACK) ================")
    print(f"Official CSV:          {csv_path} (SHA256={csv_sha[:16]}...)")
    print(f"Images exported:       {n_imgs} (with pred={csv_stats['images_with_pred']}/{n_imgs}, empty_all={empty_all})")
    print(f"Total rows exported:   {total_boxes_all} (min_conf={min_export_conf}, max_det={max_det_per_img})")
    print(f"Top-1 class split:     Benign={top1_ben}, Malignant={top1_mal} ({100*top1_mal/max(top1_ben+top1_mal,1):.1f}% mal)")
    print(f"Boxes @conf>=0.25:     {boxes_at_25} (avg {boxes_at_25/max(n_imgs,1):.2f}/img) | Benign={ben_25}, Malignant={mal_25} ({100*mal_25/max(boxes_at_25,1):.1f}%) | Empty@0.25={empty_25}")
    return summary


def match_views(ref, view_lists, w, h):
    """Pick the first highest-IoU match per view at the E5-A IoU threshold."""
    anchor = xywh_norm_to_xyxy_px(ref, w, h)[None]
    matches = []
    for view in view_lists:
        if not view:
            continue
        edges = np.array([xywh_norm_to_xyxy_px(box["bbox"], w, h) for box in view])
        ious = compute_iou_matrix(anchor, edges)[0]
        index = int(np.argmax(ious))
        if ious[index] >= 0.55:
            matches.append(view[index])
    return matches


def pixel_variance(w, h):
    return np.square(1.0 / np.array([w, h, w, h], dtype=float)) / 12.0


@dataclass
class Stream:
    mean: np.ndarray
    tau2: np.ndarray
    strength: float
    n: int


def describe_streams(matches, w, h):
    """Estimate epistemic scatter over the TTA views of each individual checkpoint."""
    floor = pixel_variance(w, h)
    streams = {}
    aleatoric_samples = []
    for (family, fold), views in matches.items():
        if not views:
            continue
        edges = box_to_xyxy(np.asarray([view["bbox"] for view in views], dtype=float))
        confidence = np.square([view["s_loc"] for view in views])
        weights = confidence[:, None]
        if family.endswith(":dfinel"):
            native = np.square([view["fdr_edge_std_image"] for view in views])
            weights = weights / (native + floor)
            aleatoric_samples.extend(zip(confidence, native))
        total = weights.sum(axis=0)
        mean = (weights * edges).sum(axis=0) / total
        tau2 = (weights * (edges - mean) ** 2).sum(axis=0) / total
        streams[family, fold] = Stream(mean, tau2, float(confidence.sum()), len(views))
    replicated = [stream.tau2 for stream in streams.values() if stream.n > 1]
    borrowed = np.mean(replicated, axis=0) if replicated else np.zeros(4)
    for stream in streams.values():
        if stream.n == 1:
            stream.tau2 = borrowed
    shared = np.zeros(4)
    if aleatoric_samples:
        weights, values = zip(*aleatoric_samples)
        shared = np.average(values, axis=0, weights=weights)
    return streams, shared


def box_from_edges(edges, fallback):
    bounded = np.clip(edges, 0, 1)
    if np.all(bounded[2:] - bounded[:2] > 1e-4):
        return xyxy_to_box(bounded).tolist()
    return fallback


def vote(ref, streams, w, h, *, shared=0.0):
    if not streams:
        return ref, {}
    means = np.array([stream.mean for stream in streams.values()])
    floor = pixel_variance(w, h)
    weights = np.array([stream.strength / (stream.tau2 + shared + floor)
                        for stream in streams.values()])
    weights /= weights.sum(axis=0)
    return box_from_edges((means * weights).sum(axis=0), ref), dict(zip(streams, weights))


def dedup_voted_candidates(items, img_meta, iou_thr=0.55):
    """Apply the E5-A localization-ranked NMS and its deterministic tie breaks."""
    by_filename = defaultdict(list)
    for item in items:
        by_filename[item["filename"]].append(item)
    kept = []
    collapsed_images = 0
    for fn, candidates in sorted(by_filename.items()):
        ranked = sorted(candidates, key=lambda item: (
            -item["s_loc"], -item.get("q_bal3", item["q_matched"]), tuple(item["ref_bbox"]),
        ))
        w, h = img_meta[fn]["w"], img_meta[fn]["h"]
        boxes = np.array([xywh_norm_to_xyxy_px(item["ref_bbox"], w, h) for item in ranked])
        ious = compute_iou_matrix(boxes, boxes)
        survivors = []
        for index, item in enumerate(ranked):
            if not np.any(ious[index, survivors] >= iou_thr):
                survivors.append(index)
                kept.append(item)
        collapsed_images += len(survivors) < len(ranked)
    return kept, {
        "candidates_before": len(items),
        "candidates_after": len(kept),
        "removed_candidates": len(items) - len(kept),
        "images_with_collapsed_duplicates": collapsed_images,
    }


def pack_quality_views(views, w, h):
    edges, offsets = [], []
    for view in views:
        if view:
            offsets.append(len(edges))
            edges.extend(xywh_norm_to_xyxy_px(box["bbox"], w, h) for box in view)
    return np.asarray(edges, dtype=float).reshape(-1, 4), offsets


def matched_ious(anchor, packed):
    edges, offsets = packed
    if not offsets:
        return np.empty(0)
    maxima = np.maximum.reduceat(compute_iou_matrix(anchor, edges)[0], offsets)
    return maxima[maxima >= 0.55]


def matched_probabilities(anchor, raw_views):
    """Use per-class cluster maxima within each qualified D-FINE raw view."""
    probabilities = []
    for boxes, scores in raw_views:
        overlap = compute_iou_matrix(anchor, boxes)[0] >= 0.55
        if overlap.any():
            p0, p1 = scores[overlap].max(axis=0).astype(float)
            if max(p0, p1) >= DFINE_FLOOR:
                probabilities.append(float(p1 / (p0 + p1 + 1e-8)))
    return probabilities


def emit_calibrated_predictions(box_items, p_s2_arr, mode="primary"):
    beta, dual = {"primary": (0.75, True), "primary_1cls": (1.0, False)}[mode]
    final_preds = defaultdict(list)
    for box, p_cls in zip(box_items, p_s2_arr, strict=True):
        pf = 0.60 * float(box["p_det_tri_bag"]) + 0.40 * float(p_cls)
        cid = int(pf >= 0.50)
        p_prim = pf if cid == 1 else 1.0 - pf
        q_mult = np.sqrt(box["q_matched"])
        score = float(np.clip(box["s_loc"] * np.power(p_prim, beta) * q_mult, 0.0, 1.0))
        preds = final_preds[box["filename"]]
        preds.append({"cls": cid, "bbox": box["ref_bbox"], "conf": score})
        if dual:
            score = float(np.clip(0.48 * box["s_loc"] * np.power(1.0 - p_prim, beta) * q_mult, 0.0, 0.249))
            preds.append({"cls": 1 - cid, "bbox": box["ref_bbox"], "conf": score})
    return final_preds


def extract_legacy_views(weight_path, kind, image_paths, img_meta, device_str):
    views = {os.path.basename(path): [] for path in image_paths}
    raw = {fn: [] for fn in views}
    floor = RTDETR_BG_FLOOR if kind == "rtdetr" else 0.0
    for size, flipped in VIEWS:
        predict = run_yolo_predict_flipped if flipped else run_yolo_predict_orig
        predictions = predict(weight_path, image_paths, imgsz=size, device=device_str)
        for fn in views:
            w, h = img_meta[fn]["w"], img_meta[fn]["h"]
            dedup = deduplicate_stage1_boxes(predictions[fn], w, h, iou_thr=0.55)
            views[fn].append([box for box in dedup if box["det_conf"] >= floor])

    device = torch.device(device_str)
    detector = YOLO(weight_path)
    detector.model.to(device).eval()
    # Match the original extraction batch size, including LetterBox auto-shape decisions.
    for start in range(0, len(image_paths), 16):
        paths = image_paths[start:start + 16]
        if kind == "rtdetr":
            orig = extract_rtdetr_raw_queries_batch(detector, paths, device=device)
            flipped = extract_rtdetr_raw_queries_batch(detector, paths, flipped=True, device=device)
        else:
            orig = extract_raw_prenms_anchors_batch(detector, paths, device=device)
            flipped = extract_raw_prenms_anchors_flipped_batch(detector, paths, device=device)
        for path, orig_view, flipped_view in zip(paths, orig, flipped, strict=True):
            raw[os.path.basename(path)].extend((orig_view, flipped_view))
    return views, raw


_MANIFEST_CACHE = {}


def _load_expected_manifest_hashes(weights_root):
    root_abs = os.path.abspath(weights_root)
    if root_abs not in _MANIFEST_CACHE:
        manifest_path = os.path.join(root_abs, "weights_manifest.json")
        expected = {}
        if os.path.isfile(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data.get("files", []):
                rel = os.path.normpath(item["path"])
                expected[rel] = item["sha256"]
        _MANIFEST_CACHE[root_abs] = expected
    return _MANIFEST_CACHE[root_abs]


def audit_checkpoint(weights_root, kind, fold, entries, label):
    path = resolve_weight_path(weights_root, kind, fold)
    digest = sha256_file(path)
    expected_map = _load_expected_manifest_hashes(weights_root)
    if expected_map:
        rel = os.path.normpath(os.path.relpath(os.path.abspath(path), os.path.abspath(weights_root)))
        if rel not in expected_map:
            raise ValueError(f"Checkpoint {rel} missing from weights_manifest.json")
        if expected_map[rel] != digest:
            raise ValueError(f"Checkpoint SHA-256 mismatch for {rel}: expected {expected_map[rel]}, got {digest}")
    entries.append({label: kind, "fold": fold, "path": path, "sha256": digest})
    return path


def run_stage1_extract_for_subset(folds, image_paths, img_meta, weights_root, device_str, entries):
    # Family-major order preserves the original four-stream order in OOF replay.
    views_by_stream, raw_by_stream = {}, {}
    for kind in DETECTOR_STREAMS:
        for fold in folds:
            weight_path = audit_checkpoint(weights_root, kind, fold, entries, "arch")
            print(f"  [Stage 1] Fold {fold} {kind} on {len(image_paths)} images", flush=True)
            if kind.endswith(":dfinel"):
                views, raw = extract_dfine_views(weight_path, image_paths, img_meta, torch.device(device_str))
            else:
                views, raw = extract_legacy_views(weight_path, kind, image_paths, img_meta, device_str)
            views_by_stream[kind, fold], raw_by_stream[kind, fold] = views, raw
    return views_by_stream, raw_by_stream


def fuse_stage1_candidates(filenames, views_by_stream, raw_by_stream, img_meta, residual_px, min_export_conf):
    """Build legacy seeds, vote, then recompute consensus and class scores on calibrated boxes."""
    items = []
    for fn in filenames:
        w, h = img_meta[fn]["w"], img_meta[fn]["h"]
        views = {stream: images[fn] for stream, images in views_by_stream.items()}
        legacy = [stream for stream in views if stream[0] in DETECTOR_STREAMS[:2]]
        base = [view for stream in legacy for view in views[stream][:2]]
        aux = [view for stream in legacy for view in views[stream][2:]]
        raw_legacy = [view for stream in legacy for view in raw_by_stream[stream][fn]]
        raw_dfine = [view for stream in views if stream not in legacy for view in raw_by_stream[stream][fn]]
        packed = {
            family: pack_quality_views([view for (kind, _), bank in views.items() if kind == family
                                        for view in bank], w, h)
            for family in DETECTOR_STREAMS
        }
        bias = None if residual_px is None else 0.5 * np.asarray(residual_px) / np.array([w, h, w, h])

        seeds = wbf_core_refined(base, w, h, cluster_iou=0.55, core_iou=0.68, coord_power=2.0)
        for seed in seeds:
            # All final confidences are bounded by s_loc.
            if seed["s_loc"] < min_export_conf:
                continue
            anchor = xywh_norm_to_xyxy_px(seed["bbox"], w, h)
            p_dets = []
            for boxes, scores in raw_legacy:
                p0, p1 = cluster_max_2cls(anchor, boxes, scores, iou_thr=0.55)
                p_dets.append(p1 / (p0 + p1 + 1e-8))
            p_r5ab = float(np.mean(p_dets))
            ref = refine_box_coords(seed, aux, w, h, match_iou=0.65, power=2.0, base_mult=len(base))
            matched = {stream: match_views(ref, bank, w, h) for stream, bank in views.items()}
            streams, _ = describe_streams(matched, w, h)
            box, _ = vote(ref, streams, w, h, shared=0.0)
            if bias is not None:
                box = box_from_edges(box_to_xyxy(np.asarray(box)) + bias, box)

            final_anchor = xywh_norm_to_xyxy_px(box, w, h)[None]
            per_family = [matched_ious(final_anchor, packed[family]) for family in DETECTOR_STREAMS]
            all_ious = np.concatenate(per_family)
            q = float(all_ious.mean()) if len(all_ious) else 0.50
            # The audited E5-A NMS used the balanced quality for exact s_loc ties.
            yolo, rt, first, second = [float(v.mean()) if len(v) else 0.50 for v in per_family]
            q_bal3 = (yolo + rt + 0.5 * (first + second)) / 3
            dfine_probs = matched_probabilities(final_anchor, raw_dfine)
            p_bag = float(np.mean(dfine_probs)) if dfine_probs else None
            items.append({
                "filename": fn, **seed, "ref_bbox": box, "q_matched": q, "q_bal3": q_bal3,
                "p_det_r5ab": p_r5ab, "p_dfinel_bag": p_bag,
                "p_det_tri_bag": (2 * p_r5ab + p_bag) / 3 if dfine_probs else p_r5ab,
            })
    return dedup_voted_candidates(items, img_meta, iou_thr=0.55)


def score_stage2_branch(branch, path, items, img_cache, img_meta, device):
    if branch in ("e4v2a_cnx", "e4v2b_swin"):
        name = "cnx" if branch == "e4v2a_cnx" else "swin"
        model = load_anatomical_classifier(path, name, device)
        return predict_anat4zone(model, name, items, img_cache, img_meta, device, hflip_tta=True).astype(np.float64)

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if branch == "s2_tight":
        model = SpecialistClassifier(BACKBONE, use_pixel_ar=False, pretrained=False)
    else:
        model = MultiTaskROIRefinerNet(BACKBONE, drop_rate=0.25, pretrained=False)
    model.load_state_dict(cast_state_dict_float32(checkpoint["state_dict"]), strict=True)
    model.to(device).eval()
    if branch == "s2_tight":
        # E5-A used the same 256-candidate outer chunks and 32-candidate forwards.
        return np.concatenate([
            predict_probs(model, items[start:start + 256], img_cache, "tight", 384,
                          checkpoint["ar_mean"], checkpoint["ar_std"], device, hflip_tta=True)
            for start in range(0, len(items), 256)
        ])
    dimensions = {fn: (meta["w"], meta["h"]) for fn, meta in img_meta.items()}
    scores = []
    for start in range(0, len(items), 256):
        outputs = predict_multitask_roi(model, items[start:start + 256], img_cache, dimensions,
                                        device, img_size=384, hflip_tta=True)
        scores.extend(item["p_cls_roi"] for item in outputs)
    return np.asarray(scores, dtype=np.float64)


def run_stage2_score(folds, items, img_cache, img_meta, weights_root, device, entries):
    branches = []
    for branch in STAGE2_BRANCHES:
        fold_probs = []
        for fold in folds:
            path = audit_checkpoint(weights_root, branch, fold, entries, "branch")
            if items:
                print(f"  [Stage 2] Fold {fold} {branch} on {len(items)} boxes", flush=True)
                with inference_tf32(device):
                    fold_probs.append(score_stage2_branch(branch, path, items, img_cache, img_meta, device))
        if items:
            branches.append(np.mean(fold_probs, axis=0))
    return np.stack(branches, axis=1).mean(axis=1) if items else np.empty(0, dtype=np.float64)


def fold_subsets(img_files, fold_map_csv):
    if fold_map_csv is None:
        return [(tuple(range(5)), img_files)]
    with open(fold_map_csv, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    fold_map = {row["filename"]: int(row["fold"]) for row in rows}
    if len(fold_map) != len(rows) or any(fold not in range(5) for fold in fold_map.values()):
        raise ValueError("The fold map must give each filename one fold from 0 to 4.")
    missing = set(img_files).difference(fold_map)
    if missing:
        raise ValueError(f"Missing fold assignments for {sorted(missing)[:5]}")
    selected = set(img_files)
    # Preserve CSV order, which defined the OOF preprocessing batches.
    by_fold = defaultdict(list)
    for fn, fold in fold_map.items():
        if fn in selected:
            by_fold[fold].append(fn)
    return [((fold,), by_fold[fold]) for fold in sorted(by_fold)]


def main():
    parser = argparse.ArgumentParser(description="ISICDM 2026 Challenge 2 R6 inference and CSV export")
    parser.add_argument("--test-dir", required=True, help="Directory of input ultrasound images")
    parser.add_argument("--out-dir", required=True, help="Output directory for CSV, JSON, TXT, and previews")
    parser.add_argument("--weights-root", default="./weights", help="Root of the standalone checkpoint directory")
    parser.add_argument("--device", default="cuda:0", help="PyTorch device among visible devices, or cpu")
    parser.add_argument("--mode", choices=["primary", "primary_1cls"], default="primary")
    parser.add_argument("--fold-map-csv", help="Optional filename-to-fold CSV for held-out OOF replay")
    parser.add_argument("--no-bias-calib", action="store_true", help="Use the pure epistemic vote")
    parser.add_argument("--min-export-conf", type=float, default=0.001)
    parser.add_argument("--max-det-per-img", type=int, default=100)
    parser.add_argument("--no-conf", action="store_true", help="Omit confidences from auxiliary TXT files")
    parser.add_argument("--save-vis", action="store_true", help="Save overlays and a 20-image contact sheet")
    parser.add_argument("--max-images", type=int, default=0, help="Cap input image count (0 = all)")
    args = parser.parse_args()
    if not 0.0 <= args.min_export_conf <= 1.0 or args.max_det_per_img < 1 or args.max_images < 0:
        parser.error("Invalid confidence threshold or image/detection limit")

    t0 = time.perf_counter()
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("--device must be cpu or a CUDA device")
    if device.type == "cuda":
        device = torch.device("cuda", 0 if device.index is None else device.index)
        torch.cuda.set_device(device)
    device_str = str(device)
    torch.set_num_threads(2)
    cv2.setNumThreads(0)

    img_files = sorted(f for f in os.listdir(args.test_dir) if f.lower().endswith(IMG_EXTS))
    if args.max_images:
        img_files = img_files[:args.max_images]
    if not img_files:
        raise ValueError(f"No supported images in {args.test_dir}")
    if len({os.path.splitext(fn)[0] for fn in img_files}) != len(img_files):
        raise ValueError("Input filenames must have distinct stems for CSV image IDs.")
    subsets = fold_subsets(img_files, args.fold_map_csv)
    for fold in sorted({fold for folds, _ in subsets for fold in folds}):
        for kind in WEIGHT_LAYOUT:
            resolve_weight_path(args.weights_root, kind, fold)

    os.makedirs(args.out_dir, exist_ok=True)
    img_cache, img_meta = {}, {}
    res_counts = defaultdict(int)
    for fn in img_files:
        path = os.path.join(args.test_dir, fn)
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to read image: {path}")
        h, w = bgr.shape[:2]
        img_cache[fn] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_meta[fn] = {"w": w, "h": h}
        res_counts[f"{w}x{h}"] += 1

    print(f"[Pre-flight] {args.mode} on {device_str}, {len(img_files)} images", flush=True)
    weight_audit = {"stage1": [], "stage2": []}
    final_preds = {fn: [] for fn in img_files}
    nms_audit = defaultdict(int)
    stage1_sec = stage2_sec = 0.0
    for folds, filenames in subsets:
        started = time.perf_counter()
        paths = [os.path.join(args.test_dir, fn) for fn in filenames]
        views, raw = run_stage1_extract_for_subset(
            folds, paths, img_meta, args.weights_root, device_str, weight_audit["stage1"],
        )
        residuals = None
        if not args.no_bias_calib:
            residuals = FOLD_MEDIAN_RESIDUAL_PX[folds[0]] if args.fold_map_csv else MEAN_MEDIAN_RESIDUAL_PX
        items, nms = fuse_stage1_candidates(filenames, views, raw, img_meta, residuals, args.min_export_conf)
        del views, raw
        stage1_sec += time.perf_counter() - started
        for key, value in nms.items():
            nms_audit[key] += value

        started = time.perf_counter()
        p_s2 = run_stage2_score(folds, items, img_cache, img_meta, args.weights_root, device, weight_audit["stage2"])
        final_preds.update(emit_calibrated_predictions(items, p_s2, mode=args.mode))
        stage2_sec += time.perf_counter() - started

    export_summary = validate_and_export(
        final_preds, img_meta, args.out_dir, min_export_conf=args.min_export_conf,
        write_conf=not args.no_conf, save_vis=args.save_vis, img_dir=args.test_dir,
        max_det_per_img=args.max_det_per_img,
    )
    elapsed = time.perf_counter() - t0
    out_json = os.path.join(args.out_dir, "predictions.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "meta": {
                    "pipeline": "R6_E5a_4Stream_SepSeeds_SymEpistemic_Det60_All4S2_40",
                    "mode": args.mode,
                    "bias_calibration": not args.no_bias_calib,
                    "fold_map_csv": args.fold_map_csv,
                    "detector_views_per_image": 24 if args.fold_map_csv else 120,
                    "device": device_str,
                    "elapsed_sec": round(elapsed, 2),
                    "stage1_sec": round(stage1_sec, 2),
                    "stage2_sec": round(stage2_sec, 2),
                    "ms_per_image": round(1000.0 * elapsed / len(img_files), 2),
                    "resolutions": dict(res_counts),
                    "voted_box_nms": dict(nms_audit),
                    "export_summary": export_summary,
                    "weights_audit": weight_audit,
                },
                "predictions": final_preds,
            },
            f,
            indent=2,
            allow_nan=False,
        )
    print(f"Total end-to-end runtime {elapsed:.2f}s ({1000.0 * elapsed / len(img_files):.1f} ms/img) -> {out_json}")


if __name__ == "__main__":
    main()
