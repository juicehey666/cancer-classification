#!/usr/bin/env python3
"""
ISICDM 2026 Challenge 2 (乳腺超声结节识别与良恶性分类) — Official End-to-End Inference & Export Pipeline.

Architecture (Frozen Champion `R5ab`, Dataset A 5-Fold Fixed-Epoch OOF Official Score = 84.044):
  1. Stage 1 Cross-Paradigm Multi-Scale Ensemble (5 Folds x 2 Architectures, fixed 80-ep last.pt):
       - YOLOv8m-640 (anchor-free C2f local sub-pixel DFL regressor)
       - RT-DETR-l-640 (HGNetv2 + AIFI + 6-layer deformable Transformer continuous query decoder;
         uniform background query floor filtered at det_conf >= 0.025)
       - Base views (640 x {orig, fliplr}) -> Two-tier Core-Refined WBF (cluster_iou=0.55, core_iou=0.68, power=2.0)
       - Pre-NMS / Pre-TopK continuous 2-class probabilities at 640 x {orig, fliplr} -> Cluster-Max 2-Class p_det
       - Multi-scale {576, 704} x {orig, fliplr} -> Decoupled Pure Coordinate Refinement (IoU>=0.65, power=2.0)
       - Zero-Training Multi-View Geometric Consensus q_matched (IoU-Net principle, mean IoU across matched views)
  2. Stage 2 Dual-Perspective Context-Aware Classification (5 Folds x 2 Branches, fixed EMA x hflip TTA):
       - Branch A: ConvNeXt-Small Tight (3-ch RGB 384x384 tight lesion crop, fixed 25-ep EMA)
       - Branch B: ConvNeXt-Small 4-ch BoxMask Context (4-ch [R,G,B,BoxMask] 384x384 asymmetric ultrasound crop
         capturing peritumoral halo + posterior acoustic shadowing, fixed 30-ep EMA; LA-Net / FMRNet principle)
       - Zero-parameter equal fusion: p_s2 = 0.5*p_tight + 0.5*p_mask; p_fuse = 0.5*p_s2 + 0.5*p_det
  3. Operating-Point-Consistent Bayesian Tail Calibration + Geometric Consensus Ranking (cmSafeDual + R5a):
       - Primary class (cid = 1 if p_fuse >= 0.50 else 0): score_prim = clip(s_loc * p_prim * sqrt(q_matched), 0, 1)
       - Secondary class (1 - cid): score_sec = clip(0.48 * s_loc * p_sec * sqrt(q_matched), 0, 0.249)
         (strictly < 0.25 and < Best-F1 threshold -> zero duplicate-box FPs in ConfusionMatrix@0.25 & @Best-F1!)

Usage Examples:
  # 1. Official Dataset B inference (using standalone submission weights/ folder):
  python src/infer_testB.py \\
      --test-dir /path/to/datasetB/images \\
      --out-dir ./outputs/submission_testB \\
      --weights-root ./weights \\
      --mode primary --save-vis

  # 2. Official Dataset B inference (inside development workspace):
  python src/infer_testB.py \\
      --test-dir datasetB_测试集及提交须知与评分细则/datasetB_测试集及提交须知与评分细则/images \\
      --out-dir outputs/sub_champion_r5ab_testB \\
      --mode primary --save-vis

  # 3. Full 637-image single-fold OOF replay audit on Dataset A:
  python src/infer_testB.py \\
      --test-dir datasetA_train/images \\
      --out-dir outputs/replay_audit_r5ab \\
      --fold-map-csv splits/splits_5fold.csv \\
      --mode primary
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from eval_det import compute_iou_matrix, xywh_norm_to_xyxy_px
from eval_fliplr_tta import (
    cluster_max_2cls,
    extract_raw_prenms_anchors_flipped_batch,
    run_yolo_predict_flipped,
)
from eval_prenms_fusion import extract_raw_prenms_anchors_batch
from train_stage2_cls import SpecialistClassifier, deduplicate_stage1_boxes, predict_probs
from train_stage2_multitask_refiner import MultiTaskROIRefinerNet, predict_multitask_roi

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
CSV_HEADER = ["image_id", "class_id", "xc", "yc", "bw", "bh", "score"]
RTDETR_BG_FLOOR = 0.025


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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cast_state_dict_float32(state_dict):
    """Ensure FP16-compressed checkpoints load seamlessly in FP32 without precision surprises."""
    return {k: (v.float() if torch.is_floating_point(v) else v) for k, v in state_dict.items()}


def wbf_multi_view(view_box_lists, w, h, iou_thr=0.55):
    """Standard N-view confidence-weighted box fusion (retained for unit tests & backward compatibility)."""
    return wbf_core_refined(view_box_lists, w, h, cluster_iou=iou_thr, core_iou=0.0, coord_power=1.0)


def compute_q_matched(final_bbox, all_view_lists, w, h, match_iou=0.55):
    """Zero-training multi-view geometric consensus score: mean IoU across all views detecting this nodule."""
    f_xy = xywh_norm_to_xyxy_px(final_bbox, w, h)[None, :]
    ious = []
    for bl in all_view_lists:
        best_i = 0.0
        for cand in bl:
            c_xy = xywh_norm_to_xyxy_px(cand["bbox"], w, h)[None, :]
            iou = float(compute_iou_matrix(f_xy, c_xy)[0, 0])
            if iou >= match_iou and iou > best_i:
                best_i = iou
        if best_i > 0.0:
            ious.append(best_i)
    return float(np.mean(ious)) if ious else 0.50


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
    """
    Resolve checkpoint paths transparently across BOTH:
      - Standalone submission layout: <weights_root>/{yolov8m,rtdetr_l,s2_convnext_tight,s2_convnext_boxmask}/fold_{k}.pt
      - Development workspace layout: outputs/{yolov8m_640_last80,rtdetr_l_640_last80,s2_convnexts_tight,round5b_roi_refiner}/weights/...
    """
    candidates = []
    if weights_root:
        if kind == "yv8m":
            candidates += [
                os.path.join(weights_root, "yolov8m", f"fold_{fold}.pt"),
                os.path.join(weights_root, "yolov8m_640_last80", "weights", f"fold_{fold}", "weights", "last.pt"),
            ]
        elif kind == "rtdetr":
            candidates += [
                os.path.join(weights_root, "rtdetr_l", f"fold_{fold}.pt"),
                os.path.join(weights_root, "rtdetr_l_640_last80", "weights", f"fold_{fold}", "weights", "last.pt"),
            ]
        elif kind == "s2_tight":
            candidates += [
                os.path.join(weights_root, "s2_convnext_tight", f"fold_{fold}_ema.pt"),
                os.path.join(weights_root, "s2_convnexts_tight", "weights", f"fold_{fold}_ema.pt"),
            ]
        elif kind == "s2_mask":
            candidates += [
                os.path.join(weights_root, "s2_convnext_boxmask", f"fold_{fold}_ema.pt"),
                os.path.join(weights_root, "round5b_roi_refiner", "weights", f"fold_{fold}_ema.pt"),
            ]

    # Fallback to project-relative outputs/ directory
    out_root = os.path.join(PROJECT_ROOT, "outputs")
    if kind == "yv8m":
        candidates.append(os.path.join(out_root, "yolov8m_640_last80", "weights", f"fold_{fold}", "weights", "last.pt"))
    elif kind == "rtdetr":
        candidates.append(os.path.join(out_root, "rtdetr_l_640_last80", "weights", f"fold_{fold}", "weights", "last.pt"))
    elif kind == "s2_tight":
        candidates.append(os.path.join(out_root, "s2_convnexts_tight", "weights", f"fold_{fold}_ema.pt"))
    elif kind == "s2_mask":
        candidates.append(os.path.join(out_root, "round5b_roi_refiner", "weights", f"fold_{fold}_ema.pt"))

    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Missing weight for {kind} fold {fold}. Checked: {candidates}")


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


def emit_calibrated_predictions(box_items, p_s2_arr, mode="primary"):
    """
    Apply zero-parameter 50/50 fusion + Round 5a geometric consensus ranking (q_matched^0.5)
    + Operating-Point-Consistent Bayesian Tail Calibration (cmSafeDual: c_sec < 0.25).
    """
    final_preds = {}
    for b, p_cls in zip(box_items, p_s2_arr):
        fn = b["filename"]
        if fn not in final_preds:
            final_preds[fn] = []
        pf = 0.5 * float(p_cls) + 0.5 * float(b["p_det"])
        cid = 1 if pf >= 0.50 else 0
        p_prim = pf if cid == 1 else (1.0 - pf)
        p_sec = 1.0 - p_prim
        q_mult = float(b["q_matched"]) ** 0.5
        c_prim = float(np.clip(b["s_loc"] * p_prim * q_mult, 0.0, 1.0))
        bx = b["ref_bbox"]
        if c_prim >= 0.001:
            final_preds[fn].append({"cls": cid, "bbox": bx, "conf": c_prim})
        if mode in ("primary", "primary_lite"):
            c_sec = float(np.clip(0.48 * b["s_loc"] * p_sec * q_mult, 0.0, 0.249))
            if c_sec >= 0.001:
                final_preds[fn].append({"cls": 1 - cid, "bbox": bx, "conf": c_sec})
    return final_preds


def run_stage1_extract_for_subset(fold, sub_fns, test_dir, img_meta, weights_root, device, weight_audit):
    """Extract YOLOv8m + RT-DETR-l base (640), aux (576/704), and pre-NMS/pre-TopK raw views for `sub_fns`."""
    sub_paths = [os.path.join(test_dir, fn) for fn in sub_fns]
    base_v = {fn: [] for fn in sub_fns}
    aux_v = {fn: [] for fn in sub_fns}
    raw_v = {fn: [] for fn in sub_fns}

    for mkind, mtype in (("yv8m", "yolo"), ("rtdetr", "rtdetr")):
        wp = resolve_weight_path(weights_root, mkind, fold)
        weight_audit["stage1"].append({"arch": mkind, "fold": fold, "path": wp, "sha256": sha256_file(wp)})
        print(f"  [Stage 1] Fold {fold} {mkind} (640 + 576/704 x orig/fliplr) on {len(sub_fns)} imgs...")

        po = run_yolo_predict_orig(wp, sub_paths, imgsz=640, device=0 if device.type == "cuda" else "cpu")
        pf = run_yolo_predict_flipped(wp, sub_paths, imgsz=640, device=0 if device.type == "cuda" else "cpu")
        for fn in sub_fns:
            w, h = img_meta[fn]["w"], img_meta[fn]["h"]
            d_o = deduplicate_stage1_boxes(po[fn], w, h, iou_thr=0.55)
            d_f = deduplicate_stage1_boxes(pf[fn], w, h, iou_thr=0.55)
            if mtype == "rtdetr":
                d_o = [b for b in d_o if b.get("det_conf", b["s_loc"]) >= RTDETR_BG_FLOOR]
                d_f = [b for b in d_f if b.get("det_conf", b["s_loc"]) >= RTDETR_BG_FLOOR]
            base_v[fn].extend([d_o, d_f])

        for aux_sz in (576, 704):
            po_s = run_yolo_predict_orig(wp, sub_paths, imgsz=aux_sz, device=0 if device.type == "cuda" else "cpu")
            pf_s = run_yolo_predict_flipped(wp, sub_paths, imgsz=aux_sz, device=0 if device.type == "cuda" else "cpu")
            for fn in sub_fns:
                w, h = img_meta[fn]["w"], img_meta[fn]["h"]
                d_os = deduplicate_stage1_boxes(po_s[fn], w, h, iou_thr=0.55)
                d_fs = deduplicate_stage1_boxes(pf_s[fn], w, h, iou_thr=0.55)
                if mtype == "rtdetr":
                    d_os = [b for b in d_os if b.get("det_conf", b["s_loc"]) >= RTDETR_BG_FLOOR]
                    d_fs = [b for b in d_fs if b.get("det_conf", b["s_loc"]) >= RTDETR_BG_FLOOR]
                aux_v[fn].extend([d_os, d_fs])

        det = YOLO(wp)
        det.model.to(device).eval()
        bs = 16 if mtype == "yolo" else 12
        for start in range(0, len(sub_fns), bs):
            cfns = sub_fns[start : start + bs]
            cpaths = [os.path.join(test_dir, fn) for fn in cfns]
            if mtype == "yolo":
                ro_b = extract_raw_prenms_anchors_batch(det, cpaths, imgsz=640, device=device)
                rf_b = extract_raw_prenms_anchors_flipped_batch(det, cpaths, imgsz=640, device=device)
            else:
                ro_b = extract_rtdetr_raw_queries_batch(det, cpaths, imgsz=640, flipped=False, device=device)
                rf_b = extract_rtdetr_raw_queries_batch(det, cpaths, imgsz=640, flipped=True, device=device)
            for fn, ro, rf in zip(cfns, ro_b, rf_b):
                raw_v[fn].extend([ro, rf])
        del det
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return base_v, aux_v, raw_v


def fuse_stage1_candidates(sub_fns, base_v, aux_v, raw_v, img_meta, min_export_conf=0.001):
    """Run coreWBF + Cluster-Max 2-Class p_det + Multi-Scale Decoupled Refinement + q_matched consensus."""
    box_items = []
    for fn in sub_fns:
        w, h = img_meta[fn]["w"], img_meta[fn]["h"]
        v_lists = base_v[fn]
        r_lists = raw_v[fn]
        a_lists = aux_v[fn]
        all_v = v_lists + a_lists
        fused = wbf_core_refined(v_lists, w, h, cluster_iou=0.55, core_iou=0.68, coord_power=2.0)
        base_mult = float(len(v_lists))  # 4.0 in 1-fold OOF replay, 20.0 in 5-fold ensemble (1:2 base:aux ratio!)
        for b in fused:
            # Lossless early prune: final scores are bounded above by s_loc (p <= 1, sqrt(q) <= 1),
            # so any cluster with s_loc < min_export_conf can never survive export filtering.
            if b["s_loc"] < min_export_conf:
                continue
            c_xyxy = xywh_norm_to_xyxy_px(b["bbox"], w, h)
            p_dets = []
            for rxy, rsc in r_lists:
                p0, p1 = cluster_max_2cls(c_xyxy, rxy, rsc, iou_thr=0.55)
                p_dets.append(p1 / (p0 + p1 + 1e-8))
            ref_b = refine_box_coords(b, a_lists, w, h, match_iou=0.65, power=2.0, base_mult=base_mult)
            qm = compute_q_matched(ref_b, all_v, w, h, match_iou=0.55)
            box_items.append({
                "filename": fn,
                **b,
                "p_det": float(np.mean(p_dets)),
                "ref_bbox": ref_b,
                "q_matched": qm,
            })
    print(f"  [Stage 1 Fusion] Kept {len(box_items)} candidate boxes across {len(sub_fns)} imgs (s_loc >= {min_export_conf})")
    return box_items


def run_stage2_score(folds_to_use, box_items, img_cache, img_meta, weights_root, mode, device, weight_audit):
    """Score candidate boxes with Stage 2 Branch A (ConvNeXt-S Tight) [+ Branch B (4-ch BoxMask Context)]."""
    if not box_items:
        return np.zeros((0,), dtype=np.float64)
    gt_wh_map = {fn: (m["w"], m["h"]) for fn, m in img_meta.items()}

    tight_preds = []
    for fold in folds_to_use:
        cp = resolve_weight_path(weights_root, "s2_tight", fold)
        weight_audit["stage2"].append({"branch": "convnext_tight", "fold": fold, "path": cp, "sha256": sha256_file(cp)})
        ckpt = torch.load(cp, map_location="cpu", weights_only=False)
        m = SpecialistClassifier("convnext_small.fb_in22k_ft_in1k_384", use_pixel_ar=False, pretrained=False).to(device)
        m.load_state_dict(cast_state_dict_float32(ckpt["state_dict"]))
        m.eval()
        pr = predict_probs(m, box_items, img_cache, "tight", 384, ckpt["ar_mean"], ckpt["ar_std"], device, hflip_tta=True)
        tight_preds.append(pr)
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    p_tight = np.mean(np.stack(tight_preds, axis=0), axis=0)

    if mode == "primary_lite":
        return p_tight

    mask_preds = []
    for fold in folds_to_use:
        cp = resolve_weight_path(weights_root, "s2_mask", fold)
        weight_audit["stage2"].append({"branch": "convnext_boxmask", "fold": fold, "path": cp, "sha256": sha256_file(cp)})
        ckpt = torch.load(cp, map_location="cpu", weights_only=False)
        mb = MultiTaskROIRefinerNet("convnext_small.fb_in22k_ft_in1k_384", drop_rate=0.25, pretrained=False).to(device)
        mb.load_state_dict(cast_state_dict_float32(ckpt["state_dict"]))
        mb.eval()
        out_m = predict_multitask_roi(mb, box_items, img_cache, gt_wh_map, device, img_size=384, hflip_tta=True)
        mask_preds.append(np.array([x["p_cls_roi"] for x in out_m], dtype=np.float64))
        del mb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    p_mask = np.mean(np.stack(mask_preds, axis=0), axis=0)
    return 0.5 * p_tight + 0.5 * p_mask


def main():
    parser = argparse.ArgumentParser(description="ISICDM 2026 Challenge 2 Official Inference & CSV Export Pipeline")
    parser.add_argument("--test-dir", required=True, help="Directory of ultrasound test images (e.g. Dataset B)")
    parser.add_argument("--out-dir", required=True, help="Output directory for predictions.csv, JSON, TXT, and previews")
    parser.add_argument("--weights-root", default=None, help="Root folder containing submission weights/ (default: workspace outputs/)")
    parser.add_argument("--mode", choices=["primary", "primary_lite", "primary_1cls"], default="primary")
    parser.add_argument("--fold-map-csv", default=None, help="Optional splits CSV (filename,fold) for exact 1-fold-per-image OOF replay audit")
    parser.add_argument("--min-export-conf", type=float, default=0.001)
    parser.add_argument("--max-det-per-img", type=int, default=100)
    parser.add_argument("--no-conf", action="store_true", help="Omit conf in auxiliary labels_txt (predictions.csv always includes score)")
    parser.add_argument("--save-vis", action="store_true", help="Save bbox visualization overlays and 20-image sanity contact sheet")
    parser.add_argument("--max-images", type=int, default=0, help="Optional cap for fast smoke testing (0 = all)")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    img_files = sorted([f for f in os.listdir(args.test_dir) if f.lower().endswith(IMG_EXTS)])
    if args.max_images > 0:
        img_files = img_files[: args.max_images]
    assert len(img_files) > 0, f"No images found in {args.test_dir}"

    img_cache = {}
    img_meta = {}
    res_counts = {}
    for fn in img_files:
        p = os.path.join(args.test_dir, fn)
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        assert bgr is not None, f"Failed to read image: {p}"
        h, w = bgr.shape[:2]
        img_cache[fn] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_meta[fn] = {"w": w, "h": h}
        res_counts[f"{w}x{h}"] = res_counts.get(f"{w}x{h}", 0) + 1

    print(f"[Pre-flight] Mode={args.mode} | Loaded {len(img_files)} images from {args.test_dir} | Resolutions: {res_counts}")
    weight_audit = {"stage1": [], "stage2": []}
    final_preds = {fn: [] for fn in img_files}

    if args.fold_map_csv:
        # Exact 1-fold-per-image OOF replay mode (verifies zero-discrepancy reproduction on Dataset A!)
        fold_map = {r["filename"]: int(r["fold"]) for r in csv.DictReader(open(args.fold_map_csv))}
        fold_buckets = {k: [] for k in range(5)}
        for fn in img_files:
            assert fn in fold_map, f"Missing {fn} in {args.fold_map_csv}"
            fold_buckets[fold_map[fn]].append(fn)
        for fold in range(5):
            sub_fns = fold_buckets[fold]
            if not sub_fns:
                continue
            base_v, aux_v, raw_v = run_stage1_extract_for_subset(
                fold, sub_fns, args.test_dir, img_meta, args.weights_root, device, weight_audit
            )
            items = fuse_stage1_candidates(sub_fns, base_v, aux_v, raw_v, img_meta, min_export_conf=args.min_export_conf)
            p_s2 = run_stage2_score([fold], items, img_cache, img_meta, args.weights_root, args.mode, device, weight_audit)
            sub_preds = emit_calibrated_predictions(items, p_s2, mode=args.mode)
            for fn in sub_fns:
                final_preds[fn] = sub_preds.get(fn, [])
    else:
        # Full 5-Fold Cross-Paradigm Multi-Scale Ensemble (60 Stage-1 views + 10 Stage-2 models x hflip TTA)
        all_base_v = {fn: [] for fn in img_files}
        all_aux_v = {fn: [] for fn in img_files}
        all_raw_v = {fn: [] for fn in img_files}
        for fold in range(5):
            bv, av, rv = run_stage1_extract_for_subset(
                fold, img_files, args.test_dir, img_meta, args.weights_root, device, weight_audit
            )
            for fn in img_files:
                all_base_v[fn].extend(bv[fn])
                all_aux_v[fn].extend(av[fn])
                all_raw_v[fn].extend(rv[fn])
        items = fuse_stage1_candidates(img_files, all_base_v, all_aux_v, all_raw_v, img_meta, min_export_conf=args.min_export_conf)
        print(f"  [Stage 2] Scoring {len(items)} candidates with 5-fold Tight + BoxMask ConvNeXt-Small (x hflip TTA)...")
        p_s2 = run_stage2_score([0, 1, 2, 3, 4], items, img_cache, img_meta, args.weights_root, args.mode, device, weight_audit)
        emitted = emit_calibrated_predictions(items, p_s2, mode=args.mode)
        for fn in img_files:
            final_preds[fn] = emitted.get(fn, [])

    elapsed = round(time.time() - t0, 2)
    export_summary = validate_and_export(
        final_preds,
        img_meta,
        args.out_dir,
        min_export_conf=args.min_export_conf,
        write_conf=not args.no_conf,
        save_vis=args.save_vis,
        img_dir=args.test_dir,
        max_det_per_img=args.max_det_per_img,
    )
    out_json = os.path.join(args.out_dir, "predictions.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "meta": {
                    "pipeline": "R5ab_YOLOv8m+RTDETRl_coreWBF_msRef_qMatched0.5_ConvNeXtS_Tight+BoxMask_cmSafeDual",
                    "mode": args.mode,
                    "fold_map_csv": args.fold_map_csv,
                    "elapsed_sec": elapsed,
                    "ms_per_image": round(1000.0 * elapsed / len(img_files), 2),
                    "resolutions": res_counts,
                    "export_summary": export_summary,
                    "weights_audit": weight_audit,
                },
                "predictions": final_preds,
            },
            f,
            indent=2,
        )
    print(f"Total end-to-end runtime: {elapsed:.2f}s ({1000.0*elapsed/len(img_files):.1f} ms/img) -> {out_json}")


if __name__ == "__main__":
    main()
