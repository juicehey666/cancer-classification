#!/usr/bin/env python3
"""
Competition-day end-to-end inference, sanity-check, and official submission export pipeline
for ISICDM 2026 Challenge 2 (Dataset B, 160 images: 001.Jpg ~ 160.Jpg).

Official submission rules strictly enforced:
  - Uses ONLY weights trained exclusively on official Dataset A (non-medical pretrained init).
  - Performs ONLY read/coordinate/export integrity checks on Dataset B (zero test-set tuning
    and zero manual editing of predictions).
  - Exports official `predictions.csv` with exact header:
        image_id,class_id,xc,yc,bw,bh,score
    where image_id is zero-padded stem (e.g. "001"~"160"), class_id in {0, 1},
    0 <= xc, yc <= 1, 0 < bw, bh <= 1, 0 <= score <= 1, no unknown image_ids,
    and zero exact duplicate rows (verified by full disk read-back!).

Primary mode (`--mode primary`):
  - Stage 1: 5-Fold YOLO11m-640 (fixed 80ep last.pt) x 2 views (orig + fliplr)
             -> 10-view WBF + Cluster-Max Pre-NMS 2-class continuous probability
  - Stage 2: 5-Fold ConvNeXt-Small Tight (pw=1.0, fixed 25ep EMA, hflip TTA)
  - Fusion:  Zero-parameter 50/50 equal-weight fusion, tau=0.50, strict 1-class-per-box

Backup mode (`--mode backup_r0`):
  - 5-Fold YOLO11m-640 (fixed 80ep last.pt) class-wise 10-view WBF baseline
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
sys.path.insert(0, SCRIPT_DIR)
from eval_det import compute_iou_matrix, xywh_norm_to_xyxy_px
from eval_fliplr_tta import (
    cluster_max_2cls,
    extract_raw_prenms_anchors_flipped_batch,
    run_yolo_predict_flipped,
)
from eval_prenms_fusion import extract_raw_prenms_anchors_batch
from train_stage2_cls import (
    SpecialistClassifier,
    deduplicate_stage1_boxes,
    predict_probs,
)

DEFAULT_S1_DIR = "/home/stu1/research/isicdm/outputs/yolo11m_640_v1/weights"
DEFAULT_S2_CONVNEXT_DIR = "/home/stu1/research/isicdm/outputs/s2_convnexts_tight/weights"
DEFAULT_S2_DINOV2_DIR = "/home/stu1/research/isicdm/outputs/s2_dinov2b_tight/weights"

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
CSV_HEADER = ["image_id", "class_id", "xc", "yc", "bw", "bh", "score"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wbf_multi_view(view_box_lists, w, h, iou_thr=0.55):
    """
    Standard N-view confidence-weighted box fusion (class-agnostic spatial clustering).
    view_box_lists: list of lists, each element is [{"bbox": [xc,yc,bw,bh], "s_loc": float}, ...]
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
            ws = np.array([max(it[0], 1e-4) for it in cl["items"]], dtype=np.float64)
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
            continue  # Drop degenerate zero-area border artifacts (<0.1 px)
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


def run_yolo_predict_orig(weight_p, img_paths, imgsz=640, device=0):
    yolo = YOLO(weight_p)
    preds = {}
    for start in range(0, len(img_paths), 16):
        chunk = img_paths[start : start + 16]
        results = yolo.predict(
            source=chunk, imgsz=imgsz, conf=0.001, iou=0.60, max_det=100, device=device, verbose=False, augment=False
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
    torch.cuda.empty_cache()
    return preds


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
        ps = sorted([p for p in predictions[fn] if float(p["conf"]) >= min_export_conf], key=lambda x: -float(x["conf"]))[:max_det_per_img]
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
        with open(txt_path, "w") as f:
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
        with open(txt_path, "r") as f:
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", required=True, help="Directory of test ultrasound images")
    parser.add_argument("--out-dir", required=True, help="Output directory for predictions.csv, JSON, txt, and previews")
    parser.add_argument("--mode", choices=["primary", "backup_r0"], default="primary")
    parser.add_argument("--s1-weights-dir", default=DEFAULT_S1_DIR, help="Stage 1 5-fold weights root directory")
    parser.add_argument("--s2-weights-dir", default=DEFAULT_S2_CONVNEXT_DIR, help="Stage 2 5-fold ConvNeXt EMA weights dir")
    parser.add_argument("--use-dinov2", action="store_true", help="Include 5-fold DINOv2 Tight equal-weight with ConvNeXt-S Tight")
    parser.add_argument("--weight-name", default="last.pt", choices=["last.pt", "best.pt"])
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

    img_paths = [os.path.join(args.test_dir, f) for f in img_files]
    img_cache = {}
    img_meta = {}
    res_counts = {}
    for fn, p in zip(img_files, img_paths):
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        assert bgr is not None, f"Failed to read image: {p}"
        h, w = bgr.shape[:2]
        img_cache[fn] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_meta[fn] = {"w": w, "h": h}
        res_counts[f"{w}x{h}"] = res_counts.get(f"{w}x{h}", 0) + 1

    print(f"[Pre-flight] Loaded {len(img_files)} test images from {args.test_dir} | Resolutions: {res_counts}")

    # Stage 1: collect 5-fold x 2-view (orig + fliplr) detections and raw pre-NMS anchors
    per_img_views = {fn: [] for fn in img_files}
    per_img_raw_views = {fn: [] for fn in img_files}
    weight_audit = {"stage1": [], "stage2": []}

    for fold in range(5):
        wp = os.path.join(args.s1_weights_dir, f"fold_{fold}", "weights", args.weight_name)
        if not os.path.isfile(wp):
            wp = os.path.join(args.s1_weights_dir, f"fold_{fold}_{args.weight_name}")
        assert os.path.isfile(wp), f"Missing Stage 1 weight: {wp}"
        weight_audit["stage1"].append({"fold": fold, "path": wp, "sha256": sha256_file(wp)})
        print(f"Stage 1 Fold {fold} ({args.weight_name}) orig + fliplr inference...")

        preds_o = run_yolo_predict_orig(wp, img_paths, imgsz=640, device=0)
        preds_f = run_yolo_predict_flipped(wp, img_paths, imgsz=640, device=0)

        for fn in img_files:
            w, h = img_meta[fn]["w"], img_meta[fn]["h"]
            per_img_views[fn].append(deduplicate_stage1_boxes(preds_o[fn], w, h, iou_thr=0.55))
            per_img_views[fn].append(deduplicate_stage1_boxes(preds_f[fn], w, h, iou_thr=0.55))

        if args.mode == "primary":
            yolo = YOLO(wp)
            yolo.model.to(device).eval()
            for start in range(0, len(img_files), 16):
                chunk_fns = img_files[start : start + 16]
                chunk_paths = [os.path.join(args.test_dir, fn) for fn in chunk_fns]
                raw_o = extract_raw_prenms_anchors_batch(yolo, chunk_paths, imgsz=640, device=device)
                raw_f = extract_raw_prenms_anchors_flipped_batch(yolo, chunk_paths, imgsz=640, device=device)
                for fn, ro, rf in zip(chunk_fns, raw_o, raw_f):
                    per_img_raw_views[fn].append(ro)
                    per_img_raw_views[fn].append(rf)
            del yolo
            torch.cuda.empty_cache()

    if args.mode == "backup_r0":
        final_preds = {}
        for fn in img_files:
            w, h = img_meta[fn]["w"], img_meta[fn]["h"]
            out = []
            for cls_id in (0, 1):
                cls_views = []
                for v in per_img_views[fn]:
                    cls_views.append([{"bbox": b["bbox"], "s_loc": b["det_c0"] if cls_id == 0 else b["det_c1"]} for b in v if (b["det_c0"] if cls_id == 0 else b["det_c1"]) >= 0.001])
                fused_c = wbf_multi_view(cls_views, w, h, iou_thr=0.55)
                for b in fused_c:
                    out.append({"cls": cls_id, "bbox": b["bbox"], "conf": b["s_loc"]})
            final_preds[fn] = out
    else:
        box_items = []
        for fn in img_files:
            w, h = img_meta[fn]["w"], img_meta[fn]["h"]
            fused_boxes = wbf_multi_view(per_img_views[fn], w, h, iou_thr=0.55)
            for b in fused_boxes:
                c_xyxy = xywh_norm_to_xyxy_px(b["bbox"], w, h)
                p_dets = []
                for rxy, rsc in per_img_raw_views[fn]:
                    p0, p1 = cluster_max_2cls(c_xyxy, rxy, rsc, iou_thr=0.55)
                    p_dets.append(p1 / (p0 + p1 + 1e-8))
                box_items.append({"filename": fn, **b, "p_det_10view": float(np.mean(p_dets))})

        backbone_specs = [("convnext_small.fb_in22k_ft_in1k_384", args.s2_weights_dir, 384)]
        if args.use_dinov2:
            backbone_specs.append(("vit_base_patch14_reg4_dinov2.lvd142m", DEFAULT_S2_DINOV2_DIR, 392))

        all_model_probs = []
        for bname, wdir, isize in backbone_specs:
            for fold in range(5):
                cp = os.path.join(wdir, f"fold_{fold}_ema.pt")
                assert os.path.isfile(cp), f"Missing Stage 2 weight: {cp}"
                weight_audit["stage2"].append({"backbone": bname, "fold": fold, "path": cp, "sha256": sha256_file(cp)})
                ckpt = torch.load(cp, map_location="cpu", weights_only=False)
                m = SpecialistClassifier(bname, use_pixel_ar=False).to(device)
                m.load_state_dict(ckpt["state_dict"])
                m.eval()
                pr = predict_probs(m, box_items, img_cache, "tight", isize, ckpt["ar_mean"], ckpt["ar_std"], device, hflip_tta=True)
                all_model_probs.append(pr)
                del m
                torch.cuda.empty_cache()
            print(f"Stage 2 {bname} (5-fold EMA x hflip TTA) scored {len(box_items)} candidate boxes.")

        mean_p_cls = np.mean(np.stack(all_model_probs, axis=0), axis=0)
        final_preds = {fn: [] for fn in img_files}
        for b, p_cls in zip(box_items, mean_p_cls):
            fn = b["filename"]
            p_fuse = 0.5 * float(p_cls) + 0.5 * b["p_det_10view"]
            cls_pred = 1 if p_fuse >= 0.50 else 0
            conf_final = float(b["s_loc"] * (p_fuse if cls_pred == 1 else (1.0 - p_fuse)))
            final_preds[fn].append({"cls": cls_pred, "bbox": b["bbox"], "conf": conf_final})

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
    with open(out_json, "w") as f:
        json.dump(
            {
                "meta": {
                    "mode": args.mode,
                    "use_dinov2": args.use_dinov2,
                    "weight_name": args.weight_name,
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
