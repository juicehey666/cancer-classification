#!/usr/bin/env python3
"""
Competition-day end-to-end inference, sanity-check, and submission export pipeline
for ISICDM 2026 Challenge 2 (Dataset B, released Nov 30).

Strictly adheres to competition rules:
  - Uses ONLY weights trained exclusively on official Dataset A (non-medical pretrained init).
  - Performs ONLY read/coordinate/export integrity checks on Dataset B (no test-set tuning).
  - Preserves multi-candidate detection capability; strict 1-class-per-box in primary mode.

Primary mode (`--mode primary`):
  - Stage 1: 5-Fold YOLO11m-640 (last.pt) x 2 views (orig + fliplr) -> 10-view WBF + Cluster-Max Pre-NMS 2-class scores
  - Stage 2: 5-Fold ConvNeXt-Small Tight (pw=1.0, EMA, hflip TTA) [+ optional 5-Fold DINOv2 Tight if enabled]
  - Fusion: Zero-parameter equal-weight global+local probability average (0.5*P_cls + 0.5*P_det), tau=0.50, strict 1-class/box

Backup mode (`--mode backup_r0`):
  - 5-Fold YOLO11m-640 (last.pt) class-aware NMS predictions (averaged/WBF per class)
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, "/home/stu1/research/isicdm/src")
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

S1_WEIGHTS_DIR = "/home/stu1/research/isicdm/outputs/yolo11m_640_v1/weights"
S2_CONVNEXT_DIR = "/home/stu1/research/isicdm/outputs/s2_convnexts_tight/weights"
S2_DINOV2_DIR = "/home/stu1/research/isicdm/outputs/s2_dinov2b_tight/weights"

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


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
        # Per-view max s_loc, averaged across all N views (discounts single-view spurious FPs)
        per_view_max = {}
        for score, v_idx, _ in cl["items"]:
            per_view_max[v_idx] = max(per_view_max.get(v_idx, 0.0), score)
        s_loc = sum(per_view_max.values()) / float(n_views)
        # Clamp normalized coords cleanly into valid [0, 1] bounds
        xc, yc, bw, bh = cl["bbox"]
        x1 = float(np.clip(xc - bw / 2.0, 0.0, 1.0))
        y1 = float(np.clip(yc - bh / 2.0, 0.0, 1.0))
        x2 = float(np.clip(xc + bw / 2.0, 0.0, 1.0))
        y2 = float(np.clip(yc + bh / 2.0, 0.0, 1.0))
        bw_c = max(1e-5, x2 - x1)
        bh_c = max(1e-5, y2 - y1)
        xc_c = x1 + bw_c / 2.0
        yc_c = y1 + bh_c / 2.0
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


def validate_and_export(predictions, img_meta, out_dir, min_export_conf=0.001, write_conf=True, save_vis=False, img_dir=None):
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

    # 2. Filter, sort, and write per-image TXT files
    n_imgs = len(img_meta)
    total_boxes_all = 0
    boxes_at_25 = 0
    ben_25, mal_25, empty_25 = 0, 0, 0
    expected_line_counts = {}

    for fn in sorted(img_meta.keys()):
        stem = os.path.splitext(fn)[0]
        ps = sorted([p for p in predictions[fn] if float(p["conf"]) >= min_export_conf], key=lambda x: -float(x["conf"]))
        lines = []
        n25 = 0
        for p in ps:
            cls = int(p["cls"])
            xc, yc, bw, bh = map(float, p["bbox"])
            conf = float(p["conf"])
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
            cv2.imwrite(os.path.join(vis_dir, fn), bgr)

    # 3. Read-back verification from actual written TXT files on disk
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
    print("\n================ SUBMISSION INTEGRITY CHECK PASSED (PRE-FILTER + DISK READ-BACK) ================")
    print(f"Images exported:       {n_imgs} -> {txt_dir} (read-back verified: {len(expected_line_counts)}/{n_imgs} files)")
    print(f"Total boxes exported:  {total_boxes_all} (min_conf={min_export_conf}, write_conf={write_conf})")
    print(f"Boxes @conf>=0.25:     {boxes_at_25} (avg {boxes_at_25/max(n_imgs,1):.2f}/img) | Benign={ben_25}, Malignant={mal_25} ({100*mal_25/max(boxes_at_25,1):.1f}%) | Empty imgs@0.25={empty_25}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", required=True, help="Directory of test ultrasound images")
    parser.add_argument("--out-dir", required=True, help="Output directory for JSON, txt labels, and previews")
    parser.add_argument("--mode", choices=["primary", "backup_r0"], default="primary")
    parser.add_argument("--use-dinov2", action="store_true", help="Include 5-fold DINOv2 Tight equal-weight with ConvNeXt-S Tight")
    parser.add_argument("--weight-name", default="last.pt", choices=["last.pt", "best.pt"])
    parser.add_argument("--min-export-conf", type=float, default=0.001)
    parser.add_argument("--no-conf", action="store_true", help="Export 5-column YOLO txt (omit confidence column)")
    parser.add_argument("--save-vis", action="store_true", help="Save bbox visualization overlays for visual sanity check")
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

    for fold in range(5):
        wp = os.path.join(S1_WEIGHTS_DIR, f"fold_{fold}", "weights", args.weight_name)
        assert os.path.isfile(wp), f"Missing Stage 1 weight: {wp}"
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
        # Backup R0: class-wise 10-view WBF retaining standard class-specific NMS behavior
        # For simplicity, use Fold 0..4 orig predictions fused class-wise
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
        # Primary mode: 10-view WBF boxes + 10-view Cluster-Max Pre-NMS p_det + 5-fold Stage 2 Tight ensemble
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

        # Stage 2 ensemble: 5-fold ConvNeXt-Small Tight (+ optional 5-fold DINOv2 Tight)
        backbone_specs = [("convnext_small.fb_in22k_ft_in1k_384", S2_CONVNEXT_DIR, 384)]
        if args.use_dinov2:
            backbone_specs.append(("vit_base_patch14_reg4_dinov2.lvd142m", S2_DINOV2_DIR, 392))

        all_model_probs = []
        for bname, wdir, isize in backbone_specs:
            for fold in range(5):
                cp = os.path.join(wdir, f"fold_{fold}_ema.pt")
                assert os.path.isfile(cp), f"Missing Stage 2 weight: {cp}"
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

    out_json = os.path.join(args.out_dir, "predictions.json")
    with open(out_json, "w") as f:
        json.dump(
            {"meta": {"mode": args.mode, "use_dinov2": args.use_dinov2, "weight_name": args.weight_name, "elapsed_sec": round(time.time() - t0, 2)}, "predictions": final_preds},
            f,
            indent=2,
        )
    validate_and_export(
        final_preds,
        img_meta,
        args.out_dir,
        min_export_conf=args.min_export_conf,
        write_conf=not args.no_conf,
        save_vis=args.save_vis,
        img_dir=args.test_dir,
    )
    print(f"Total end-to-end runtime: {time.time()-t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
