#!/usr/bin/env python3
"""
Round 3 Step 2: Zero-retraining Horizontal-Flip (fliplr) TTA controlled test
on strictly leak-free 640 last.pt + Cluster-Max Pre-NMS + Stage 2 Tight (pw=1.0).

Physically valid for breast ultrasound (preserves aspect ratio, skin layer, and
posterior acoustic shadowing direction).

Tests:
  - Confidence-weighted box coordinate averaging (WBF) of orig & unflipped Stage 1 boxes
  - Averaged Cluster-Max Pre-NMS 2-class detector scores across orig & fliplr views
  - Re-scoring fused boxes with Stage 2 Tight (pw=1.0, fixed 25ep EMA, hflip TTA)
  - Full paired comparison vs no-TTA `640 last.pt + E_cl_prenms`:
      mAP@50, mAP@50:95, mAP@75, mAP@90, MalAP@50/75/90, FP@120, per-fold deltas,
      and paired IoU change across all 637 nodules!
"""

import csv
import json
import os
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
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

SPLITS_CSV = os.path.join(_ROOT, "splits", "splits_5fold.csv")
IMG_DIR = os.path.join(_ROOT, "datasetA_train", "images")
LBL_DIR = os.path.join(_ROOT, "datasetA_train", "labels")
S1_640_LAST = os.path.join(_ROOT, "outputs", "yolo11m_640_last80")
S1_640_WEIGHTS = os.path.join(_ROOT, "outputs", "yolo11m_640_v1", "weights")
S2_TIGHT_WEIGHTS = os.path.join(_ROOT, "outputs", "s2_convnexts_tight", "weights")
BASE_FUSED = os.path.join(_ROOT, "outputs", "r2_640_vs_1024", "oof_preds_640_last80_e_cl_prenms.json")
OUT_DIR = os.path.join(_ROOT, "outputs", "r3_fliplr_tta")


def run_yolo_predict_flipped(weight_p, img_paths, imgsz=640, device=0):
    """Run standard Ultralytics predict on horizontally flipped images and unflip xywhn coords."""
    yolo = YOLO(weight_p)
    preds_unflipped = {}
    for start in range(0, len(img_paths), 16):
        chunk_paths = img_paths[start : start + 16]
        flipped_bgrs = [cv2.flip(cv2.imread(p, cv2.IMREAD_COLOR), 1) for p in chunk_paths]
        results = yolo.predict(
            source=flipped_bgrs,
            imgsz=imgsz,
            conf=0.001,
            iou=0.60,
            max_det=100,
            device=device,
            verbose=False,
            augment=False,
        )
        for p_path, res in zip(chunk_paths, results):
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
                        "bbox": [float(1.0 - b[0]), float(b[1]), float(b[2]), float(b[3])],
                        "conf": float(c),
                    })
            preds_unflipped[fn] = items
    del yolo
    torch.cuda.empty_cache()
    return preds_unflipped


def extract_raw_prenms_anchors_flipped_batch(yolo_model, img_paths, imgsz=640, device="cuda"):
    """Extract raw pre-NMS anchors on horizontally flipped images and unflip xyxy coords back to original."""
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ops

    stride = int(max(yolo_model.model.stride))
    bgrs = [cv2.flip(cv2.imread(p, cv2.IMREAD_COLOR), 1) for p in img_paths]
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
        xyxy = ops.xywh2xyxy(p[:, :4])
        xyxy_flip = ops.scale_boxes(tensor.shape[2:], xyxy.clone(), (orig_h, orig_w)).numpy()
        # Unflip x coordinates: x1_orig = orig_w - x2_flip, x2_orig = orig_w - x1_flip
        xyxy_orig = xyxy_flip.copy()
        xyxy_orig[:, 0] = orig_w - xyxy_flip[:, 2]
        xyxy_orig[:, 2] = orig_w - xyxy_flip[:, 0]
        out.append((xyxy_orig, p[:, 4:6].numpy()))
    return out


def wbf_two_views(dedup_orig, dedup_flip, w, h, iou_thr=0.55):
    """
    Confidence-weighted box fusion (2 views: orig + fliplr).
    Matches clusters across the two views at IoU >= iou_thr:
      - Matched pair: weighted-average bbox coords by s_loc; average s_loc = 0.5*(s1+s2)
      - Unmatched single-view box: keep with discounted s_loc = 0.5*s (standard 2-view WBF)
    """
    used_flip = set()
    fused = []
    flip_xyxys = [xywh_norm_to_xyxy_px(b["bbox"], w, h) for b in dedup_flip]

    for bo in dedup_orig:
        bo_xyxy = xywh_norm_to_xyxy_px(bo["bbox"], w, h)
        best_j, best_iou = -1, 0.0
        for j, bf_xyxy in enumerate(flip_xyxys):
            if j in used_flip:
                continue
            iou = float(compute_iou_matrix(bo_xyxy[None, :], bf_xyxy[None, :])[0, 0])
            if iou >= iou_thr and iou > best_iou:
                best_iou, best_j = iou, j

        if best_j >= 0:
            used_flip.add(best_j)
            bf = dedup_flip[best_j]
            w1, w2 = max(bo["s_loc"], 1e-4), max(bf["s_loc"], 1e-4)
            bbox_avg = [(w1 * bo["bbox"][k] + w2 * bf["bbox"][k]) / (w1 + w2) for k in range(4)]
            fused.append({"bbox": bbox_avg, "s_loc": 0.5 * (bo["s_loc"] + bf["s_loc"]), "matched_views": 2})
        else:
            fused.append({"bbox": bo["bbox"], "s_loc": 0.5 * bo["s_loc"], "matched_views": 1})

    for j, bf in enumerate(dedup_flip):
        if j not in used_flip:
            fused.append({"bbox": bf["bbox"], "s_loc": 0.5 * bf["s_loc"], "matched_views": 1})

    fused.sort(key=lambda x: -x["s_loc"])
    return fused


def cluster_max_2cls(box_xyxy, raw_xyxy, raw_scores, iou_thr=0.55):
    ious = compute_iou_matrix(box_xyxy[None, :], raw_xyxy)[0]
    mask = ious >= iou_thr
    if mask.any():
        p0 = float(raw_scores[mask, 0].max())
        p1 = float(raw_scores[mask, 1].max())
    else:
        bi = int(np.argmax(ious))
        p0, p1 = float(raw_scores[bi, 0]), float(raw_scores[bi, 1])
    return p0, p1


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)
    with open(os.path.join(S1_640_LAST, "oof_preds.json")) as f:
        s1_orig_preds = json.load(f)["predictions"]
    with open(BASE_FUSED) as f:
        base_fused_preds = json.load(f)["predictions"]

    img_cache = {}
    fold_imgs = {k: [] for k in range(5)}
    with open(SPLITS_CSV, "r") as f:
        for row in csv.DictReader(f):
            fn = row["filename"]
            fold_imgs[int(row["fold"])].append(fn)
            bgr = cv2.imread(os.path.join(IMG_DIR, fn), cv2.IMREAD_COLOR)
            img_cache[fn] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    tta_fused_preds = {}
    tta_box_scores = {}

    for fold in range(5):
        f_list = fold_imgs[fold]
        weight_p = os.path.join(S1_640_WEIGHTS, f"fold_{fold}", "weights", "last.pt")
        f_paths = [os.path.join(IMG_DIR, fn) for fn in f_list]
        print(f"Running fliplr TTA for Fold {fold} ({len(f_list)} imgs)...")

        s1_flip_preds = run_yolo_predict_flipped(weight_p, f_paths, imgsz=640, device=0)

        yolo = YOLO(weight_p)
        yolo.model.to(device).eval()

        fold_box_items = []
        for start in range(0, len(f_list), 16):
            chunk_fns = f_list[start : start + 16]
            chunk_paths = [os.path.join(IMG_DIR, fn) for fn in chunk_fns]
            raw_orig_batch = extract_raw_prenms_anchors_batch(yolo, chunk_paths, imgsz=640, device=device)
            raw_flip_batch = extract_raw_prenms_anchors_flipped_batch(yolo, chunk_paths, imgsz=640, device=device)

            for fn, (rxy_o, rsc_o), (rxy_f, rsc_f) in zip(chunk_fns, raw_orig_batch, raw_flip_batch):
                rec = gt_records[fn]
                w, h = rec["w"], rec["h"]
                dedup_o = deduplicate_stage1_boxes(s1_orig_preds.get(fn, []), w, h, iou_thr=0.55)
                dedup_f = deduplicate_stage1_boxes(s1_flip_preds.get(fn, []), w, h, iou_thr=0.55)
                fused_boxes = wbf_two_views(dedup_o, dedup_f, w, h, iou_thr=0.55)

                for b in fused_boxes:
                    c_xyxy = xywh_norm_to_xyxy_px(b["bbox"], w, h)
                    p0_o, p1_o = cluster_max_2cls(c_xyxy, rxy_o, rsc_o, iou_thr=0.55)
                    p0_f, p1_f = cluster_max_2cls(c_xyxy, rxy_f, rsc_f, iou_thr=0.55)
                    p_det_o = p1_o / (p0_o + p1_o + 1e-8)
                    p_det_f = p1_f / (p0_f + p1_f + 1e-8)
                    p_det_tta = 0.5 * (p_det_o + p_det_f)
                    fold_box_items.append({
                        "filename": fn,
                        **b,
                        "p_det_cl_tta": float(p_det_tta),
                        "p_det_o": float(p_det_o),
                        "p_det_f": float(p_det_f),
                    })

        del yolo
        torch.cuda.empty_cache()

        # Score WBF-refined boxes with Fold k Stage 2 Tight EMA checkpoint
        ckpt = torch.load(os.path.join(S2_TIGHT_WEIGHTS, f"fold_{fold}_ema.pt"), map_location="cpu", weights_only=False)
        model = SpecialistClassifier("convnext_small.fb_in22k_ft_in1k_384", use_pixel_ar=False).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        probs = predict_probs(
            model, fold_box_items, img_cache, "tight", 384, ckpt["ar_mean"], ckpt["ar_std"], device, hflip_tta=True
        )
        del model
        torch.cuda.empty_cache()

        for fn in f_list:
            tta_fused_preds[fn] = []
            tta_box_scores[fn] = []
        for b, p_cls in zip(fold_box_items, probs):
            fn = b["filename"]
            p_cls_f = float(p_cls)
            p_fuse = 0.5 * p_cls_f + 0.5 * b["p_det_cl_tta"]
            cls_pred = 1 if p_fuse >= 0.50 else 0
            conf_final = float(b["s_loc"] * (p_fuse if cls_pred == 1 else (1.0 - p_fuse)))
            tta_fused_preds[fn].append({"cls": cls_pred, "bbox": b["bbox"], "conf": conf_final})
            tta_box_scores[fn].append({**b, "p_mal_cls": p_cls_f, "p_fuse": float(p_fuse)})

    ev_base = evaluate_predictions(gt_records, base_fused_preds, op_confs=(0.25, 0.50))
    ev_tta = evaluate_predictions(gt_records, tta_fused_preds, op_confs=(0.25, 0.50))

    print("\n================ ZERO-RETRAIN FLIPLR TTA vs NO-TTA (640 last.pt + E_cl_prenms) ================")
    for name, ev, pr in [("No-TTA (640 last.pt + E_cl_prenms)", ev_base, base_fused_preds), ("Fliplr-TTA (2-view WBF + E_cl_prenms)", ev_tta, tta_fused_preds)]:
        ov = ev["overall"]; m = ov["operating_points"]["0.25"]["malignant"]; cm = ov["operating_points"]["0.25"]["confusion_matrix"]["matrix"]
        d = get_ap_75_90(gt_records, pr)
        fp120, _ = fp_at_target_mal_tp(gt_records, pr, 120)
        print(
            f"  {name:38s} | mAP50={ov['mAP50']:.4f} mAP50:95={ov['mAP50_95']:.4f} mAP75={d['mAP75']:.4f} mAP90={d['mAP90']:.4f} | "
            f"Mal50={ov['malignant_AP50']:.4f} Mal75={d['mal_AP75']:.4f} Mal90={d['mal_AP90']:.4f} | "
            f"Mal P={m['precision']:.4f} R={m['recall']:.4f} ({m['tp']}T/{m['fp']}F/{m['fn']}N) | ClsErr={cm[0][1]+cm[1][0]} | FP@120={fp120}"
        )

    print(compare_reports(ev_base, ev_tta, op_key="0.25"))

    # Paired IoU comparison across all 637 nodules
    def best_ious(pr):
        arr = []
        for fn, rec in sorted(gt_records.items()):
            g_xyxy = xywh_norm_to_xyxy_px(rec["gts"][0]["bbox"], rec["w"], rec["h"])
            ps = [p for p in pr.get(fn, []) if p["conf"] >= 0.25]
            if not ps:
                arr.append(0.0)
            else:
                arr.append(float(compute_iou_matrix(np.array([xywh_norm_to_xyxy_px(p["bbox"], rec["w"], rec["h"]) for p in ps]), g_xyxy[None, :]).max()))
        return np.array(arr)

    i_b, i_t = best_ious(base_fused_preds), best_ious(tta_fused_preds)
    print(
        f"\nPaired IoU (N=637, @0.25): medIoU {np.median(i_b):.4f}->{np.median(i_t):.4f} | "
        f"meanIoU {np.mean(i_b):.4f}->{np.mean(i_t):.4f} | "
        f"R@75 {100*(i_b>=0.75).mean():.1f}%->{100*(i_t>=0.75).mean():.1f}% | "
        f"R@90 {100*(i_b>=0.90).mean():.1f}%->{100*(i_t>=0.90).mean():.1f}% | "
        f"paired(>0.5%): +{int((i_t>i_b+0.005).sum())}/-{int((i_t<i_b-0.005).sum())}"
    )

    st_b = lesion_status_map(gt_records, base_fused_preds, conf_thr=0.25)
    st_t = lesion_status_map(gt_records, tta_fused_preds, conf_thr=0.25)
    fixed = [fn for fn in sorted(gt_records) if st_b[fn][0] != "correct" and st_t[fn][0] == "correct"]
    broken = [fn for fn in sorted(gt_records) if st_b[fn][0] == "correct" and st_t[fn][0] != "correct"]
    print(f"FLIP AUDIT (No-TTA -> Fliplr-TTA): FIXED={len(fixed)} {fixed} | BROKEN={len(broken)} {broken}")

    with open(os.path.join(OUT_DIR, "oof_preds_640_last80_tta_e_cl_prenms.json"), "w") as f:
        json.dump({"meta": {"name": "640_last80_fliplr_tta_E_cl_prenms"}, "predictions": tta_fused_preds}, f, indent=2)
    with open(os.path.join(OUT_DIR, "oof_box_scores_tta.json"), "w") as f:
        json.dump(tta_box_scores, f, indent=2)


if __name__ == "__main__":
    main()
