#!/usr/bin/env python3
"""
Sprint B — Cross-Architecture Non-Medical Stage-1 Detector WBF Ensemble Evaluator
on Dataset A 5-Fold OOF (strictly fixed 80-epoch `last.pt` + fixed 25-epoch Stage 2 EMA).

Evaluates:
  - Individual Stage-1 detectors with fliplr 2-View WBF + Cluster-Max Pre-NMS + ConvNeXt-S Tight:
      * YOLO11m-640 (R3 Primary baseline)
      * YOLO11l-640
      * YOLOv8m-640
      * RT-DETR-l-640 (if trained)
  - Equal-weight Cross-Architecture WBF Ensembles (2-model, 3-model, 4-model)
    with both Standard WBF and Core-Refined WBF (cluster at IoU=0.55 to avoid split-box FPs,
    compute coordinates from tight core members IoU>=0.65 weighted by s_loc^2).
  - Computes Official Ultralytics 100-pt Score, COCO 101-pt Score, AP@75/85/90,
    per-fold consistency (/5), and 625-Group Paired Bootstrap 95% CIs.
"""

import argparse
import csv
import json
import os
import pickle
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

ROOT = "/home/stu1/research/isicdm"
sys.path.insert(0, os.path.join(ROOT, "src"))
from eval_det import (
    compute_iou_matrix,
    evaluate_predictions,
    load_gt_from_splits,
    xywh_norm_to_xyxy_px,
)
from eval_fliplr_tta import (
    cluster_max_2cls,
    extract_raw_prenms_anchors_flipped_batch,
    run_yolo_predict_flipped,
)
from eval_official import eval_ultralytics_native
from eval_prenms_fusion import extract_raw_prenms_anchors_batch
from infer_testB import run_yolo_predict_orig
from sprint_a_decoupled_box_refine import refine_box_coords
from sprint_a_multiscale_tta import get_high_ious
from stat_inference import fast_weighted_ap, precompute_class_detections
from train_stage2_cls import (
    SpecialistClassifier,
    deduplicate_stage1_boxes,
    predict_probs,
)

SPLITS_CSV = os.path.join(ROOT, "splits", "splits_5fold.csv")
IMG_DIR = os.path.join(ROOT, "datasetA_train", "images")
LBL_DIR = os.path.join(ROOT, "datasetA_train", "labels")
S2_WEIGHTS = os.path.join(ROOT, "outputs", "s2_convnexts_tight", "weights")
OUT_DIR = os.path.join(ROOT, "outputs", "sprint_b_ensemble")

DETECTOR_REGISTRY = {
    "y11m": ("/home/stu1/research/isicdm/outputs/yolo11m_640_v1/weights", "yolo"),
    "y11l": ("/home/stu1/research/isicdm/outputs/yolo11l_640_last80/weights", "yolo"),
    "yv8m": ("/home/stu1/research/isicdm/outputs/yolov8m_640_last80/weights", "yolo"),
    "rtdetr": ("/home/stu1/research/isicdm/outputs/rtdetr_l_640_last80/weights", "rtdetr"),
}


def extract_rtdetr_raw_queries_batch(rtdetr_model, img_paths, imgsz=640, flipped=False, device="cuda"):
    """Extract all 300 continuous 2-class query boxes & scores from RT-DETR decoder before top-k truncation."""
    bgrs = [cv2.imread(p, cv2.IMREAD_COLOR) for p in img_paths]
    if flipped:
        bgrs = [cv2.flip(im, 1) for im in bgrs]
    # RT-DETR stretches directly to (imgsz, imgsz) without LetterBox padding!
    ims = [cv2.resize(im, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR) for im in bgrs]
    arr = np.stack(ims)[..., ::-1].transpose((0, 3, 1, 2))
    arr = np.ascontiguousarray(arr, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).to(device)

    with torch.no_grad():
        raw_out = rtdetr_model.model(tensor)
    # In Ultralytics RTDETRDecoder eval mode:
    #   raw_out[0] is post-topk (B, 300, 6) [xc, yc, bw, bh, max_conf, cls_idx]
    #   raw_out[1][0][-1] is pre-topk decoder bboxes (B, 300, 4) normalized [xc, yc, bw, bh]
    #   raw_out[1][1][-1] is pre-topk decoder raw logits (B, 300, 2) [logit_ben, logit_mal]
    dec_bboxes = raw_out[1][0][-1].float().cpu().numpy()  # (B, 300, 4)
    dec_probs = torch.sigmoid(raw_out[1][1][-1]).float().cpu().numpy()  # (B, 300, 2)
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
    Two-tier WBF tailored for high-IoU (mAP@50:95):
      1. Cluster across all views at `cluster_iou=0.55` -> guarantees zero duplicate split-box FPs!
      2. Compute `s_loc` as standard WBF average over all `n_views`.
      3. Compute refined box coordinates ONLY from cluster members whose IoU with the highest-score
         lead box in that cluster is >= `core_iou`, weighted by `s_loc ** coord_power`!
         (Prevents sloppy border/shifted detections from dragging sharp boxes off-center.)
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
            clusters.append({
                "lead_xyxy": xyxy,
                "items": [(score, v_idx, bbox, xyxy)],
            })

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["y11m", "y11l", "yv8m", "rtdetr"])
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)
    rows = list(csv.DictReader(open(SPLITS_CSV)))
    img_cache = {}
    fold_imgs = {k: [] for k in range(5)}
    for r in rows:
        fn = r["filename"]
        fold_imgs[int(r["fold"])].append(fn)
        bgr = cv2.imread(os.path.join(IMG_DIR, fn), cv2.IMREAD_COLOR)
        img_cache[fn] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Filter to models that have all 5 folds finished
    active_models = []
    for mkey in args.models:
        wroot, mtype = DETECTOR_REGISTRY[mkey]
        if all(os.path.isfile(os.path.join(wroot, f"fold_{k}", "weights", "last.pt")) for k in range(5)):
            active_models.append((mkey, wroot, mtype))
        else:
            print(f"[Skip] {mkey} does not have all 5 fold last.pt weights yet ({wroot})")
    print(f"Active 5-fold Stage-1 models: {[m[0] for m in active_models]}")

    # Cache per model: dedup_views[mkey][fn] = [dedup_o, dedup_f], raw_views[mkey][fn] = [raw_o, raw_f]
    # Also cache auxiliary multi-scale [576, 704] x (orig, fliplr) boxes for YOLO models to test
    # stacking Cross-Architecture WBF + Decoupled Multi-Scale Coordinate Refinement!
    dedup_views = {mkey: {} for mkey, _, _ in active_models}
    raw_views = {mkey: {} for mkey, _, _ in active_models}
    ms_aux_views = {mkey: {} for mkey, _, _ in active_models}

    for mkey, wroot, mtype in active_models:
        pkl_p = os.path.join(OUT_DIR, f"cache_views_{mkey}.pkl")
        if os.path.isfile(pkl_p):
            print(f"[Cache Hit] Loading cached views for {mkey} from {pkl_p}")
            with open(pkl_p, "rb") as f:
                c_obj = pickle.load(f)
            dedup_views[mkey] = c_obj["dedup"]
            raw_views[mkey] = c_obj["raw"]
            ms_aux_views[mkey] = c_obj["ms_aux"]
            if mtype == "rtdetr":
                # Filter RT-DETR 300-query background floor (det_conf < 0.025 are uniform ~0.008 background queries)
                for fn in dedup_views[mkey]:
                    dedup_views[mkey][fn] = [
                        [b for b in bl if b.get("det_conf", b["s_loc"]) >= 0.025] for bl in dedup_views[mkey][fn]
                    ]
                    ms_aux_views[mkey][fn] = [
                        [b for b in bl if b.get("det_conf", b["s_loc"]) >= 0.025] for bl in ms_aux_views[mkey][fn]
                    ]
            continue

        print(f"\n[Extract] Model {mkey} ({mtype}) 5-fold orig + fliplr + multi-scale 576/704...")
        for fold in range(5):
            f_list = fold_imgs[fold]
            f_paths = [os.path.join(IMG_DIR, fn) for fn in f_list]
            wp = os.path.join(wroot, f"fold_{fold}", "weights", "last.pt")

            po = run_yolo_predict_orig(wp, f_paths, imgsz=640, device=0)
            pf = run_yolo_predict_flipped(wp, f_paths, imgsz=640, device=0)
            for fn in f_list:
                w, h = gt_records[fn]["w"], gt_records[fn]["h"]
                dedup_views[mkey][fn] = [
                    deduplicate_stage1_boxes(po[fn], w, h, iou_thr=0.55),
                    deduplicate_stage1_boxes(pf[fn], w, h, iou_thr=0.55),
                ]
                ms_aux_views[mkey][fn] = []

            for aux_sz in (576, 704):
                po_s = run_yolo_predict_orig(wp, f_paths, imgsz=aux_sz, device=0)
                pf_s = run_yolo_predict_flipped(wp, f_paths, imgsz=aux_sz, device=0)
                for fn in f_list:
                    w, h = gt_records[fn]["w"], gt_records[fn]["h"]
                    ms_aux_views[mkey][fn].append(deduplicate_stage1_boxes(po_s[fn], w, h, iou_thr=0.55))
                    ms_aux_views[mkey][fn].append(deduplicate_stage1_boxes(pf_s[fn], w, h, iou_thr=0.55))

            det = YOLO(wp)
            det.model.to(device).eval()
            for start in range(0, len(f_list), 16):
                cfns = f_list[start : start + 16]
                cpaths = [os.path.join(IMG_DIR, fn) for fn in cfns]
                if mtype == "yolo":
                    ro_b = extract_raw_prenms_anchors_batch(det, cpaths, imgsz=640, device=device)
                    rf_b = extract_raw_prenms_anchors_flipped_batch(det, cpaths, imgsz=640, device=device)
                else:
                    ro_b = extract_rtdetr_raw_queries_batch(det, cpaths, imgsz=640, flipped=False, device=device)
                    rf_b = extract_rtdetr_raw_queries_batch(det, cpaths, imgsz=640, flipped=True, device=device)
                for fn, ro, rf in zip(cfns, ro_b, rf_b):
                    raw_views[mkey][fn] = [ro, rf]
            del det
            torch.cuda.empty_cache()

        with open(pkl_p, "wb") as f:
            pickle.dump(
                {"dedup": dedup_views[mkey], "raw": raw_views[mkey], "ms_aux": ms_aux_views[mkey]},
                f,
            )
        print(f"[Saved Cache] {pkl_p}")

    # Load Stage 2 ConvNeXt-Small Tight 5-fold EMA models
    s2_models = []
    for fold in range(5):
        ckpt = torch.load(os.path.join(S2_WEIGHTS, f"fold_{fold}_ema.pt"), map_location="cpu", weights_only=False)
        m = SpecialistClassifier("convnext_small.fb_in22k_ft_in1k_384", use_pixel_ar=False).to(device)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        s2_models.append((m, ckpt["ar_mean"], ckpt["ar_std"]))

    # Build candidate combinations: (name, prop_models, box_models, core_iou, c_pow, use_ms_refine, s2_weight, dual_cls)
    mkeys = [m[0] for m in active_models]
    combos = []
    for mk in mkeys:
        combos.append((f"Single_{mk}_std", [mk], [mk], 0.0, 1.0, False, 0.5, False))
        combos.append((f"Single_{mk}_msRefine", [mk], [mk], 0.0, 1.0, True, 0.5, False))
        combos.append((f"Single_{mk}_msRef_dualCls", [mk], [mk], 0.0, 1.0, True, 0.5, True))
    if "rtdetr" in mkeys:
        combos.append(("Stage1Only_rtdetr_std", ["rtdetr"], ["rtdetr"], 0.0, 1.0, False, 0.0, False))
        combos.append(("Stage1Only_rtdetr_msRef_dualCls", ["rtdetr"], ["rtdetr"], 0.0, 1.0, True, 0.0, True))
    from itertools import combinations
    for r in range(2, len(mkeys) + 1):
        for sub in combinations(mkeys, r):
            tag = "+".join(sub)
            combos.append((f"Ens_{tag}_stdWBF", list(sub), list(sub), 0.0, 1.0, False, 0.5, False))
            combos.append((f"Ens_{tag}_stdWBF_msRef", list(sub), list(sub), 0.0, 1.0, True, 0.5, False))
            combos.append((f"Ens_{tag}_coreWBF_msRef", list(sub), list(sub), 0.68, 2.0, True, 0.5, False))
            combos.append((f"Ens_{tag}_stdWBF_msRef_dualCls", list(sub), list(sub), 0.0, 1.0, True, 0.5, True))
            combos.append((f"Ens_{tag}_coreWBF_msRef_dualCls", list(sub), list(sub), 0.68, 2.0, True, 0.5, True))
    if len(mkeys) >= 2 and "y11m" in mkeys:
        combos.append(("DecBox_y11m_by_ALL_msRef", ["y11m"], list(mkeys), 0.0, 1.0, True, 0.5, False))
    if "y11m" in mkeys and "yv8m" in mkeys and "rtdetr" in mkeys:
        sharp3 = ["y11m", "yv8m", "rtdetr"]
        combos.append(("Stage1Only_y11m+yv8m+rtdetr_msRef", sharp3, sharp3, 0.0, 1.0, True, 0.0, False))
        combos.append(("Stage1Only_y11m+yv8m+rtdetr_msRef_dualCls", sharp3, sharp3, 0.0, 1.0, True, 0.0, True))
        combos.append(("DecBox_y11m_by_y11m+yv8m+rtdetr_msRef", ["y11m"], sharp3, 0.0, 1.0, True, 0.5, False))
        combos.append(("DecBox_rtdetr_by_y11m+yv8m+rtdetr_msRef", ["rtdetr"], sharp3, 0.0, 1.0, True, 0.5, False))
        combos.append(("DecBox_rtdetr_by_y11m+yv8m+rtdetr_msRef_dualCls", ["rtdetr"], sharp3, 0.0, 1.0, True, 0.5, True))
        combos.append(("DecBox_y11m+rtdetr_by_y11m+yv8m+rtdetr_msRef", ["y11m", "rtdetr"], sharp3, 0.0, 1.0, True, 0.5, False))
        combos.append(("DecBox_y11m+rtdetr_by_y11m+yv8m+rtdetr_msRef_dualCls", ["y11m", "rtdetr"], sharp3, 0.0, 1.0, True, 0.5, True))
        combos.append(("DecBox_y11m+rtdetr_by_ALL_msRef", ["y11m", "rtdetr"], list(mkeys), 0.0, 1.0, True, 0.5, False))
        combos.append(("DecBox_y11m+rtdetr_by_ALL_msRef_dualCls", ["y11m", "rtdetr"], list(mkeys), 0.0, 1.0, True, 0.5, True))
    if len(mkeys) >= 3 and "y11m" in mkeys and "yv8m" in mkeys:
        combos.append(("DecBox_y11m+yv8m_by_ALL_msRef", ["y11m", "yv8m"], list(mkeys), 0.0, 1.0, True, 0.5, False))

    # Prepare 625-group bootstrap structures
    unique_groups = sorted(set(r["group_id"] for r in rows))
    g2i = {g: i for i, g in enumerate(unique_groups)}
    gidx_by_fn = {r["filename"]: g2i[r["group_id"]] for r in rows}
    from collections import defaultdict
    strata = defaultdict(list)
    seen = set()
    for r in rows:
        gid = r["group_id"]
        if gid not in seen:
            seen.add(gid)
            strata[(int(r["fold"]), int(r["cls"]))].append(g2i[gid])
    strata_arrays = [np.array(v, dtype=np.int32) for _, v in sorted(strata.items())]

    summary = {}
    base_ev = None
    base_boot_100 = None
    B = 3000
    rng_weights = []
    rng = np.random.default_rng(2026)
    for _ in range(B):
        gw = np.zeros(len(unique_groups), dtype=np.float64)
        for sa in strata_arrays:
            picks = rng.choice(sa, size=len(sa), replace=True)
            np.add.at(gw, picks, 1.0)
        rng_weights.append(gw)

    s2_cache = {}
    print("\n================ SPRINT B 5-FOLD OOF SCOREBOARD ================")
    for cname, sub_models, box_models, core_iou, c_pow, use_ms_ref, s2_w, dual_cls in combos:
        pred_map = {}
        ckey = (tuple(sub_models), float(core_iou), float(c_pow))
        if ckey not in s2_cache:
            cached_folds = {}
            for fold in range(5):
                f_list = fold_imgs[fold]
                fold_items = []
                for fn in f_list:
                    w, h = gt_records[fn]["w"], gt_records[fn]["h"]
                    v_lists, r_lists = [], []
                    for mk in sub_models:
                        v_lists.extend(dedup_views[mk][fn])
                        r_lists.extend(raw_views[mk][fn])
                    fused = wbf_core_refined(v_lists, w, h, cluster_iou=0.55, core_iou=core_iou, coord_power=c_pow)
                    for b in fused:
                        c_xyxy = xywh_norm_to_xyxy_px(b["bbox"], w, h)
                        p_dets = []
                        for rxy, rsc in r_lists:
                            p0, p1 = cluster_max_2cls(c_xyxy, rxy, rsc, iou_thr=0.55)
                            p_dets.append(p1 / (p0 + p1 + 1e-8))
                        fold_items.append({"filename": fn, **b, "p_det": float(np.mean(p_dets))})
                m, ar_m, ar_s = s2_models[fold]
                probs = predict_probs(m, fold_items, img_cache, "tight", 384, ar_m, ar_s, device, hflip_tta=True)
                cached_folds[fold] = (fold_items, probs)
            s2_cache[ckey] = cached_folds

        for fold in range(5):
            f_list = fold_imgs[fold]
            fold_items, probs = s2_cache[ckey][fold]
            for fn in f_list:
                pred_map[fn] = []
            for b, p_cls in zip(fold_items, probs):
                pf = s2_w * float(p_cls) + (1.0 - s2_w) * b["p_det"]
                final_bbox = b["bbox"]
                if use_ms_ref:
                    fn = b["filename"]
                    w, h = gt_records[fn]["w"], gt_records[fn]["h"]
                    aux_lists = []
                    for mk in box_models:
                        if mk not in sub_models:
                            aux_lists.extend(dedup_views[mk][fn])
                        if mk in ms_aux_views:
                            aux_lists.extend(ms_aux_views[mk][fn])
                    if aux_lists:
                        final_bbox = refine_box_coords(
                            b, aux_lists, w, h, match_iou=0.65, power=2.0, base_mult=float(2 * len(sub_models))
                        )
                if dual_cls:
                    c0 = float(b["s_loc"] * (1.0 - pf))
                    c1 = float(b["s_loc"] * pf)
                    if c0 >= 0.001:
                        pred_map[b["filename"]].append({"cls": 0, "bbox": final_bbox, "conf": c0})
                    if c1 >= 0.001:
                        pred_map[b["filename"]].append({"cls": 1, "bbox": final_bbox, "conf": c1})
                else:
                    cid = 1 if pf >= 0.50 else 0
                    conf = float(b["s_loc"] * (pf if cid == 1 else (1.0 - pf)))
                    pred_map[b["filename"]].append({"cls": cid, "bbox": final_bbox, "conf": conf})

        ev = evaluate_predictions(gt_records, pred_map, op_confs=(0.25,))
        ov = ev["overall"]
        s_coco = 75.0 * ov["mAP50_95"] + 15.0 * ov["mAP50"] + 10.0 * ov["malignant_AP50"]
        ult = eval_ultralytics_native(gt_records, pred_map, min_conf=0.001, max_det=100)
        ap75, ap85, ap90 = get_high_ious(gt_records, pred_map)

        # Compute 3000-resample 625-group bootstrap for COCO 100-pt score
        pc0 = precompute_class_detections(gt_records, pred_map, gidx_by_fn, 0)
        pc1 = precompute_class_detections(gt_records, pred_map, gidx_by_fn, 1)
        boot_100 = np.zeros(B)
        for bi, gw in enumerate(rng_weights):
            b50, b5095 = fast_weighted_ap(*pc0, gw)
            m50, m5095 = fast_weighted_ap(*pc1, gw)
            boot_100[bi] = 75.0 * (0.5 * (b5095 + m5095)) + 15.0 * (0.5 * (b50 + m50)) + 10.0 * m50

        if cname == "Single_y11m_std":
            base_ev = ev
            base_boot_100 = boot_100
            f_str = "BASE"
            ci_str = "BASE"
            ci_vals = [0.0, 0.0]
        else:
            npos = sum(1 for k in range(5) if ev["per_fold"][str(k)]["mAP50_95"] > base_ev["per_fold"][str(k)]["mAP50_95"])
            f_str = f"{npos}/5"
            diffs = boot_100 - base_boot_100
            lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
            ci_vals = [lo, hi]
            ci_str = f"[{lo:+.2f}, {hi:+.2f}]"

        summary[cname] = {
            "models": sub_models,
            "box_models": box_models,
            "core_iou": core_iou,
            "ult_score": ult["score_100"],
            "coco_score": s_coco,
            "ult_50_95": ult["mAP50_95"],
            "ult_50": ult["mAP50"],
            "ult_mal50": ult["mal_AP50"],
            "coco_50_95": ov["mAP50_95"],
            "coco_50": ov["mAP50"],
            "coco_mal50": ov["malignant_AP50"],
            "ap75": ap75,
            "ap85": ap85,
            "ap90": ap90,
            "folds_pos_50_95": f_str,
            "boot_delta_100_ci95": ci_vals,
            "per_fold_50_95": [round(ev["per_fold"][str(k)]["mAP50_95"], 4) for k in range(5)],
        }
        print(
            f"  {cname:30s} | Ult={ult['score_100']:.3f} (50:95={ult['mAP50_95']:.4f}, 50={ult['mAP50']:.4f}, Mal={ult['mal_AP50']:.4f}) "
            f"| COCO={s_coco:.3f} (Δ95%CI {ci_str}) | AP75/85/90={ap75:.4f}/{ap85:.4f}/{ap90:.4f} | folds+={f_str}"
        )
        with open(os.path.join(OUT_DIR, f"oof_{cname}.json"), "w") as f:
            json.dump({"predictions": pred_map}, f)

    with open(os.path.join(OUT_DIR, "sprint_b_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full Sprint B summary -> {OUT_DIR}/sprint_b_summary.json ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
