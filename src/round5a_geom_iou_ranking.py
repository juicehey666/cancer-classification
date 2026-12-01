#!/usr/bin/env python3
"""
Round 5a (P0 — Zero-Training Geometric Consensus & IoU-Aware Ranking)
Grounded in:
  - Jiang et al. (ECCV 2018, IoU-Net): Localization quality decoupled from classification confidence
  - Zhang et al. (CVPR 2021, VarifocalNet): IoU-aware ranking for high-IoU mAP@50:95
  - Solovyev et al. (2021, WBF) & Daoud et al. (Sensors 2022): Cross-model & multi-scale box agreement

Evaluates on Dataset A 5-Fold OOF (strictly zero training, zero extra weights):
  1. Correlation of multi-view geometric consensus (`q_mean_iou`, `q_cross_iou`, `q_ms_std`) with true GT IoU
  2. Stability-weighted coordinate fusion across 12 views (YOLOv8m + RT-DETR-l x {576,640,704} x {orig,fliplr})
  3. IoU-quality-aware confidence ranking `conf * q_geom^alpha` (both 1Cls and cmSafeDual)
  4. Full Ultralytics 100-pt Score, AP@50..95, Best-F1 P/R, Ultralytics CM@0.25/F1, and 625-group Bootstrap 95% CI.
"""

import csv
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = "/home/stu1/research/isicdm"
sys.path.insert(0, os.path.join(ROOT, "src"))
from eval_det import compute_iou_matrix, evaluate_predictions, load_gt_from_splits, xywh_norm_to_xyxy_px
from eval_fliplr_tta import cluster_max_2cls
from eval_official import eval_ultralytics_native
from eval_sprint_b_ensemble import wbf_core_refined
from sprint_a_decoupled_box_refine import refine_box_coords
from sprint_a_multiscale_tta import get_high_ious
from stat_inference import fast_weighted_ap, precompute_class_detections
from train_stage2_cls import SpecialistClassifier, predict_probs
from verify_sprint_b_champions import run_ultralytics_cm

import cv2

SPLITS_CSV = os.path.join(ROOT, "splits", "splits_5fold.csv")
IMG_DIR = os.path.join(ROOT, "datasetA_train", "images")
LBL_DIR = os.path.join(ROOT, "datasetA_train", "labels")
S2_CONV_DIR = os.path.join(ROOT, "outputs", "s2_convnexts_tight", "weights")
CACHE_DIR = os.path.join(ROOT, "outputs", "sprint_b_ensemble")
OUT_DIR = os.path.join(ROOT, "outputs", "round5a_geom")


def compute_geom_consensus(final_bbox, v8_views_all, rt_views_all, w, h, match_iou=0.55):
    """
    Compute zero-training geometric localization quality signals from all 12 views
    (6 YOLOv8m views + 6 RT-DETR-l views across {640, 576, 704} x {orig, fliplr}):
      - q_all12: mean IoU between final_bbox and the best matched box in each of the 12 views (0 for missing views? No: separate matched mean & view coverage!)
      - q_matched: mean IoU across all matched views (measures pure spatial tightness!)
      - q_cross: IoU between mean YOLOv8m box and mean RT-DETR-l box (cross-paradigm boundary consensus!)
      - q_cov: fraction of the 12 views that detected this nodule
    """
    f_xy = xywh_norm_to_xyxy_px(final_bbox, w, h)[None, :]

    def match_views(vlist):
        ious, boxes, scores = [], [], []
        for bl in vlist:
            best_i, best_b, best_s = 0.0, None, 0.0
            for cand in bl:
                c_xy = xywh_norm_to_xyxy_px(cand["bbox"], w, h)[None, :]
                iou = float(compute_iou_matrix(f_xy, c_xy)[0, 0])
                if iou >= match_iou and iou > best_i:
                    best_i, best_b, best_s = iou, cand["bbox"], float(cand["s_loc"])
            if best_b is not None:
                ious.append(best_i)
                boxes.append(best_b)
                scores.append(best_s)
        return ious, boxes, scores

    v8_ious, v8_bs, v8_sc = match_views(v8_views_all)
    rt_ious, rt_bs, rt_sc = match_views(rt_views_all)
    all_ious = v8_ious + rt_ious
    q_matched = float(np.mean(all_ious)) if all_ious else 0.50
    q_cov = len(all_ious) / 12.0

    # Cross-architecture agreement between YOLOv8m consensus box and RT-DETR-l consensus box
    if v8_bs and rt_bs:
        w8 = np.array(v8_sc, dtype=np.float64) ** 2
        b8 = (w8[:, None] * np.array(v8_bs, dtype=np.float64)).sum(axis=0) / max(w8.sum(), 1e-8)
        wr = np.array(rt_sc, dtype=np.float64) ** 2
        br = (wr[:, None] * np.array(rt_bs, dtype=np.float64)).sum(axis=0) / max(wr.sum(), 1e-8)
        q_cross = float(
            compute_iou_matrix(
                xywh_norm_to_xyxy_px(b8.tolist(), w, h)[None, :],
                xywh_norm_to_xyxy_px(br.tolist(), w, h)[None, :],
            )[0, 0]
        )
        # Also compute stability-weighted coordinate fusion between v8_mean and rt_mean
        v8_self = float(np.mean(v8_ious)) if len(v8_ious) >= 2 else 0.70
        rt_self = float(np.mean(rt_ious)) if len(rt_ious) >= 2 else 0.70
        # Stability-weighted box (higher internal multi-scale consistency gets higher coordinate weight)
        wv = (v8_self ** 4) * (len(v8_bs) / 6.0)
        wt = (rt_self ** 4) * (len(rt_bs) / 6.0)
        stab_box = ((wv * b8 + wt * br) / max(wv + wt, 1e-8)).tolist()
        # Median coordinate box across all matched views (robust to single-view outlier!)
        med_box = np.median(np.array(v8_bs + rt_bs, dtype=np.float64), axis=0).tolist()
    else:
        q_cross = 0.50 * q_matched
        stab_box = list(final_bbox)
        med_box = list(final_bbox)

    return {
        "q_matched": q_matched,
        "q_cross": q_cross,
        "q_cov": q_cov,
        "q_joint": float(np.sqrt(q_matched * max(q_cross, 0.1))),
        "stab_box": stab_box,
        "med_box": med_box,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)
    rows = list(csv.DictReader(open(SPLITS_CSV)))
    img_cache = {}
    fold_imgs = {k: [] for k in range(5)}
    for r in rows:
        fn = r["filename"]
        fold_imgs[int(r["fold"])].append(fn)
        img_cache[fn] = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, fn)), cv2.COLOR_BGR2RGB)

    dedup_views, raw_views, ms_aux_views = {}, {}, {}
    for mkey in ("yv8m", "rtdetr"):
        c_obj = pickle.load(open(os.path.join(CACHE_DIR, f"cache_views_{mkey}.pkl"), "rb"))
        dedup_views[mkey] = c_obj["dedup"]
        raw_views[mkey] = c_obj["raw"]
        ms_aux_views[mkey] = c_obj["ms_aux"]
        if mkey == "rtdetr":
            for fn in dedup_views[mkey]:
                dedup_views[mkey][fn] = [
                    [b for b in bl if b.get("det_conf", b["s_loc"]) >= 0.025] for bl in dedup_views[mkey][fn]
                ]
                ms_aux_views[mkey][fn] = [
                    [b for b in bl if b.get("det_conf", b["s_loc"]) >= 0.025] for bl in ms_aux_views[mkey][fn]
                ]

    # Build base fold items + ConvNeXt-Small probs + geometric consensus signals
    fold_data = {}
    gt_ious, qm_l, qc_l, qj_l, sl_l = [], [], [], [], []
    for fold in range(5):
        f_list = fold_imgs[fold]
        fold_items = []
        for fn in f_list:
            w, h = gt_records[fn]["w"], gt_records[fn]["h"]
            v_lists = dedup_views["yv8m"][fn] + dedup_views["rtdetr"][fn]
            r_lists = raw_views["yv8m"][fn] + raw_views["rtdetr"][fn]
            fused = wbf_core_refined(v_lists, w, h, cluster_iou=0.55, core_iou=0.68, coord_power=2.0)
            v8_all = dedup_views["yv8m"][fn] + ms_aux_views["yv8m"][fn]
            rt_all = dedup_views["rtdetr"][fn] + ms_aux_views["rtdetr"][fn]
            aux_lists = ms_aux_views["yv8m"][fn] + ms_aux_views["rtdetr"][fn]
            for b in fused:
                c_xyxy = xywh_norm_to_xyxy_px(b["bbox"], w, h)
                p_dets = []
                for rxy, rsc in r_lists:
                    p0, p1 = cluster_max_2cls(c_xyxy, rxy, rsc, iou_thr=0.55)
                    p_dets.append(p1 / (p0 + p1 + 1e-8))
                ref_b = refine_box_coords(b, aux_lists, w, h, match_iou=0.65, power=2.0, base_mult=4.0)
                geom = compute_geom_consensus(ref_b, v8_all, rt_all, w, h, match_iou=0.55)
                fold_items.append({"filename": fn, **b, "p_det": float(np.mean(p_dets)), "ref_bbox": ref_b, **geom})

        ck_c = torch.load(os.path.join(S2_CONV_DIR, f"fold_{fold}_ema.pt"), map_location="cpu", weights_only=False)
        mc = SpecialistClassifier("convnext_small.fb_in22k_ft_in1k_384", use_pixel_ar=False).to(device)
        mc.load_state_dict(ck_c["state_dict"])
        mc.eval()
        probs = predict_probs(mc, fold_items, img_cache, "tight", 384, ck_c["ar_mean"], ck_c["ar_std"], device, hflip_tta=True)
        fold_data[fold] = (f_list, fold_items, probs)

        # Correlation on top-1 box per image
        by_fn = defaultdict(list)
        for it in fold_items:
            by_fn[it["filename"]].append(it)
        for fn in f_list:
            if not by_fn[fn]:
                continue
            top = max(by_fn[fn], key=lambda x: x["s_loc"])
            w, h = gt_records[fn]["w"], gt_records[fn]["h"]
            gb = xywh_norm_to_xyxy_px(gt_records[fn]["gts"][0]["bbox"], w, h)[None, :]
            tb = xywh_norm_to_xyxy_px(top["ref_bbox"], w, h)[None, :]
            gt_ious.append(float(compute_iou_matrix(gb, tb)[0, 0]))
            qm_l.append(top["q_matched"])
            qc_l.append(top["q_cross"])
            qj_l.append(top["q_joint"])
            sl_l.append(top["s_loc"])

    print("=== CORRELATION WITH TRUE GT IoU (N=%d TOP-1 BOXES) ===" % len(gt_ious))
    for lbl, arr in [("s_loc", sl_l), ("q_matched (12-view)", qm_l), ("q_cross (v8 vs rt)", qc_l), ("q_joint", qj_l)]:
        r_p = float(np.corrcoef(arr, gt_ious)[0, 1])
        r_s = float(spearmanr(arr, gt_ious).statistic)
        print(f"  {lbl:22s}: Pearson r = {r_p:+.4f} | Spearman rho = {r_s:+.4f}")

    # Save enriched base fold items for Round 5b!
    save_items = {}
    for fold in range(5):
        f_list, fold_items, probs = fold_data[fold]
        save_items[fold] = [
            {**it, "p_cls_conv": float(p)} for it, p in zip(fold_items, probs)
        ]
    with open(os.path.join(OUT_DIR, "oof_base_candidates_yv8m_rtdetr.json"), "w") as f:
        json.dump(save_items, f)

    # Bootstrap setup (5000 resamples across 625 groups)
    unique_groups = sorted(set(r["group_id"] for r in rows))
    g2i = {g: i for i, g in enumerate(unique_groups)}
    gidx_by_fn = {r["filename"]: g2i[r["group_id"]] for r in rows}
    strata = defaultdict(list)
    seen = set()
    for r in rows:
        gid = r["group_id"]
        if gid not in seen:
            seen.add(gid)
            strata[(int(r["fold"]), int(r["cls"]))].append(g2i[gid])
    strata_arrays = [np.array(v, dtype=np.int32) for _, v in sorted(strata.items())]
    B = 5000
    rng = np.random.default_rng(2026)
    rng_weights = []
    for _ in range(B):
        gw = np.zeros(len(unique_groups), dtype=np.float64)
        for sa in strata_arrays:
            picks = rng.choice(sa, size=len(sa), replace=True)
            np.add.at(gw, picks, 1.0)
        rng_weights.append(gw)

    def build_pm(box_key="ref_bbox", q_key=None, alpha=0.0, mode="cm_safe_dual"):
        pm = {}
        for fold in range(5):
            f_list, fold_items, probs = fold_data[fold]
            for fn in f_list:
                pm[fn] = []
            for b, p_cls in zip(fold_items, probs):
                pf = 0.5 * float(p_cls) + 0.5 * b["p_det"]
                cid = 1 if pf >= 0.50 else 0
                p_prim = pf if cid == 1 else (1.0 - pf)
                p_sec = 1.0 - p_prim
                q_mult = (float(b[q_key]) ** alpha) if (q_key and alpha > 0.0) else 1.0
                c_prim = float(np.clip(b["s_loc"] * p_prim * q_mult, 0.0, 1.0))
                bx = b[box_key]
                if c_prim >= 0.001:
                    pm[b["filename"]].append({"cls": cid, "bbox": bx, "conf": c_prim})
                if mode == "cm_safe_dual":
                    c_sec = float(np.clip(0.48 * b["s_loc"] * p_sec * q_mult, 0.0, 0.249))
                    if c_sec >= 0.001:
                        pm[b["filename"]].append({"cls": 1 - cid, "bbox": bx, "conf": c_sec})
        return pm

    configs = [
        ("BASE_R4_cmSafeDual", "ref_bbox", None, 0.0, "cm_safe_dual"),
        ("5a_StabWeightedBox", "stab_box", None, 0.0, "cm_safe_dual"),
        ("5a_Median12ViewBox", "med_box", None, 0.0, "cm_safe_dual"),
        ("5a_IoURank_qMatched_a0.5", "ref_bbox", "q_matched", 0.5, "cm_safe_dual"),
        ("5a_IoURank_qMatched_a1.0", "ref_bbox", "q_matched", 1.0, "cm_safe_dual"),
        ("5a_IoURank_qMatched_a1.5", "ref_bbox", "q_matched", 1.5, "cm_safe_dual"),
        ("5a_IoURank_qMatched_a2.0", "ref_bbox", "q_matched", 2.0, "cm_safe_dual"),
        ("5a_IoURank_qCross_a0.5", "ref_bbox", "q_cross", 0.5, "cm_safe_dual"),
        ("5a_IoURank_qCross_a1.0", "ref_bbox", "q_cross", 1.0, "cm_safe_dual"),
        ("5a_IoURank_qJoint_a1.0", "ref_bbox", "q_joint", 1.0, "cm_safe_dual"),
        ("5a_IoURank_qJoint_a1.5", "ref_bbox", "q_joint", 1.5, "cm_safe_dual"),
        ("5a_IoURank_qJoint_a2.0", "ref_bbox", "q_joint", 2.0, "cm_safe_dual"),
        ("BASE_R4_1Cls", "ref_bbox", None, 0.0, "1cls"),
        ("5a_1Cls_qMatched_a1.5", "ref_bbox", "q_matched", 1.5, "1cls"),
        ("5a_1Cls_qJoint_a1.5", "ref_bbox", "q_joint", 1.5, "1cls"),
    ]

    print("\n================ ROUND 5a CONTROLLED SCOREBOARD (N=637, 5-FOLD OOF) ================")
    base_boot = None
    base_f = None
    results = {}
    for name, bkey, qkey, alpha, mode in configs:
        pm = build_pm(bkey, qkey, alpha, mode)
        ult = eval_ultralytics_native(gt_records, pm, min_conf=0.001, max_det=100)
        ev = evaluate_predictions(gt_records, pm, op_confs=(0.25,))
        ov = ev["overall"]
        s_coco = 75.0 * ov["mAP50_95"] + 15.0 * ov["mAP50"] + 10.0 * ov["malignant_AP50"]
        ap75, ap85, ap90 = get_high_ious(gt_records, pm)
        cm25 = run_ultralytics_cm(gt_records, pm, conf_thr=0.25, iou_thr=0.50)
        bg25 = cm25[0][2] + cm25[1][2]

        f_scores = []
        for k in range(5):
            uk = eval_ultralytics_native(
                {fn: gt_records[fn] for fn in fold_imgs[k]},
                {fn: pm[fn] for fn in fold_imgs[k]},
                min_conf=0.001,
                max_det=100,
            )
            f_scores.append(uk["score_100"])

        pc0 = precompute_class_detections(gt_records, pm, gidx_by_fn, 0)
        pc1 = precompute_class_detections(gt_records, pm, gidx_by_fn, 1)
        boot_s = np.zeros(B)
        for bi, gw in enumerate(rng_weights):
            b50, b5095 = fast_weighted_ap(*pc0, gw)
            m50, m5095 = fast_weighted_ap(*pc1, gw)
            boot_s[bi] = 75.0 * (0.5 * (b5095 + m5095)) + 15.0 * (0.5 * (b50 + m50)) + 10.0 * m50

        if name == "BASE_R4_cmSafeDual":
            base_boot = boot_s
            base_f = f_scores
            ci_str = "BASE"
            f_str = "BASE"
        elif mode == "cm_safe_dual":
            ds = boot_s - base_boot
            ci_str = f"[{np.percentile(ds, 2.5):+.3f}, {np.percentile(ds, 97.5):+.3f}]"
            f_str = f"{sum(a > b for a, b in zip(f_scores, base_f))}/5"
        else:
            ci_str = "(1Cls)"
            f_str = "-"

        print(
            f"  {name:26s} | Ult={ult['score_100']:.3f} (50:95={ult['mAP50_95']:.4f}, 50={ult['mAP50']:.4f}, Mal={ult['mal_AP50']:.4f}) "
            f"| COCO={s_coco:.3f} {ci_str:18s} | AP85/90={ap85:.4f}/{ap90:.4f} | F1 P/R={ult['macro_P_bestF1']:.3f}/{ult['macro_R_bestF1']:.3f} | Bg25={bg25} | f+={f_str}"
        )
        results[name] = {
            "ult": ult,
            "coco_score": s_coco,
            "ap75": ap75,
            "ap85": ap85,
            "ap90": ap90,
            "fold_ult_scores": [round(x, 3) for x in f_scores],
            "cm25_bgfp": bg25,
        }

    with open(os.path.join(OUT_DIR, "round5a_summary.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {OUT_DIR}/round5a_summary.json")


if __name__ == "__main__":
    main()
