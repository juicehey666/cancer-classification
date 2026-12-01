#!/usr/bin/env python3
"""
Round 5c Controlled Evaluation: Native 768x768 RT-DETR-l (`rtdetr_l_768_last80`)
vs 640x640 RT-DETR-l (`rtdetr_l_640_last80`) and Round 4 / Round 5 Champions.

Evaluates on Dataset A 5-Fold OOF (N=637, 625 independent groups):
  1. Pure single-variable resolution test: Single `rtdetr768` vs Single `rtdetr640`
  2. Direct 2-detector replacement (zero extra weights): `yv8m + rtdetr768` vs `yv8m + rtdetr640`
  3. Multi-resolution cross-paradigm 3-detector ensemble: `yv8m + rtdetr640 + rtdetr768`
  4. Stacking with verified Round 5a (`q_matched^0.5`) and Round 5b (`4-ch BoxMask` context branch)
  5. Full 5000-resample 625-group Paired Bootstrap 95% CIs, Per-Fold consistency (/5),
     AP@75/85/90/95, Best-F1 P/R, and Ultralytics CM@0.25 / CM@Best-F1.
"""

import csv
import json
import os
import pickle
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = "/home/stu1/research/isicdm"
sys.path.insert(0, os.path.join(ROOT, "src"))
from eval_det import compute_iou_matrix, evaluate_predictions, load_gt_from_splits, xywh_norm_to_xyxy_px
from eval_fliplr_tta import cluster_max_2cls, run_yolo_predict_flipped
from eval_official import eval_ultralytics_native
from eval_sprint_b_ensemble import extract_rtdetr_raw_queries_batch, wbf_core_refined
from infer_testB import run_yolo_predict_orig
from round5a_geom_iou_ranking import compute_geom_consensus
from sprint_a_decoupled_box_refine import refine_box_coords
from sprint_a_multiscale_tta import get_high_ious
from stat_inference import fast_weighted_ap, precompute_class_detections
from train_stage2_cls import SpecialistClassifier, deduplicate_stage1_boxes, predict_probs
from train_stage2_multitask_refiner import MultiTaskROIRefinerNet, predict_multitask_roi
from verify_sprint_b_champions import run_ultralytics_cm

SPLITS_CSV = os.path.join(ROOT, "splits", "splits_5fold.csv")
IMG_DIR = os.path.join(ROOT, "datasetA_train", "images")
LBL_DIR = os.path.join(ROOT, "datasetA_train", "labels")
CACHE_DIR = os.path.join(ROOT, "outputs", "sprint_b_ensemble")
S2_CONV_DIR = os.path.join(ROOT, "outputs", "s2_convnexts_tight", "weights")
R5B_WEIGHTS = os.path.join(ROOT, "outputs", "round5b_roi_refiner", "weights")
RT768_WEIGHTS = os.path.join(ROOT, "outputs", "rtdetr_l_768_last80", "weights")
OUT_DIR = os.path.join(ROOT, "outputs", "round5c_rtdetr768")


def extract_or_load_rtdetr768(fold_imgs, gt_records, device):
    pkl_p = os.path.join(CACHE_DIR, "cache_views_rtdetr768.pkl")
    if os.path.isfile(pkl_p):
        print(f"[Cache Hit] Loading {pkl_p}")
        c_obj = pickle.load(open(pkl_p, "rb"))
    else:
        print("[Extract] Extracting 5-fold RT-DETR-l-768 orig/fliplr + multi-scale (640, 832) + pre-topk queries...")
        dedup, raw, ms_aux = {}, {}, {}
        for fold in range(5):
            f_list = fold_imgs[fold]
            f_paths = [os.path.join(IMG_DIR, fn) for fn in f_list]
            wp = os.path.join(RT768_WEIGHTS, f"fold_{fold}", "weights", "last.pt")
            assert os.path.isfile(wp), f"Missing {wp}"

            po = run_yolo_predict_orig(wp, f_paths, imgsz=768, device=0)
            pf = run_yolo_predict_flipped(wp, f_paths, imgsz=768, device=0)
            for fn in f_list:
                w, h = gt_records[fn]["w"], gt_records[fn]["h"]
                dedup[fn] = [
                    deduplicate_stage1_boxes(po[fn], w, h, iou_thr=0.55),
                    deduplicate_stage1_boxes(pf[fn], w, h, iou_thr=0.55),
                ]
                ms_aux[fn] = []

            for aux_sz in (640, 832):
                po_s = run_yolo_predict_orig(wp, f_paths, imgsz=aux_sz, device=0)
                pf_s = run_yolo_predict_flipped(wp, f_paths, imgsz=aux_sz, device=0)
                for fn in f_list:
                    w, h = gt_records[fn]["w"], gt_records[fn]["h"]
                    ms_aux[fn].append(deduplicate_stage1_boxes(po_s[fn], w, h, iou_thr=0.55))
                    ms_aux[fn].append(deduplicate_stage1_boxes(pf_s[fn], w, h, iou_thr=0.55))

            det = YOLO(wp)
            det.model.to(device).eval()
            for start in range(0, len(f_list), 12):
                cfns = f_list[start : start + 12]
                cpaths = [os.path.join(IMG_DIR, fn) for fn in cfns]
                ro_b = extract_rtdetr_raw_queries_batch(det, cpaths, imgsz=768, flipped=False, device=device)
                rf_b = extract_rtdetr_raw_queries_batch(det, cpaths, imgsz=768, flipped=True, device=device)
                for fn, ro, rf in zip(cfns, ro_b, rf_b):
                    raw[fn] = [ro, rf]
            del det
            torch.cuda.empty_cache()

        c_obj = {"dedup": dedup, "raw": raw, "ms_aux": ms_aux}
        with open(pkl_p, "wb") as f:
            pickle.dump(c_obj, f)
        print(f"[Saved Cache] {pkl_p}")

    # Filter RT-DETR uniform background query floor (< 0.025)
    for fn in c_obj["dedup"]:
        c_obj["dedup"][fn] = [[b for b in bl if b.get("det_conf", b["s_loc"]) >= 0.025] for bl in c_obj["dedup"][fn]]
        c_obj["ms_aux"][fn] = [[b for b in bl if b.get("det_conf", b["s_loc"]) >= 0.025] for bl in c_obj["ms_aux"][fn]]
    return c_obj


def compute_general_q_matched(final_bbox, all_view_lists, w, h, match_iou=0.55):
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


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)
    gt_wh_map = {fn: (rec["w"], rec["h"]) for fn, rec in gt_records.items()}
    rows = list(csv.DictReader(open(SPLITS_CSV)))
    img_cache = {}
    fold_imgs = {k: [] for k in range(5)}
    for r in rows:
        fn = r["filename"]
        fold_imgs[int(r["fold"])].append(fn)
        img_cache[fn] = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, fn)), cv2.COLOR_BGR2RGB)

    # Load all cached Stage-1 models: yv8m, rtdetr (640), rtdetr768, y11m
    dedup_views, raw_views, ms_aux_views = {}, {}, {}
    for mkey in ("yv8m", "rtdetr", "y11m"):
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

    c768 = extract_or_load_rtdetr768(fold_imgs, gt_records, device)
    dedup_views["rtdetr768"] = c768["dedup"]
    raw_views["rtdetr768"] = c768["raw"]
    ms_aux_views["rtdetr768"] = c768["ms_aux"]

    # Load Stage-2 models (ConvNeXt-S Tight + Round 5b 4-ch BoxMask ConvNeXt-S)
    s2_conv, s2_r5b = [], []
    for fold in range(5):
        ck_c = torch.load(os.path.join(S2_CONV_DIR, f"fold_{fold}_ema.pt"), map_location="cpu", weights_only=False)
        mc = SpecialistClassifier("convnext_small.fb_in22k_ft_in1k_384", use_pixel_ar=False).to(device)
        mc.load_state_dict(ck_c["state_dict"])
        mc.eval()
        s2_conv.append((mc, ck_c["ar_mean"], ck_c["ar_std"]))

        ck_b = torch.load(os.path.join(R5B_WEIGHTS, f"fold_{fold}_ema.pt"), map_location="cpu", weights_only=False)
        mb = MultiTaskROIRefinerNet(drop_rate=0.25).to(device)
        mb.load_state_dict(ck_b["state_dict"])
        mb.eval()
        s2_r5b.append(mb)

    def build_group(sub_models, core_iou=0.68, c_pow=2.0):
        out = {}
        ious_top1 = []
        for fold in range(5):
            f_list = fold_imgs[fold]
            fold_items = []
            for fn in f_list:
                w, h = gt_wh_map[fn]
                v_lists, r_lists, aux_lists, all_v = [], [], [], []
                for mk in sub_models:
                    v_lists.extend(dedup_views[mk][fn])
                    r_lists.extend(raw_views[mk][fn])
                    aux_lists.extend(ms_aux_views[mk][fn])
                    all_v.extend(dedup_views[mk][fn] + ms_aux_views[mk][fn])
                fused = wbf_core_refined(v_lists, w, h, cluster_iou=0.55, core_iou=core_iou, coord_power=c_pow)
                for b in fused:
                    c_xyxy = xywh_norm_to_xyxy_px(b["bbox"], w, h)
                    p_dets = []
                    for rxy, rsc in r_lists:
                        p0, p1 = cluster_max_2cls(c_xyxy, rxy, rsc, iou_thr=0.55)
                        p_dets.append(p1 / (p0 + p1 + 1e-8))
                    ref_b = refine_box_coords(b, aux_lists, w, h, match_iou=0.65, power=2.0, base_mult=float(2 * len(sub_models)))
                    qm = compute_general_q_matched(ref_b, all_v, w, h, match_iou=0.55)
                    fold_items.append({"filename": fn, **b, "p_det": float(np.mean(p_dets)), "ref_bbox": ref_b, "q_matched": qm})

            mc, arm, ars = s2_conv[fold]
            p_conv = predict_probs(mc, fold_items, img_cache, "tight", 384, arm, ars, device, hflip_tta=True)
            r5b_out = predict_multitask_roi(s2_r5b[fold], fold_items, img_cache, gt_wh_map, device, img_size=384, hflip_tta=True)
            for it, pc, rb in zip(fold_items, p_conv, r5b_out):
                it["p_cls_conv"] = float(pc)
                it["r5b_p_cls"] = float(rb["p_cls_roi"])
            out[fold] = fold_items

            by_fn = defaultdict(list)
            for it in fold_items:
                by_fn[it["filename"]].append(it)
            for fn in f_list:
                if by_fn[fn]:
                    top = max(by_fn[fn], key=lambda x: x["s_loc"])
                    w, h = gt_wh_map[fn]
                    gb = xywh_norm_to_xyxy_px(gt_records[fn]["gts"][0]["bbox"], w, h)[None, :]
                    ious_top1.append(float(compute_iou_matrix(gb, xywh_norm_to_xyxy_px(top["ref_bbox"], w, h)[None, :])[0, 0]))
        print(
            f"  [Loc Audit {'+'.join(sub_models):26s}] MeanIoU={np.mean(ious_top1):.4f} MedIoU={np.median(ious_top1):.4f} "
            f"| >=0.85:{sum(x>=0.85 for x in ious_top1)} >=0.90:{sum(x>=0.90 for x in ious_top1)} >=0.95:{sum(x>=0.95 for x in ious_top1)}"
        )
        return out

    print("\n=== STAGE-1 LOCALIZATION AUDIT (TOP-1 BOX IoU ON N=637) ===")
    g_rt640 = build_group(["rtdetr"], core_iou=0.0, c_pow=1.0)
    g_rt768 = build_group(["rtdetr768"], core_iou=0.0, c_pow=1.0)
    g_v8_rt640 = build_group(["yv8m", "rtdetr"], core_iou=0.68, c_pow=2.0)
    g_v8_rt768 = build_group(["yv8m", "rtdetr768"], core_iou=0.68, c_pow=2.0)
    g_rt640_768 = build_group(["rtdetr", "rtdetr768"], core_iou=0.68, c_pow=2.0)
    g_v8_rt640_768 = build_group(["yv8m", "rtdetr", "rtdetr768"], core_iou=0.68, c_pow=2.0)
    g_all4 = build_group(["y11m", "yv8m", "rtdetr", "rtdetr768"], core_iou=0.68, c_pow=2.0)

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

    def make_pm(grp, cls_mode="orig", q_pow=0.0, dual_mode="cm_safe_dual"):
        pm = {}
        for fold in range(5):
            for fn in fold_imgs[fold]:
                pm[fn] = []
            for b in grp[fold]:
                p_s2 = b["p_cls_conv"] if cls_mode == "orig" else (0.5 * b["p_cls_conv"] + 0.5 * b["r5b_p_cls"])
                pf = 0.5 * p_s2 + 0.5 * b["p_det"]
                cid = 1 if pf >= 0.50 else 0
                p_prim = pf if cid == 1 else (1.0 - pf)
                p_sec = 1.0 - p_prim
                qm = (b["q_matched"] ** q_pow) if q_pow > 0.0 else 1.0
                c1 = float(np.clip(b["s_loc"] * p_prim * qm, 0.0, 1.0))
                if c1 >= 0.001:
                    pm[b["filename"]].append({"cls": cid, "bbox": b["ref_bbox"], "conf": c1})
                if dual_mode == "cm_safe_dual":
                    c2 = float(np.clip(0.48 * b["s_loc"] * p_sec * qm, 0.0, 0.249))
                    if c2 >= 0.001:
                        pm[b["filename"]].append({"cls": 1 - cid, "bbox": b["ref_bbox"], "conf": c2})
        return pm

    candidates = [
        ("Single_rtdetr640_cmSafe", g_rt640, "orig", 0.0),
        ("Single_rtdetr768_cmSafe", g_rt768, "orig", 0.0),
        ("BASE_R4_v8+rt640", g_v8_rt640, "orig", 0.0),
        ("BASE_R5_v8+rt640_qm+Mask", g_v8_rt640, "ens50", 0.5),
        ("R5c_v8+rt768_base", g_v8_rt768, "orig", 0.0),
        ("R5c_v8+rt768_qm0.5", g_v8_rt768, "orig", 0.5),
        ("R5c_v8+rt768_qm+Mask", g_v8_rt768, "ens50", 0.5),
        ("R5c_rt640+rt768_qm+Mask", g_rt640_768, "ens50", 0.5),
        ("R5c_v8+rt640+rt768_base", g_v8_rt640_768, "orig", 0.0),
        ("R5c_v8+rt640+rt768_qm0.5", g_v8_rt640_768, "orig", 0.5),
        ("R5c_v8+rt640+rt768_qm+Mask", g_v8_rt640_768, "ens50", 0.5),
        ("R5c_y11m+v8+rt640+rt768_qm+M", g_all4, "ens50", 0.5),
    ]

    print("\n================ ROUND 5c CONTROLLED SCOREBOARD (N=637, 5-FOLD OOF) ================")
    boot_r4, f_r4 = None, None
    summary = {}
    for name, grp, cmode, qpow in candidates:
        pm = make_pm(grp, cmode, qpow, "cm_safe_dual")
        ult = eval_ultralytics_native(gt_records, pm, min_conf=0.001, max_det=100)
        ov = evaluate_predictions(gt_records, pm, op_confs=(0.25,))["overall"]
        s_coco = 75.0 * ov["mAP50_95"] + 15.0 * ov["mAP50"] + 10.0 * ov["malignant_AP50"]
        ap75, ap85, ap90 = get_high_ious(gt_records, pm)
        cm25 = run_ultralytics_cm(gt_records, pm, conf_thr=0.25, iou_thr=0.50)
        cmf1 = run_ultralytics_cm(gt_records, pm, conf_thr=ult["best_f1_conf"], iou_thr=0.50)
        bg25 = cm25[0][2] + cm25[1][2]
        mal_tp25 = cm25[1][1]

        f_scores = [
            round(
                eval_ultralytics_native(
                    {fn: gt_records[fn] for fn in fold_imgs[k]},
                    {fn: pm[fn] for fn in fold_imgs[k]},
                    min_conf=0.001,
                    max_det=100,
                )["score_100"],
                3,
            )
            for k in range(5)
        ]

        pc0 = precompute_class_detections(gt_records, pm, gidx_by_fn, 0)
        pc1 = precompute_class_detections(gt_records, pm, gidx_by_fn, 1)
        bs = np.zeros(B)
        for bi, gw in enumerate(rng_weights):
            b50, b5095 = fast_weighted_ap(*pc0, gw)
            m50, m5095 = fast_weighted_ap(*pc1, gw)
            bs[bi] = 75.0 * (0.5 * (b5095 + m5095)) + 15.0 * (0.5 * (b50 + m50)) + 10.0 * m50

        if name == "BASE_R4_v8+rt640":
            boot_r4 = bs
            f_r4 = f_scores

        if boot_r4 is not None and name != "BASE_R4_v8+rt640":
            ds = bs - boot_r4
            ci_str = f"[{np.percentile(ds, 2.5):+.3f}, {np.percentile(ds, 97.5):+.3f}]"
            f_str = f"{sum(a > b for a, b in zip(f_scores, f_r4))}/5"
        elif name == "BASE_R4_v8+rt640":
            ci_str = "BASE_R4"
            f_str = "BASE"
        else:
            ci_str = "-"
            f_str = "-"

        print(
            f"  {name:29s} | Ult={ult['score_100']:.3f} (50:95={ult['mAP50_95']:.4f}, 50={ult['mAP50']:.4f}, Mal={ult['mal_AP50']:.4f}) "
            f"| COCO={s_coco:.3f} {ci_str:18s} | AP85/90={ap85:.4f}/{ap90:.4f} | F1={ult['macro_P_bestF1']:.3f}/{ult['macro_R_bestF1']:.3f} | MalTP25={mal_tp25} Bg25={bg25} | f+={f_str}"
        )
        summary[name] = {
            "ult": ult,
            "coco_score": s_coco,
            "ap75": ap75,
            "ap85": ap85,
            "ap90": ap90,
            "fold_ult_scores": f_scores,
            "cm25": cm25,
            "cmf1": cmf1,
        }
        with open(os.path.join(OUT_DIR, f"oof_{name}.json"), "w") as f:
            json.dump({"predictions": pm}, f)

    with open(os.path.join(OUT_DIR, "round5c_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {OUT_DIR}/round5c_summary.json ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
