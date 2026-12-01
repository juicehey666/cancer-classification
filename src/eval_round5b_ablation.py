#!/usr/bin/env python3
"""
Round 5b Independent Component Ablation & 625-Group Bootstrap Gate (N=637, 5-Fold OOF).

Independently ablates each Zotero-grounded module of MultiTaskROIRefinerNet:
  1. Box Refinement Head (Chen et al. 2023): 1-step full, 0.5-damped blend, 2-step iterative
  2. Learned IoU-Net Head (Jiang et al. ECCV 2018): correlation vs true GT IoU + ranking alone & fused with 5a q_matched
  3. 4-ch BoxMask-Guided Context Classifier (Fan et al. MedIA 2023 + Cui et al. Med Phys 2022): replacing or ensembling ConvNeXt-S Tight
  4. Full Unified Single-Stage-2 Replacement (zero extra Stage-2 weight footprint vs R4!)

Reports Official Ultralytics 100-pt Score, COCO 101-pt Score, AP@75/85/90/95, Best-F1 P/R,
Ultralytics CM@0.25 & CM@Best-F1, Per-Fold consistency (/5), and 5000-resample 625-group Bootstrap 95% CIs.
"""

import csv
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = "/home/stu1/research/isicdm"
sys.path.insert(0, os.path.join(ROOT, "src"))
from eval_det import compute_iou_matrix, evaluate_predictions, load_gt_from_splits, xywh_norm_to_xyxy_px
from eval_official import eval_ultralytics_native
from sprint_a_multiscale_tta import get_high_ious
from stat_inference import fast_weighted_ap, precompute_class_detections
from train_stage2_multitask_refiner import MultiTaskROIRefinerNet, predict_multitask_roi
from verify_sprint_b_champions import run_ultralytics_cm

SPLITS_CSV = os.path.join(ROOT, "splits", "splits_5fold.csv")
IMG_DIR = os.path.join(ROOT, "datasetA_train", "images")
LBL_DIR = os.path.join(ROOT, "datasetA_train", "labels")
BASE_CANDS_JSON = os.path.join(ROOT, "outputs", "round5a_geom", "oof_base_candidates_yv8m_rtdetr.json")
R5B_WEIGHTS = os.path.join(ROOT, "outputs", "round5b_roi_refiner", "weights")
OUT_DIR = os.path.join(ROOT, "outputs", "round5b_roi_refiner")


def blend_boxes(b1, b2, w2=0.5):
    return [(1.0 - w2) * a + w2 * b for a, b in zip(b1, b2)]


def main():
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

    base_cands = json.load(open(BASE_CANDS_JSON))
    # Run strictly out-of-fold inference (1-step AND 2-step iterative!)
    enriched = {}
    for fold in range(5):
        items = base_cands[str(fold)]
        ckpt = torch.load(os.path.join(R5B_WEIGHTS, f"fold_{fold}_ema.pt"), map_location="cpu", weights_only=False)
        model = MultiTaskROIRefinerNet(drop_rate=0.25).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        # Step 1 refinement
        step1 = predict_multitask_roi(model, items, img_cache, gt_wh_map, device, img_size=384, hflip_tta=True)
        # Step 2 iterative refinement (feeding step 1 refined boxes back in!)
        items_s2 = [{**it, "ref_bbox": s1["refined_bbox"]} for it, s1 in zip(items, step1)]
        step2 = predict_multitask_roi(model, items_s2, img_cache, gt_wh_map, device, img_size=384, hflip_tta=True)

        fold_out = []
        for it, s1, s2 in zip(items, step1, step2):
            fold_out.append({
                **it,
                "r5b_box_s1": s1["refined_bbox"],
                "r5b_box_blend50": blend_boxes(it["ref_bbox"], s1["refined_bbox"], 0.5),
                "r5b_box_blend30": blend_boxes(it["ref_bbox"], s1["refined_bbox"], 0.3),
                "r5b_box_s2": s2["refined_bbox"],
                "r5b_iou_in": s1["pred_iou_in"],
                "r5b_iou_ref": s1["pred_iou_ref"],
                "r5b_iou_s2": s2["pred_iou_in"],
                "r5b_p_cls": s1["p_cls_roi"],
                "r5b_p_cls_s2": s2["p_cls_roi"],
            })
        enriched[fold] = fold_out

    with open(os.path.join(OUT_DIR, "oof_enriched_round5b.json"), "w") as f:
        json.dump(enriched, f)

    # Diagnostic 1: Top-1 GT IoU improvement & IoU-Net correlation
    iou_orig, iou_b30, iou_b50, iou_s1, iou_s2 = [], [], [], [], []
    piou_in, piou_ref, qm_l = [], [], []
    for fold in range(5):
        by_fn = defaultdict(list)
        for it in enriched[fold]:
            by_fn[it["filename"]].append(it)
        for fn in fold_imgs[fold]:
            if not by_fn[fn]:
                continue
            top = max(by_fn[fn], key=lambda x: x["s_loc"])
            w, h = gt_wh_map[fn]
            gb = xywh_norm_to_xyxy_px(gt_records[fn]["gts"][0]["bbox"], w, h)[None, :]
            for arr, key in [
                (iou_orig, "ref_bbox"),
                (iou_b30, "r5b_box_blend30"),
                (iou_b50, "r5b_box_blend50"),
                (iou_s1, "r5b_box_s1"),
                (iou_s2, "r5b_box_s2"),
            ]:
                arr.append(float(compute_iou_matrix(gb, xywh_norm_to_xyxy_px(top[key], w, h)[None, :])[0, 0]))
            piou_in.append(top["r5b_iou_in"])
            piou_ref.append(top["r5b_iou_ref"])
            qm_l.append(top["q_matched"])

    print("=== ROUND 5b TOP-1 LOCALIZATION & IoU-NET DIAGNOSTIC (N=%d) ===" % len(iou_orig))
    for lbl, arr in [
        ("R4 Base (coreWBF+msRef)", iou_orig),
        ("R5b Blend 30% Refiner  ", iou_b30),
        ("R5b Blend 50% Refiner  ", iou_b50),
        ("R5b 1-Step Full Refiner", iou_s1),
        ("R5b 2-Step Iter Refiner", iou_s2),
    ]:
        print(
            f"  {lbl}: MeanIoU={np.mean(arr):.4f} MedIoU={np.median(arr):.4f} | >=0.85: {sum(x>=0.85 for x in arr)} | >=0.90: {sum(x>=0.90 for x in arr)} | >=0.95: {sum(x>=0.95 for x in arr)}"
        )
    print(
        f"  IoU-Net Corr (pred_iou_in vs true orig IoU): Pearson r={np.corrcoef(piou_in, iou_orig)[0,1]:+.4f} | Spearman rho={spearmanr(piou_in, iou_orig).statistic:+.4f}"
    )
    print(
        f"  IoU-Net Corr (pred_iou_ref vs true s1 IoU) : Pearson r={np.corrcoef(piou_ref, iou_s1)[0,1]:+.4f} | Spearman rho={spearmanr(piou_ref, iou_s1).statistic:+.4f}"
    )
    joint_q = [0.5 * a + 0.5 * b for a, b in zip(piou_in, qm_l)]
    print(
        f"  Combined (0.5*pred_iou_in + 0.5*q_matched) : Pearson r={np.corrcoef(joint_q, iou_orig)[0,1]:+.4f} | Spearman rho={spearmanr(joint_q, iou_orig).statistic:+.4f}"
    )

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

    def build_pm(box_key="ref_bbox", cls_mode="orig", rank_mode="none"):
        pm = {}
        for fold in range(5):
            for fn in fold_imgs[fold]:
                pm[fn] = []
            for b in enriched[fold]:
                if cls_mode == "orig":
                    p_s2 = b["p_cls_conv"]
                elif cls_mode == "r5b":
                    p_s2 = b["r5b_p_cls"]
                elif cls_mode == "ens50":
                    p_s2 = 0.5 * b["p_cls_conv"] + 0.5 * b["r5b_p_cls"]
                pf = 0.5 * float(p_s2) + 0.5 * b["p_det"]
                cid = 1 if pf >= 0.50 else 0
                p_prim = pf if cid == 1 else (1.0 - pf)
                p_sec = 1.0 - p_prim

                if rank_mode == "none":
                    q_mult = 1.0
                elif rank_mode == "qm0.5":
                    q_mult = b["q_matched"] ** 0.5
                elif rank_mode == "piou_in0.5":
                    q_mult = b["r5b_iou_in"] ** 0.5
                elif rank_mode == "piou_in1.0":
                    q_mult = b["r5b_iou_in"] ** 1.0
                elif rank_mode == "piou_ref0.5":
                    q_mult = b["r5b_iou_ref"] ** 0.5
                elif rank_mode == "piou_ref1.0":
                    q_mult = b["r5b_iou_ref"] ** 1.0
                elif rank_mode == "qm0.5_piou0.5":
                    q_mult = (b["q_matched"] ** 0.5) * (b["r5b_iou_in"] ** 0.5)
                elif rank_mode == "qm0.5_piouref0.5":
                    q_mult = (b["q_matched"] ** 0.5) * (b["r5b_iou_ref"] ** 0.5)

                bx = b[box_key]
                c_prim = float(np.clip(b["s_loc"] * p_prim * q_mult, 0.0, 1.0))
                c_sec = float(np.clip(0.48 * b["s_loc"] * p_sec * q_mult, 0.0, 0.249))
                if c_prim >= 0.001:
                    pm[b["filename"]].append({"cls": cid, "bbox": bx, "conf": c_prim})
                if c_sec >= 0.001:
                    pm[b["filename"]].append({"cls": 1 - cid, "bbox": bx, "conf": c_sec})
        return pm

    ablation_rows = [
        ("BASE_R4_cmSafeDual", "ref_bbox", "orig", "none"),
        ("BASE_R5a_qMatched0.5", "ref_bbox", "orig", "qm0.5"),
        # Single-module ablation A: Box Refinement ONLY
        ("5b_A_BoxOnly_blend30", "r5b_box_blend30", "orig", "none"),
        ("5b_A_BoxOnly_blend50", "r5b_box_blend50", "orig", "none"),
        ("5b_A_BoxOnly_1step", "r5b_box_s1", "orig", "none"),
        ("5b_A_BoxOnly_2step", "r5b_box_s2", "orig", "none"),
        # Single-module ablation B: IoU-Net Ranking ONLY
        ("5b_B_IoUNet_a0.5", "ref_bbox", "orig", "piou_in0.5"),
        ("5b_B_IoUNet_a1.0", "ref_bbox", "orig", "piou_in1.0"),
        ("5b_B_qMatched+IoUNet", "ref_bbox", "orig", "qm0.5_piou0.5"),
        # Single-module ablation C: 4-ch BoxMask Classifier ONLY
        ("5b_C_MaskCls_Only", "ref_bbox", "r5b", "none"),
        ("5b_C_MaskCls+Conv_50", "ref_bbox", "ens50", "none"),
        # Combined / Unified Single-Stage-2 Head
        ("5b_Unified_s1_piou", "r5b_box_s1", "r5b", "piou_ref0.5"),
        ("5b_Unified_s1_qm+piou", "r5b_box_s1", "r5b", "qm0.5_piouref0.5"),
        ("5b_Unified_b50_qm+piou", "r5b_box_blend50", "r5b", "qm0.5_piouref0.5"),
        ("5b_EnsCls_b50_qm+piou", "r5b_box_blend50", "ens50", "qm0.5_piouref0.5"),
        ("5b_EnsCls_origB_qm+piou", "ref_bbox", "ens50", "qm0.5_piou0.5"),
    ]

    print("\n================ ROUND 5b INDEPENDENT ABLATION SCOREBOARD (N=637) ================")
    base_boot = None
    base_f = None
    summary = {}
    for name, bkey, cmode, rmode in ablation_rows:
        pm = build_pm(bkey, cmode, rmode)
        ult = eval_ultralytics_native(gt_records, pm, min_conf=0.001, max_det=100)
        ev = evaluate_predictions(gt_records, pm, op_confs=(0.25,))
        ov = ev["overall"]
        s_coco = 75.0 * ov["mAP50_95"] + 15.0 * ov["mAP50"] + 10.0 * ov["malignant_AP50"]
        ap75, ap85, ap90 = get_high_ious(gt_records, pm)
        cm25 = run_ultralytics_cm(gt_records, pm, conf_thr=0.25, iou_thr=0.50)
        cmf1 = run_ultralytics_cm(gt_records, pm, conf_thr=ult["best_f1_conf"], iou_thr=0.50)
        bg25 = cm25[0][2] + cm25[1][2]
        mal_tp25 = cm25[1][1]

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
        else:
            ds = boot_s - base_boot
            ci_str = f"[{np.percentile(ds, 2.5):+.3f}, {np.percentile(ds, 97.5):+.3f}]"
            f_str = f"{sum(a > b for a, b in zip(f_scores, base_f))}/5"

        print(
            f"  {name:24s} | Ult={ult['score_100']:.3f} (50:95={ult['mAP50_95']:.4f}, 50={ult['mAP50']:.4f}, Mal={ult['mal_AP50']:.4f}) "
            f"| COCO={s_coco:.3f} {ci_str:18s} | AP85/90={ap85:.4f}/{ap90:.4f} | F1 P/R={ult['macro_P_bestF1']:.3f}/{ult['macro_R_bestF1']:.3f} | MalTP25={mal_tp25} Bg25={bg25} | f+={f_str}"
        )
        summary[name] = {
            "ult": ult,
            "coco_score": s_coco,
            "ap75": ap75,
            "ap85": ap85,
            "ap90": ap90,
            "fold_ult_scores": [round(x, 3) for x in f_scores],
            "cm25": cm25,
            "cmf1": cmf1,
        }

    with open(os.path.join(OUT_DIR, "round5b_ablation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {OUT_DIR}/round5b_ablation_summary.json")


if __name__ == "__main__":
    main()
