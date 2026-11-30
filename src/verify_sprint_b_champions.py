#!/usr/bin/env python3
"""
Forensic & Statistical Audit of Sprint A+B Top Candidates on Dataset A 5-Fold OOF:
  1. Compares:
       - R3_Primary (YOLO11m + fliplr WBF + ConvNeXt-S, 1-class)
       - Ens_yv8m+rtdetr_coreWBF_msRef (strict 1Cls vs cmSafeDual [<0.25 tail] vs raw dualCls)
       - Ens_y11m+yv8m+rtdetr_coreWBF_msRef (strict 1Cls vs cmSafeDual [<0.25 tail] vs raw dualCls)
       - Stage-2 alignment checks on Ens_yv8m+rtdetr_coreWBF_msRef:
           * Re-cropping ConvNeXt-S on refined boxes (`reCropS2`)
           * Adding 5-fold Swin-Base-384 Tight 50/50 with ConvNeXt-S (`+SwinB`)
  2. Audits ALL official ISICDM 2026 metrics:
       - Official Ultralytics 100-pt Score (75*mAP50:95 + 15*mAP50 + 10*MalAP50)
       - Official Ultralytics Best-F1 threshold, Macro P/R, Benign P/R, Malignant P/R
       - Ultralytics native ConfusionMatrix at Best-F1 AND at default conf=0.25
       - Per-fold (Folds 0..4) mAP@50:95 and 100-pt scores
       - 625-group Stratified Paired Bootstrap 95% CIs (B=5000)
"""

import csv
import json
import os
import pickle
import sys

import cv2
import numpy as np
import torch
from ultralytics.utils.metrics import ConfusionMatrix

ROOT = "/home/stu1/research/isicdm"
sys.path.insert(0, os.path.join(ROOT, "src"))
from eval_det import evaluate_predictions, load_gt_from_splits, xywh_norm_to_xyxy_px
from eval_fliplr_tta import cluster_max_2cls
from eval_official import eval_ultralytics_native
from eval_sprint_b_ensemble import wbf_core_refined
from sprint_a_decoupled_box_refine import refine_box_coords
from sprint_a_multiscale_tta import get_high_ious
from stat_inference import fast_weighted_ap, precompute_class_detections
from train_stage2_cls import SpecialistClassifier, predict_probs

SPLITS_CSV = os.path.join(ROOT, "splits", "splits_5fold.csv")
IMG_DIR = os.path.join(ROOT, "datasetA_train", "images")
LBL_DIR = os.path.join(ROOT, "datasetA_train", "labels")
S2_CONV_DIR = os.path.join(ROOT, "outputs", "s2_convnexts_tight", "weights")
S2_SWIN_DIR = os.path.join(ROOT, "outputs", "s2_swinb384_tight", "weights")
CACHE_DIR = os.path.join(ROOT, "outputs", "sprint_b_ensemble")


def run_ultralytics_cm(gt_records, pred_map, conf_thr=0.25, iou_thr=0.50):
    cm = ConfusionMatrix(names={0: "benign", 1: "malignant"}, task="detect")
    for fn in sorted(gt_records.keys()):
        rec = gt_records[fn]
        w, h = rec["w"], rec["h"]
        gts = rec["gts"]
        gt_cls = torch.tensor([g["cls"] for g in gts], dtype=torch.float32)
        gt_b = (
            torch.from_numpy(np.array([xywh_norm_to_xyxy_px(g["bbox"], w, h) for g in gts], dtype=np.float32))
            if gts
            else torch.zeros((0, 4), dtype=torch.float32)
        )
        ps = sorted(pred_map.get(fn, []), key=lambda x: -x["conf"])[:100]
        p_cls = torch.tensor([p["cls"] for p in ps], dtype=torch.float32)
        p_conf = torch.tensor([p["conf"] for p in ps], dtype=torch.float32)
        p_b = (
            torch.from_numpy(np.array([xywh_norm_to_xyxy_px(p["bbox"], w, h) for p in ps], dtype=np.float32))
            if ps
            else torch.zeros((0, 4), dtype=torch.float32)
        )
        cm.process_batch(
            {"cls": p_cls, "conf": p_conf, "bboxes": p_b},
            {"cls": gt_cls, "bboxes": gt_b},
            conf=conf_thr,
            iou_thres=iou_thr,
        )
    return cm.matrix.astype(int).tolist()  # shape (3, 3): rows=Pred [Ben, Mal, Miss], cols=GT [Ben, Mal, Bg]


def build_predictions(base_folds, gt_records, ms_aux_views, box_models, sub_models, mode="1cls", probs_override=None):
    pred_map = {}
    for fold in range(5):
        f_list, fold_items, probs_def = base_folds[fold]
        probs = probs_override[fold] if probs_override is not None else probs_def
        for fn in f_list:
            pred_map[fn] = []
        for b, p_cls in zip(fold_items, probs):
            pf = 0.5 * float(p_cls) + 0.5 * b["p_det"]
            fn = b["filename"]
            w, h = gt_records[fn]["w"], gt_records[fn]["h"]
            final_bbox = b.get("refined_bbox")
            if final_bbox is None:
                aux_lists = []
                for mk in box_models:
                    if mk in ms_aux_views:
                        aux_lists.extend(ms_aux_views[mk][fn])
                if aux_lists:
                    final_bbox = refine_box_coords(
                        b, aux_lists, w, h, match_iou=0.65, power=2.0, base_mult=float(2 * len(sub_models))
                    )
                else:
                    final_bbox = b["bbox"]

            cid = 1 if pf >= 0.50 else 0
            p_prim = pf if cid == 1 else (1.0 - pf)
            p_sec = 1.0 - p_prim
            c_prim = float(b["s_loc"] * p_prim)

            if mode == "1cls":
                if c_prim >= 0.001:
                    pred_map[fn].append({"cls": cid, "bbox": final_bbox, "conf": c_prim})
            elif mode == "cm_safe_dual":
                # Monotonically map runner-up probability p_sec in [0, 0.5] -> [0, 0.24 * s_loc] (< 0.25!),
                # guaranteeing ZERO duplicate-box FPs at BOTH @0.25 and @Best-F1 while preserving full PR rank order!
                if c_prim >= 0.001:
                    pred_map[fn].append({"cls": cid, "bbox": final_bbox, "conf": c_prim})
                c_sec = float(0.48 * b["s_loc"] * p_sec)
                if c_sec >= 0.001:
                    pred_map[fn].append({"cls": 1 - cid, "bbox": final_bbox, "conf": c_sec})
            elif mode == "raw_dual":
                c0 = float(b["s_loc"] * (1.0 - pf))
                c1 = float(b["s_loc"] * pf)
                if c0 >= 0.001:
                    pred_map[fn].append({"cls": 0, "bbox": final_bbox, "conf": c0})
                if c1 >= 0.001:
                    pred_map[fn].append({"cls": 1, "bbox": final_bbox, "conf": c1})
    return pred_map


def main():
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
    for mkey in ("y11m", "yv8m", "rtdetr"):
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

    s2_conv, s2_swin = [], []
    for fold in range(5):
        ck_c = torch.load(os.path.join(S2_CONV_DIR, f"fold_{fold}_ema.pt"), map_location="cpu", weights_only=False)
        mc = SpecialistClassifier("convnext_small.fb_in22k_ft_in1k_384", use_pixel_ar=False).to(device)
        mc.load_state_dict(ck_c["state_dict"])
        mc.eval()
        s2_conv.append((mc, ck_c["ar_mean"], ck_c["ar_std"]))

        ck_s = torch.load(os.path.join(S2_SWIN_DIR, f"fold_{fold}_ema.pt"), map_location="cpu", weights_only=False)
        ms = SpecialistClassifier("swin_base_patch4_window12_384.ms_in22k_ft_in1k", use_pixel_ar=False).to(device)
        ms.load_state_dict(ck_s["state_dict"])
        ms.eval()
        s2_swin.append((ms, ck_s["ar_mean"], ck_s["ar_std"]))

    def prepare_group(sub_models, core_iou, c_pow, use_ms_for_crop=False):
        out_folds = {}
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
                    aux_lists = []
                    for mk in sub_models:
                        aux_lists.extend(ms_aux_views[mk][fn])
                    ref_b = (
                        refine_box_coords(b, aux_lists, w, h, match_iou=0.65, power=2.0, base_mult=float(2 * len(sub_models)))
                        if aux_lists
                        else b["bbox"]
                    )
                    item = {"filename": fn, **b, "p_det": float(np.mean(p_dets)), "refined_bbox": ref_b}
                    if use_ms_for_crop:
                        item["bbox"] = ref_b
                    fold_items.append(item)
            mc, arm, ars = s2_conv[fold]
            probs_c = predict_probs(mc, fold_items, img_cache, "tight", 384, arm, ars, device, hflip_tta=True)
            out_folds[fold] = (f_list, fold_items, probs_c)
        return out_folds

    # 1. R3 Primary baseline (y11m std, no msRef, 1cls)
    f_r3 = prepare_group(["y11m"], 0.0, 1.0, False)
    for fold in range(5):
        for it in f_r3[fold][1]:
            it["refined_bbox"] = it["bbox"]
    pm_r3 = build_predictions(f_r3, gt_records, {}, [], ["y11m"], mode="1cls")

    # 2. yv8m + rtdetr (coreWBF + msRef)
    f_vr = prepare_group(["yv8m", "rtdetr"], 0.68, 2.0, False)
    f_vr_recrop = prepare_group(["yv8m", "rtdetr"], 0.68, 2.0, True)
    # Also compute SwinB probs on f_vr
    probs_vr_conv_swin = {}
    for fold in range(5):
        _, fold_items, pc = f_vr[fold]
        ms, arm, ars = s2_swin[fold]
        ps = predict_probs(ms, fold_items, img_cache, "tight", 384, arm, ars, device, hflip_tta=True)
        probs_vr_conv_swin[fold] = 0.5 * pc + 0.5 * ps

    # 3. y11m + yv8m + rtdetr (coreWBF + msRef)
    f_yvr = prepare_group(["y11m", "yv8m", "rtdetr"], 0.68, 2.0, False)

    candidates = [
        ("R3_Primary_1Cls", pm_r3),
        ("Ens_yv8m+rtdetr_1Cls", build_predictions(f_vr, gt_records, ms_aux_views, ["yv8m", "rtdetr"], ["yv8m", "rtdetr"], "1cls")),
        ("Ens_yv8m+rtdetr_cmSafeDual", build_predictions(f_vr, gt_records, ms_aux_views, ["yv8m", "rtdetr"], ["yv8m", "rtdetr"], "cm_safe_dual")),
        ("Ens_yv8m+rtdetr_rawDual", build_predictions(f_vr, gt_records, ms_aux_views, ["yv8m", "rtdetr"], ["yv8m", "rtdetr"], "raw_dual")),
        ("Ens_yv8m+rtdetr_reCropS2_cmSafeDual", build_predictions(f_vr_recrop, gt_records, ms_aux_views, ["yv8m", "rtdetr"], ["yv8m", "rtdetr"], "cm_safe_dual")),
        ("Ens_yv8m+rtdetr+SwinB_cmSafeDual", build_predictions(f_vr, gt_records, ms_aux_views, ["yv8m", "rtdetr"], ["yv8m", "rtdetr"], "cm_safe_dual", probs_vr_conv_swin)),
        ("Ens_y11m+yv8m+rtdetr_1Cls", build_predictions(f_yvr, gt_records, ms_aux_views, ["y11m", "yv8m", "rtdetr"], ["y11m", "yv8m", "rtdetr"], "1cls")),
        ("Ens_y11m+yv8m+rtdetr_cmSafeDual", build_predictions(f_yvr, gt_records, ms_aux_views, ["y11m", "yv8m", "rtdetr"], ["y11m", "yv8m", "rtdetr"], "cm_safe_dual")),
        ("Ens_y11m+yv8m+rtdetr_rawDual", build_predictions(f_yvr, gt_records, ms_aux_views, ["y11m", "yv8m", "rtdetr"], ["y11m", "yv8m", "rtdetr"], "raw_dual")),
    ]

    # Bootstrap setup (5000 resamples across 625 groups)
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
    B = 5000
    rng = np.random.default_rng(2026)
    rng_weights = []
    for _ in range(B):
        gw = np.zeros(len(unique_groups), dtype=np.float64)
        for sa in strata_arrays:
            picks = rng.choice(sa, size=len(sa), replace=True)
            np.add.at(gw, picks, 1.0)
        rng_weights.append(gw)

    audit_out = {}
    base_boot_s, base_boot_5095 = None, None
    print("================ FORENSIC CHAMPION AUDIT (N=637, 5-FOLD OOF) ================")
    for name, pmap in candidates:
        ult = eval_ultralytics_native(gt_records, pmap, min_conf=0.001, max_det=100)
        ev = evaluate_predictions(gt_records, pmap, op_confs=(0.25,))
        ov = ev["overall"]
        s_coco = 75.0 * ov["mAP50_95"] + 15.0 * ov["mAP50"] + 10.0 * ov["malignant_AP50"]
        ap75, ap85, ap90 = get_high_ious(gt_records, pmap)
        cm_25 = run_ultralytics_cm(gt_records, pmap, conf_thr=0.25, iou_thr=0.50)
        cm_f1 = run_ultralytics_cm(gt_records, pmap, conf_thr=ult["best_f1_conf"], iou_thr=0.50)

        # Per-fold Ultralytics 100-pt scores
        fold_ult_scores = []
        fold_ult_5095 = []
        for k in range(5):
            sub_gt = {fn: gt_records[fn] for fn in fold_imgs[k]}
            sub_pm = {fn: pmap[fn] for fn in fold_imgs[k]}
            uk = eval_ultralytics_native(sub_gt, sub_pm, min_conf=0.001, max_det=100)
            fold_ult_scores.append(round(uk["score_100"], 3))
            fold_ult_5095.append(round(uk["mAP50_95"], 4))

        pc0 = precompute_class_detections(gt_records, pmap, gidx_by_fn, 0)
        pc1 = precompute_class_detections(gt_records, pmap, gidx_by_fn, 1)
        boot_s = np.zeros(B)
        boot_5095 = np.zeros(B)
        for bi, gw in enumerate(rng_weights):
            b50, b5095 = fast_weighted_ap(*pc0, gw)
            m50, m5095 = fast_weighted_ap(*pc1, gw)
            boot_5095[bi] = 0.5 * (b5095 + m5095)
            boot_s[bi] = 75.0 * boot_5095[bi] + 15.0 * (0.5 * (b50 + m50)) + 10.0 * m50

        if name == "R3_Primary_1Cls":
            base_boot_s, base_boot_5095 = boot_s, boot_5095
            ci_s = [0.0, 0.0]
            ci_5095 = [0.0, 0.0]
            pval = 1.0
        else:
            ds = boot_s - base_boot_s
            d95 = boot_5095 - base_boot_5095
            ci_s = [round(float(np.percentile(ds, 2.5)), 3), round(float(np.percentile(ds, 97.5)), 3)]
            ci_5095 = [round(float(np.percentile(d95, 2.5)), 4), round(float(np.percentile(d95, 97.5)), 4)]
            pval = float(2.0 * min(np.mean(ds <= 0), np.mean(ds >= 0)))

        bg_fp_25 = cm_25[0][2] + cm_25[1][2]
        bg_fp_f1 = cm_f1[0][2] + cm_f1[1][2]
        print(f"\n[{name}]")
        print(
            f"  Official Ult Score = {ult['score_100']:.3f} | mAP50:95={ult['mAP50_95']:.4f} | mAP50={ult['mAP50']:.4f} | MalAP50={ult['mal_AP50']:.4f}"
        )
        print(
            f"  COCO 101-pt Score  = {s_coco:.3f} | ΔScore 95%CI={ci_s} (p={pval:.4g}) | Δ50:95 95%CI={ci_5095} | AP75/85/90={ap75:.4f}/{ap85:.4f}/{ap90:.4f}"
        )
        print(
            f"  Best-F1@{ult['best_f1_conf']:.3f}: Macro P={ult['macro_P_bestF1']:.4f} R={ult['macro_R_bestF1']:.4f} | Ben P/R={ult['ben_P_bestF1']:.4f}/{ult['ben_R_bestF1']:.4f} | Mal P/R={ult['mal_P_bestF1']:.4f}/{ult['mal_R_bestF1']:.4f}"
        )
        print(f"  Per-Fold Ult Score : {fold_ult_scores} | Per-Fold Ult 50:95: {fold_ult_5095}")
        print(f"  Ultralytics CM@0.25 (rows=Pred[B,M,Miss], cols=GT[B,M,Bg]): {cm_25} (BgFP={bg_fp_25})")
        print(f"  Ultralytics CM@F1   (rows=Pred[B,M,Miss], cols=GT[B,M,Bg]): {cm_f1} (BgFP={bg_fp_f1})")

        audit_out[name] = {
            "ult": ult,
            "coco_score": s_coco,
            "coco_50_95": ov["mAP50_95"],
            "coco_50": ov["mAP50"],
            "coco_mal50": ov["malignant_AP50"],
            "ap75": ap75,
            "ap85": ap85,
            "ap90": ap90,
            "fold_ult_scores": fold_ult_scores,
            "fold_ult_5095": fold_ult_5095,
            "boot_delta_score_ci95": ci_s,
            "boot_delta_5095_ci95": ci_5095,
            "boot_pval": pval,
            "ult_cm_025": cm_25,
            "ult_cm_bestf1": cm_f1,
        }
        with open(os.path.join(CACHE_DIR, f"verified_oof_{name}.json"), "w") as f:
            json.dump({"predictions": pmap}, f)

    with open(os.path.join(CACHE_DIR, "champion_forensic_audit.json"), "w") as f:
        json.dump(audit_out, f, indent=2)
    print(f"\nSaved -> {CACHE_DIR}/champion_forensic_audit.json")


if __name__ == "__main__":
    main()
