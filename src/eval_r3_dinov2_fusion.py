#!/usr/bin/env python3
"""
Round 3 Step 1 final evaluation:
  Evaluate 5-fold DINOv2-ViT-B/14-reg4 Tight (pw=1.0, fixed 25ep EMA) both:
    (1) Standalone vs ConvNeXt-Small Tight
    (2) Zero-parameter equal-weight Stage 2 ensemble: P_cls = 0.5*P_convnext + 0.5*P_dinov2
        fused 50/50 with Stage 1 Cluster-Max Pre-NMS on BOTH:
          - 640 last.pt (No-TTA)
          - 640 last.pt (fliplr 2-View WBF TTA)
  Reports mAP@50, mAP@50:95, mAP@75, mAP@90, MalAP@50/75/90, @0.25 P/R, FP@120,
  per-fold deltas, and exact lesion flip audit!
"""

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, "/home/stu1/research/isicdm/src")
from eval_det import (
    compare_reports,
    compute_iou_matrix,
    evaluate_predictions,
    format_report,
    load_gt_from_splits,
    xywh_norm_to_xyxy_px,
)
from eval_prenms_fusion import fp_at_target_mal_tp, get_ap_75_90, lesion_status_map
from train_stage2_cls import SpecialistClassifier, predict_probs

SPLITS_CSV = "/home/stu1/research/isicdm/splits/splits_5fold.csv"
IMG_DIR = "/home/stu1/research/isicdm/datasetA_train/images"
LBL_DIR = "/home/stu1/research/isicdm/datasetA_train/labels"
TTA_BOX_SCORES = "/home/stu1/research/isicdm/outputs/r3_fliplr_tta/oof_box_scores_tta.json"
TTA_CONVNEXT_PREDS = "/home/stu1/research/isicdm/outputs/r3_fliplr_tta/oof_preds_640_last80_tta_e_cl_prenms.json"
DINO_WEIGHTS_DIR = "/home/stu1/research/isicdm/outputs/s2_dinov2b_tight/weights"
OUT_DIR = "/home/stu1/research/isicdm/outputs/r3_dinov2_fusion"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="vit_base_patch14_reg4_dinov2.lvd142m")
    parser.add_argument("--weights-dir", default=DINO_WEIGHTS_DIR)
    parser.add_argument("--img-size", type=int, default=392)
    parser.add_argument("--label", default="DINOv2-B/14")
    parser.add_argument("--out-dir", default=OUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)
    with open(TTA_BOX_SCORES) as f:
        tta_boxes = json.load(f)
    with open(TTA_CONVNEXT_PREDS) as f:
        preds_tta_convnext = json.load(f)["predictions"]

    img_cache = {}
    fold_imgs = {k: [] for k in range(5)}
    with open(SPLITS_CSV, "r") as f:
        for row in csv.DictReader(f):
            fn = row["filename"]
            fold_imgs[int(row["fold"])].append(fn)
            bgr = cv2.imread(os.path.join(IMG_DIR, fn), cv2.IMREAD_COLOR)
            img_cache[fn] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Score the exact same fliplr-WBF boxes with Fold k second-backbone EMA checkpoint (zero leakage!)
    preds_tta_dino_only = {}
    preds_tta_ens = {}
    ys, ps_det, ps_cn, ps_dn, ps_ens_cls, ps_ens_fuse = [], [], [], [], [], []

    for fold in range(5):
        f_list = fold_imgs[fold]
        box_items = []
        for fn in f_list:
            for b in tta_boxes.get(fn, []):
                box_items.append({"filename": fn, **b})

        ckpt = torch.load(os.path.join(args.weights_dir, f"fold_{fold}_ema.pt"), map_location="cpu", weights_only=False)
        model = SpecialistClassifier(args.backbone, use_pixel_ar=False).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        probs_dn = predict_probs(
            model, box_items, img_cache, "tight", args.img_size, ckpt["ar_mean"], ckpt["ar_std"], device, hflip_tta=True
        )
        del model
        torch.cuda.empty_cache()

        for fn in f_list:
            preds_tta_dino_only[fn] = []
            preds_tta_ens[fn] = []

        per_img_tmp = {fn: [] for fn in f_list}
        for b, p_dn in zip(box_items, probs_dn):
            fn = b["filename"]
            p_dn_f = float(p_dn)
            p_cn_f = float(b["p_mal_cls"])
            p_det_f = float(b["p_det_cl_tta"])
            s_loc = float(b["s_loc"])

            # 1. DINOv2 + Stage 1 50/50
            pf_dn = 0.5 * p_dn_f + 0.5 * p_det_f
            c_dn = 1 if pf_dn >= 0.50 else 0
            preds_tta_dino_only[fn].append({"cls": c_dn, "bbox": b["bbox"], "conf": float(s_loc * (pf_dn if c_dn == 1 else 1.0 - pf_dn))})

            # 2. Equal-weight Stage 2 ensemble (0.5 ConvNeXt + 0.5 DINOv2) fused 50/50 with Stage 1
            p_cls_ens = 0.5 * p_cn_f + 0.5 * p_dn_f
            pf_ens = 0.5 * p_cls_ens + 0.5 * p_det_f
            c_ens = 1 if pf_ens >= 0.50 else 0
            preds_tta_ens[fn].append({"cls": c_ens, "bbox": b["bbox"], "conf": float(s_loc * (pf_ens if c_ens == 1 else 1.0 - pf_ens))})
            per_img_tmp[fn].append((b["bbox"], p_det_f, p_cn_f, p_dn_f, p_cls_ens, pf_ens))

        for fn in f_list:
            rec = gt_records[fn]
            w, h = rec["w"], rec["h"]
            g = rec["gts"][0]
            g_xyxy = xywh_norm_to_xyxy_px(g["bbox"], w, h)
            cands = per_img_tmp[fn]
            if not cands:
                continue
            ious = compute_iou_matrix(np.array([xywh_norm_to_xyxy_px(x[0], w, h) for x in cands]), g_xyxy[None, :])[:, 0]
            bi = int(np.argmax(ious))
            if ious[bi] >= 0.50:
                _, pd, pc, pn, pe, pf = cands[bi]
                ys.append(g["cls"]); ps_det.append(pd); ps_cn.append(pc); ps_dn.append(pn); ps_ens_cls.append(pe); ps_ens_fuse.append(pf)

    print("=== MATCHED-BOX PURE CLASSIFICATION RANKING (on fliplr-WBF boxes) ===")
    for name, arr in [
        ("Stage1 640-last fliplr-TTA det", ps_det),
        ("Stage2 ConvNeXt-S Tight", ps_cn),
        (f"Stage2 {args.label} Tight", ps_dn),
        (f"Stage2 50/50 (ConvNeXt+{args.label})", ps_ens_cls),
        ("Full Fusion (S1 + S2-Ens)", ps_ens_fuse),
    ]:
        print(f"  {name:36s}: ROC-AUC={roc_auc_score(ys, arr):.4f} | PR-AUC={average_precision_score(ys, arr):.4f}")

    ev_cn = evaluate_predictions(gt_records, preds_tta_convnext, op_confs=(0.25, 0.50))
    ev_dn = evaluate_predictions(gt_records, preds_tta_dino_only, op_confs=(0.25, 0.50))
    ev_ens = evaluate_predictions(gt_records, preds_tta_ens, op_confs=(0.25, 0.50))

    print(f"\n================ ROUND 3 STAGE 2 HETEROGENEOUS ENSEMBLE ({args.label}, 640 last.pt + fliplr TTA) ================")
    for name, ev, pr in [
        ("TTA + S1 + ConvNeXt-S", ev_cn, preds_tta_convnext),
        (f"TTA + S1 + {args.label}", ev_dn, preds_tta_dino_only),
        (f"TTA + S1 + (ConvNeXt+{args.label})", ev_ens, preds_tta_ens),
    ]:
        ov = ev["overall"]; m = ov["operating_points"]["0.25"]["malignant"]; cm = ov["operating_points"]["0.25"]["confusion_matrix"]["matrix"]
        d = get_ap_75_90(gt_records, pr)
        fp120, _ = fp_at_target_mal_tp(gt_records, pr, 120)
        fp122, _ = fp_at_target_mal_tp(gt_records, pr, 122)
        print(
            f"  {name:34s} | mAP50={ov['mAP50']:.4f} mAP50:95={ov['mAP50_95']:.4f} mAP75={d['mAP75']:.4f} mAP90={d['mAP90']:.4f} | "
            f"Mal50={ov['malignant_AP50']:.4f} Mal75={d['mal_AP75']:.4f} | "
            f"Mal P={m['precision']:.4f} R={m['recall']:.4f} ({m['tp']}T/{m['fp']}F/{m['fn']}N) | ClsErr={cm[0][1]+cm[1][0]} | FP@120={fp120} FP@122={fp122}"
        )

    print(f"\n--- TTA+S1+(ConvNeXt+{args.label}) vs TTA+S1+ConvNeXt ---")
    print(compare_reports(ev_cn, ev_ens, op_key="0.25"))

    st_cn = lesion_status_map(gt_records, preds_tta_convnext, conf_thr=0.25)
    st_ens = lesion_status_map(gt_records, preds_tta_ens, conf_thr=0.25)
    fixed = [fn for fn in sorted(gt_records) if st_cn[fn][0] != "correct" and st_ens[fn][0] == "correct"]
    broken = [fn for fn in sorted(gt_records) if st_cn[fn][0] == "correct" and st_ens[fn][0] != "correct"]
    print(f"\nFLIP AUDIT (ConvNeXt -> ConvNeXt+{args.label}): FIXED={len(fixed)} {fixed} | BROKEN={len(broken)} {broken}")

    with open(os.path.join(args.out_dir, "oof_preds_tta_ens.json"), "w") as f:
        json.dump({"meta": {"name": f"640_last80_tta_S1_ConvNeXt_{args.label}"}, "predictions": preds_tta_ens}, f, indent=2)
    with open(os.path.join(args.out_dir, "eval_tta_ens.json"), "w") as f:
        json.dump(ev_ens, f, indent=2)


if __name__ == "__main__":
    main()
