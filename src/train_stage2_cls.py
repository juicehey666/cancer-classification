#!/usr/bin/env python3
"""
Strict zero-leakage Stage 2 specialist classifier for ISICDM 2026 Challenge 2.

Zero-leakage rules enforced:
  1. Fixed outer 5-fold split (splits_5fold.csv).
  2. Outer fold k classifier trains ONLY on outer train-fold GT boxes + random coordinate jitter.
  3. No outer-val epoch cherry-picking: fixed epochs with CosineAnnealingLR + EMA weights.
  4. End-to-end whole-image evaluation on outer val-fold k uses ONLY fold k Stage 1
     detector's real predicted boxes (deduplicated via class-agnostic NMS, iou=0.55).
  5. Strict 1-class-per-box output (no dual-class box duplication).

Controlled equal-area context crop modes (all letterbox-padded to square, preserving aspect ratio):
  - tight: left=0.10w, right=0.10w, top=0.10h, bottom=0.10h -> 1.20w x 1.20h (area 1.44x)
  - sym:   left=0.40w, right=0.40w, top=0.40h, bottom=0.40h -> 1.80w x 1.80h (area 3.24x)
  - asym:  left=0.40w, right=0.40w, top=0.15h, bottom=0.65h -> 1.80w x 1.80h (area 3.24x, downward-biased)
"""

import argparse
import copy
import csv
import json
import math
import os
import random
import time

try:
    import albumentations as A
except ImportError:  # Optional: only required for Stage-2 training augmentations, not inference.
    A = None
import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
try:
    from sklearn.metrics import average_precision_score, roc_auc_score
except ImportError:  # Optional: only required for training-time validation metrics, not inference.
    average_precision_score = roc_auc_score = None
from torch.utils.data import DataLoader, Dataset

from eval_det import (
    compare_reports,
    compute_iou_matrix,
    evaluate_predictions,
    format_report,
    load_gt_from_splits,
    xywh_norm_to_xyxy_px,
)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS_CSV = os.path.join(_ROOT, "splits", "splits_5fold.csv")
IMG_DIR = os.path.join(_ROOT, "datasetA_train", "images")
LBL_DIR = os.path.join(_ROOT, "datasetA_train", "labels")
OUT_ROOT = os.path.join(_ROOT, "outputs")

CROP_CONFIGS = {
    "tight": (0.10, 0.10, 0.10, 0.10),  # (left, right, top, bottom) expansion in box units
    "sym":   (0.40, 0.40, 0.40, 0.40),  # 1.80w x 1.80h (area 3.24x)
    "asym":  (0.40, 0.40, 0.15, 0.65),  # 1.80w x 1.80h (area 3.24x, downward-biased)
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def extract_letterbox_crop(img_rgb, bbox_xywh_norm, crop_mode, out_size=384, jitter_rng=None):
    """
    Extract expanded context crop with zero-padding for out-of-bounds regions
    (preserving exact relative vertical position of nodule in asym vs sym),
    then symmetrically letterbox-pad to square and resize to (out_size, out_size).
    """
    h_img, w_img = img_rgb.shape[:2]
    xc, yc, bw, bh = bbox_xywh_norm
    cx, cy = xc * w_img, yc * h_img
    bw_px, bh_px = max(4.0, bw * w_img), max(4.0, bh * h_img)

    if jitter_rng is not None:
        # Random box jitter simulating realistic Stage 1 localization variance
        cx += jitter_rng.uniform(-0.08, 0.08) * bw_px
        cy += jitter_rng.uniform(-0.08, 0.08) * bh_px
        bw_px = max(4.0, bw_px * jitter_rng.uniform(0.90, 1.10))
        bh_px = max(4.0, bh_px * jitter_rng.uniform(0.90, 1.10))

    el, er, et, eb = CROP_CONFIGS[crop_mode]
    x1 = int(round(cx - (0.5 + el) * bw_px))
    x2 = int(round(cx + (0.5 + er) * bw_px))
    y1 = int(round(cy - (0.5 + et) * bh_px))
    y2 = int(round(cy + (0.5 + eb) * bh_px))

    cw, ch = max(4, x2 - x1), max(4, y2 - y1)
    canvas = np.zeros((ch, cw, 3), dtype=np.uint8)

    src_x1 = max(0, x1)
    src_y1 = max(0, y1)
    src_x2 = min(w_img, x2)
    src_y2 = min(h_img, y2)

    if src_x2 > src_x1 and src_y2 > src_y1:
        dst_x1 = src_x1 - x1
        dst_y1 = src_y1 - y1
        canvas[dst_y1 : dst_y1 + (src_y2 - src_y1), dst_x1 : dst_x1 + (src_x2 - src_x1)] = img_rgb[
            src_y1:src_y2, src_x1:src_x2
        ]

    # Symmetrically letterbox-pad to square (zero aspect ratio distortion)
    side = max(ch, cw)
    sq = np.zeros((side, side, 3), dtype=np.uint8)
    py = (side - ch) // 2
    px = (side - cw) // 2
    sq[py : py + ch, px : px + cw] = canvas

    interp = cv2.INTER_AREA if side > out_size else cv2.INTER_CUBIC
    resized = cv2.resize(sq, (out_size, out_size), interpolation=interp)
    pixel_ar = bw_px / max(bh_px, 1e-6)
    return resized, math.log(max(pixel_ar, 1e-4))


class NoduleCropDataset(Dataset):
    def __init__(self, items, img_cache, crop_mode, img_size, is_train=True, ar_mean=0.0, ar_std=1.0, seed=42):
        self.items = items
        self.img_cache = img_cache
        self.crop_mode = crop_mode
        self.img_size = img_size
        self.is_train = is_train
        self.ar_mean = ar_mean
        self.ar_std = max(ar_std, 1e-6)
        self.rng = random.Random(seed)

        if is_train:
            # Ultrasound physics-preserving augmentations:
            # STRICTLY NO VerticalFlip, NO Rotate90
            self.tf = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.Affine(
                    scale=(0.92, 1.08),
                    translate_percent=(-0.04, 0.04),
                    rotate=(-8, 8),
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=0,
                    p=0.6,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.18, contrast_limit=0.18, p=0.6),
                A.RandomGamma(gamma_limit=(85, 115), p=0.35),
                A.ToGray(p=0.45),  # Suppress vendor LUT tint shortcuts (Mindray brown / Siemens blue)
                A.GaussNoise(std_range=(0.01, 0.04), p=0.3),
                A.CoarseDropout(
                    num_holes_range=(1, 2),
                    hole_height_range=(int(0.04 * img_size), int(0.10 * img_size)),
                    hole_width_range=(int(0.04 * img_size), int(0.10 * img_size)),
                    fill=0,
                    p=0.3,  # Reduce caliper shortcut reliance
                ),
            ])
        else:
            self.tf = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        img_rgb = self.img_cache[it["filename"]]
        jitter = self.rng if self.is_train else None
        crop, log_ar = extract_letterbox_crop(img_rgb, it["bbox"], self.crop_mode, self.img_size, jitter_rng=jitter)
        if self.tf is not None:
            crop = self.tf(image=crop)["image"]
        x = (crop.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = np.transpose(x, (2, 0, 1))
        ar_norm = (log_ar - self.ar_mean) / self.ar_std
        return (
            torch.from_numpy(x),
            torch.tensor([ar_norm], dtype=torch.float32),
            torch.tensor(float(it.get("label", 0)), dtype=torch.float32),
            idx,
        )


class SpecialistClassifier(nn.Module):
    def __init__(self, backbone_name, use_pixel_ar=False, drop_rate=0.25, pretrained=True):
        super().__init__()
        kwargs = dict(pretrained=pretrained, num_classes=0, drop_path_rate=0.2)
        if "vit" in backbone_name or "eva" in backbone_name or "dinov2" in backbone_name:
            kwargs["dynamic_img_size"] = True
        self.backbone = timm.create_model(backbone_name, **kwargs)
        feat_dim = self.backbone.num_features
        self.use_pixel_ar = use_pixel_ar
        in_dim = feat_dim + (1 if use_pixel_ar else 0)
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(drop_rate),
            nn.Linear(in_dim, 1),
        )

    def forward(self, x, ar_feat):
        feat = self.backbone(x)
        if self.use_pixel_ar:
            feat = torch.cat([feat, ar_feat], dim=1)
        return self.head(feat).squeeze(1)


class ModelEMA:
    def __init__(self, model, decay=0.985):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def deduplicate_stage1_boxes(preds_list, w, h, iou_thr=0.55):
    """
    Class-agnostic NMS merging overlapping Stage 1 boxes on the same nodule.
    If opposite-class boxes overlap (IoU >= iou_thr), localization objectness is
    s_loc = min(1.0, max_conf_cls0 + max_conf_cls1) (mutually exclusive union).
    """
    ps = sorted(preds_list, key=lambda x: -x["conf"])
    clusters = []
    for p in ps:
        box = xywh_norm_to_xyxy_px(p["bbox"], w, h)
        placed = False
        for cl in clusters:
            iou = compute_iou_matrix(box[None, :], cl["xyxy"][None, :])[0, 0]
            if iou >= iou_thr:
                cl["members"].append(p)
                placed = True
                break
        if not placed:
            clusters.append({"rep": p, "xyxy": box, "members": [p]})

    out = []
    for cl in clusters:
        c0 = max((m["conf"] for m in cl["members"] if m["cls"] == 0), default=0.0)
        c1 = max((m["conf"] for m in cl["members"] if m["cls"] == 1), default=0.0)
        s_loc = min(1.0, c0 + c1)
        rep = cl["rep"]
        out.append({
            "bbox": rep["bbox"],
            "s_loc": float(s_loc),
            "det_cls": int(rep["cls"]),
            "det_conf": float(rep["conf"]),
            "det_c0": float(c0),
            "det_c1": float(c1),
        })
    return out


def predict_probs(model, items, img_cache, crop_mode, img_size, ar_mean, ar_std, device, batch_size=32, hflip_tta=True):
    ds = NoduleCropDataset(items, img_cache, crop_mode, img_size, is_train=False, ar_mean=ar_mean, ar_std=ar_std)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    probs = np.zeros(len(items), dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for x, ar, _, idxs in dl:
            x = x.to(device, non_blocking=True)
            ar = ar.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                logits = model(x, ar)
                p = torch.sigmoid(logits)
                if hflip_tta:
                    logits_f = model(torch.flip(x, dims=[3]), ar)
                    p = 0.5 * (p + torch.sigmoid(logits_f))
            probs[idxs.numpy()] = p.cpu().numpy()
    return probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--stage1-dir", default=os.path.join(_ROOT, "outputs", "yolo11m_640_v1"))
    parser.add_argument("--backbone", default="convnext_small.fb_in22k_ft_in1k_384")
    parser.add_argument("--crop-mode", choices=["tight", "sym", "asym"], required=True)
    parser.add_argument("--use-pixel-ar", action="store_true")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-backbone", type=float, default=5e-5)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--pos-weight-mode", choices=["none", "sqrt"], default="none",
                        help="none: pos_weight=1.0; sqrt: pre-fixed sqrt(N_ben_tr / N_mal_tr) per outer train fold")
    parser.add_argument("--nms-iou", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hflip-tta", action="store_true", default=True)
    args = parser.parse_args()

    run_dir = os.path.join(OUT_ROOT, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Preload all 637 RGB images into RAM (~1 GB total -> zero disk I/O bottleneck)
    t_load = time.time()
    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)
    img_cache = {}
    with open(SPLITS_CSV, "r") as f:
        split_rows = list(csv.DictReader(f))
    for r in split_rows:
        fn = r["filename"]
        bgr = cv2.imread(os.path.join(IMG_DIR, fn), cv2.IMREAD_COLOR)
        img_cache[fn] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    print(f"Loaded {len(img_cache)} RGB images into RAM in {time.time()-t_load:.1f}s")

    fold_metrics = {}
    for fold in args.folds:
        print(f"\n==================== STAGE 2 FOLD {fold} ({args.run_name} | crop={args.crop_mode} | ar={args.use_pixel_ar}) ====================")
        seed_everything(args.seed + fold)

        # Outer train fold ONLY: GT boxes
        tr_items = []
        va_gt_items = []
        tr_log_ars = []
        for r in split_rows:
            fn = r["filename"]
            g = gt_records[fn]["gts"][0]
            w, h = gt_records[fn]["w"], gt_records[fn]["h"]
            lar = math.log(max((g["bbox"][2] * w) / max(g["bbox"][3] * h, 1e-6), 1e-4))
            item = {"filename": fn, "bbox": g["bbox"], "label": g["cls"]}
            if int(r["fold"]) == fold:
                va_gt_items.append(item)
            else:
                tr_items.append(item)
                tr_log_ars.append(lar)

        ar_mean = float(np.mean(tr_log_ars))
        ar_std = float(np.std(tr_log_ars)) + 1e-6

        tr_ds = NoduleCropDataset(
            tr_items, img_cache, args.crop_mode, args.img_size, is_train=True, ar_mean=ar_mean, ar_std=ar_std, seed=args.seed + fold
        )
        tr_dl = DataLoader(
            tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True
        )

        model = SpecialistClassifier(args.backbone, use_pixel_ar=args.use_pixel_ar).to(device)
        ema = ModelEMA(model, decay=0.98)

        optimizer = torch.optim.AdamW(
            [
                {"params": model.backbone.parameters(), "lr": args.lr_backbone},
                {"params": model.head.parameters(), "lr": args.lr_head},
            ],
            weight_decay=args.weight_decay,
        )
        total_steps = args.epochs * len(tr_dl)
        warmup_steps = 2 * len(tr_dl)

        def lr_lambda(step):
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = torch.amp.GradScaler("cuda")
        n_pos_tr = sum(1 for it in tr_items if it["label"] == 1)
        n_neg_tr = len(tr_items) - n_pos_tr
        pw_val = math.sqrt(n_neg_tr / max(n_pos_tr, 1)) if args.pos_weight_mode == "sqrt" else 1.0
        print(f"  [Train fold {fold}] n_ben={n_neg_tr}, n_mal={n_pos_tr}, pos_weight={pw_val:.4f} (mode={args.pos_weight_mode})")
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw_val], dtype=torch.float32, device=device))

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        step = 0
        for ep in range(1, args.epochs + 1):
            model.train()
            loss_sum = 0.0
            for x, ar, y, _ in tr_dl:
                x = x.to(device, non_blocking=True)
                ar = ar.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                if args.label_smoothing > 0:
                    y_smooth = y * (1.0 - args.label_smoothing) + 0.5 * args.label_smoothing
                else:
                    y_smooth = y
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    logits = model(x, ar)
                    loss = bce(logits, y_smooth)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                ema.update(model)
                loss_sum += float(loss.item())
                step += 1

            if ep in (1, 10, 20, args.epochs):
                print(f"  Epoch {ep:2d}/{args.epochs} | train_loss={loss_sum/len(tr_dl):.4f} | elapsed={time.time()-t0:.1f}s")

        train_dt = time.time() - t0
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

        # Save fixed final EMA checkpoint (ZERO outer-val epoch cherry-picking!)
        ckpt_dir = os.path.join(run_dir, "weights")
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_p = os.path.join(ckpt_dir, f"fold_{fold}_ema.pt")
        torch.save({"state_dict": ema.ema.state_dict(), "ar_mean": ar_mean, "ar_std": ar_std, "args": vars(args)}, ckpt_p)

        # Diagnostic crop-level AUC on outer-val GT boxes (not used for model selection)
        va_gt_probs = predict_probs(
            ema.ema, va_gt_items, img_cache, args.crop_mode, args.img_size, ar_mean, ar_std, device, hflip_tta=args.hflip_tta
        )
        va_gt_y = np.array([it["label"] for it in va_gt_items])
        gt_auc = float(roc_auc_score(va_gt_y, va_gt_probs))
        gt_ap = float(average_precision_score(va_gt_y, va_gt_probs))

        # REAL END-TO-END INFERENCE on outer fold k Stage 1 detector predicted boxes!
        t_val = time.time()
        with open(os.path.join(args.stage1_dir, f"preds_fold_{fold}.json"), "r") as f:
            s1_fold = json.load(f)["predictions"]

        box_items = []
        for fn in sorted(s1_fold.keys()):
            rec = gt_records[fn]
            dedup = deduplicate_stage1_boxes(s1_fold[fn], rec["w"], rec["h"], iou_thr=args.nms_iou)
            for b in dedup:
                box_items.append({"filename": fn, **b})

        box_probs = predict_probs(
            ema.ema, box_items, img_cache, args.crop_mode, args.img_size, ar_mean, ar_std, device, hflip_tta=args.hflip_tta
        )
        val_dt = time.time() - t_val

        # Assemble strict 1-class-per-box predictions & save detailed box scores
        fold_preds_1cls = {fn: [] for fn in sorted(s1_fold.keys())}
        fold_box_scores = {fn: [] for fn in sorted(s1_fold.keys())}
        for b, p_mal in zip(box_items, box_probs):
            fn = b["filename"]
            p_mal_f = float(p_mal)
            cls_pred = 1 if p_mal_f >= 0.5 else 0
            cls_prob = p_mal_f if cls_pred == 1 else (1.0 - p_mal_f)
            conf_final = float(b["s_loc"] * cls_prob)
            fold_preds_1cls[fn].append({
                "cls": cls_pred,
                "bbox": b["bbox"],
                "conf": conf_final,
            })
            fold_box_scores[fn].append({
                "bbox": b["bbox"],
                "s_loc": b["s_loc"],
                "p_mal_cls": p_mal_f,
                "det_cls": b["det_cls"],
                "det_conf": b["det_conf"],
                "det_c0": b["det_c0"],
                "det_c1": b["det_c1"],
            })

        with open(os.path.join(run_dir, f"preds_fold_{fold}.json"), "w") as f:
            json.dump({"meta": {"run_name": args.run_name, "fold": fold, "crop_mode": args.crop_mode}, "predictions": fold_preds_1cls}, f, indent=2)
        with open(os.path.join(run_dir, f"box_scores_fold_{fold}.json"), "w") as f:
            json.dump(fold_box_scores, f, indent=2)

        sub_gt = {fn: gt_records[fn] for fn in sorted(s1_fold.keys())}
        f_eval = evaluate_predictions(sub_gt, fold_preds_1cls, op_confs=(0.25, 0.50), max_det=100, ap_min_conf=0.001)
        print(
            f"[Fold {fold}] train={train_dt:.1f}s, val={val_dt:.2f}s, peak_vram={peak_vram_mb:.1f} MiB | "
            f"GT-crop AUC={gt_auc:.4f}, AP={gt_ap:.4f} | "
            f"E2E mAP50={f_eval['overall']['mAP50']:.4f}, mAP50:95={f_eval['overall']['mAP50_95']:.4f}, "
            f"MalAP50={f_eval['overall']['malignant_AP50']:.4f}"
        )

        fold_metrics[str(fold)] = {
            "train_time_sec": round(train_dt, 2),
            "val_time_sec": round(val_dt, 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "gt_crop_auc": round(gt_auc, 4),
            "gt_crop_ap": round(gt_ap, 4),
            "e2e_mAP50": round(f_eval["overall"]["mAP50"], 4),
            "e2e_mAP50_95": round(f_eval["overall"]["mAP50_95"], 4),
            "e2e_mal_AP50": round(f_eval["overall"]["malignant_AP50"], 4),
        }

        del model, ema, optimizer, scaler
        torch.cuda.empty_cache()

    # Merge all 5 folds if available
    merged_preds = {}
    merged_scores = {}
    avail = []
    for k in range(5):
        p = os.path.join(run_dir, f"preds_fold_{k}.json")
        if os.path.isfile(p):
            with open(p) as f:
                merged_preds.update(json.load(f)["predictions"])
            with open(os.path.join(run_dir, f"box_scores_fold_{k}.json")) as f:
                merged_scores.update(json.load(f))
            avail.append(k)

    with open(os.path.join(run_dir, "oof_preds.json"), "w") as f:
        json.dump({"meta": {"run_name": args.run_name, "folds_included": avail, "args": vars(args)}, "predictions": merged_preds}, f, indent=2)
    with open(os.path.join(run_dir, "oof_box_scores.json"), "w") as f:
        json.dump(merged_scores, f, indent=2)
    with open(os.path.join(run_dir, "run_meta.json"), "w") as f:
        json.dump({"run_name": args.run_name, "folds_included": avail, "fold_metrics": fold_metrics, "args": vars(args)}, f, indent=2)

    if len(avail) == 5:
        print(f"\n==================== FULL 5-FOLD E2E OOF ({args.run_name}) ====================")
        full_eval = evaluate_predictions(gt_records, merged_preds, op_confs=(0.25, 0.50), max_det=100, ap_min_conf=0.001)
        print(format_report(full_eval, op_key="0.25"))
        with open(os.path.join(run_dir, "oof_eval.json"), "w") as f:
            json.dump(full_eval, f, indent=2)

        # Apples-to-apples comparison against YOLO11m + AgNMS (strict 1-class-per-box) AND Raw YOLO
        agnms_p = os.path.join(args.stage1_dir, "oof_preds_agnms055.json")
        if os.path.isfile(agnms_p):
            with open(agnms_p) as f:
                b_agnms = evaluate_predictions(gt_records, json.load(f)["predictions"], op_confs=(0.25, 0.50), max_det=100, ap_min_conf=0.001)
            print("\n--- VS APPLES-TO-APPLES CONTROL: YOLO11m + AgNMS (1-class-per-box) ---")
            print(compare_reports(b_agnms, full_eval, op_key="0.25"))

        raw_p = os.path.join(args.stage1_dir, "oof_preds.json")
        if os.path.isfile(raw_p):
            with open(raw_p) as f:
                b_raw = evaluate_predictions(gt_records, json.load(f)["predictions"], op_confs=(0.25, 0.50), max_det=100, ap_min_conf=0.001)
            print("\n--- VS RAW YOLO11m-640 BASELINE (multi-box class-aware NMS) ---")
            print(compare_reports(b_raw, full_eval, op_key="0.25"))


if __name__ == "__main__":
    main()
