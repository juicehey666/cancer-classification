#!/usr/bin/env python3
"""
Train and run out-of-fold inference for 2-Class YOLO on fixed leak-free 5-fold splits.
Logs exact wall-clock timing, peak VRAM, checkpoint SHA256, and exports raw predictions
for transparent evaluation & malignant 3-way error decomposition via eval_det.py.
"""

import argparse
import csv
import hashlib
import json
import os
import time

import torch
from ultralytics import YOLO

from eval_det import evaluate_predictions, format_report, load_gt_from_splits

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS_CSV = os.path.join(_ROOT, "splits", "splits_5fold.csv")
IMG_DIR = os.path.join(_ROOT, "datasetA_train", "images")
LBL_DIR = os.path.join(_ROOT, "datasetA_train", "labels")
YOLO_FOLDS_DIR = os.path.join(_ROOT, "outputs", "yolo_folds")
OUT_ROOT = os.path.join(_ROOT, "outputs")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_fold_inference(weight_path, val_rows, imgsz, device, conf=0.001, iou=0.60, max_det=100, batch=16):
    model = YOLO(weight_path)
    img_paths = [os.path.join(IMG_DIR, r["filename"]) for r in val_rows]
    preds = {}
    t0 = time.time()
    for start in range(0, len(img_paths), batch):
        chunk_rows = val_rows[start : start + batch]
        chunk_paths = img_paths[start : start + batch]
        results = model.predict(
            source=chunk_paths,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            device=device,
            verbose=False,
            augment=False,
        )
        for row, res in zip(chunk_rows, results):
            fn = row["filename"]
            boxes = res.boxes
            items = []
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
    val_dt = time.time() - t0
    return preds, val_dt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model", default="yolo11m.pt")
    parser.add_argument("--folds", nargs="+", type=int, default=[0])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--mosaic", type=float, default=0.5)
    parser.add_argument("--close-mosaic", type=int, default=15)
    parser.add_argument("--cache", default="False", help="Ultralytics cache option: False, ram, or disk")
    parser.add_argument("--weight-name", default="best.pt", choices=["best.pt", "last.pt"],
                        help="Checkpoint filename used for OOF validation inference (use last.pt for zero epoch-selection leakage)")
    parser.add_argument("--weights-source-dir", default=None,
                        help="Optional existing run weights/ dir when using --infer-only")
    parser.add_argument("--infer-only", action="store_true")
    args = parser.parse_args()

    run_dir = os.path.join(OUT_ROOT, args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    with open(SPLITS_CSV, "r") as f:
        all_rows = list(csv.DictReader(f))

    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)

    # Resolve pretrained weights once and compute SHA256
    init_model = YOLO(args.model)
    ckpt_path = getattr(init_model, "ckpt_path", args.model)
    ckpt_sha = file_sha256(ckpt_path) if ckpt_path and os.path.isfile(ckpt_path) else "unknown"
    print(f"[Compliance] Loaded init checkpoint: {ckpt_path} | SHA256={ckpt_sha}")
    del init_model

    fold_stats = {}
    for fold in args.folds:
        print(f"\n==================== FOLD {fold} ({args.run_name}) ====================")
        data_yaml = os.path.join(YOLO_FOLDS_DIR, f"fold_{fold}", "data.yaml")
        fold_proj = args.weights_source_dir if args.weights_source_dir else os.path.join(run_dir, "weights")
        fold_name = f"fold_{fold}"
        eval_pt = os.path.join(fold_proj, fold_name, "weights", args.weight_name)

        train_dt = 0.0
        peak_vram_mb = 0.0
        if not args.infer_only:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            model = YOLO(args.model)
            t0 = time.time()
            model.train(
                data=data_yaml,
                epochs=args.epochs,
                patience=args.patience,
                imgsz=args.imgsz,
                batch=args.batch,
                workers=args.workers,
                device=args.device,
                project=fold_proj,
                name=fold_name,
                exist_ok=True,
                seed=args.seed + fold,
                deterministic=True,
                optimizer=args.optimizer,
                lr0=args.lr0,
                cos_lr=True,
                # Ultrasound physics-preserving augmentations:
                # STRICTLY NO vertical flip (preserves skin & posterior acoustic shadowing)
                # Mild rotation only (no 90-deg rotation that corrupts aspect ratio)
                flipud=0.0,
                fliplr=0.5,
                degrees=10.0,
                translate=0.08,
                scale=0.35,
                shear=0.0,
                perspective=0.0,
                hsv_h=0.015,
                hsv_s=0.30,
                hsv_v=0.30,
                mosaic=args.mosaic,
                close_mosaic=args.close_mosaic,
                mixup=0.0,
                copy_paste=0.0,
                erasing=0.0,
                cache=False if str(args.cache).lower() == "false" else args.cache,
                plots=True,
                verbose=True,
            )
            train_dt = time.time() - t0
            if torch.cuda.is_available():
                peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        assert os.path.isfile(eval_pt), f"Missing trained weights: {eval_pt}"
        val_rows = [r for r in all_rows if int(r["fold"]) == fold]
        fold_preds, val_dt = run_fold_inference(
            eval_pt, val_rows, imgsz=args.imgsz, device=args.device, conf=0.001, iou=0.60, max_det=100
        )

        pred_fold_path = os.path.join(run_dir, f"preds_fold_{fold}.json")
        with open(pred_fold_path, "w") as f:
            json.dump(
                {
                    "meta": {
                        "run_name": args.run_name,
                        "fold": fold,
                        "model": args.model,
                        "ckpt_path": ckpt_path,
                        "ckpt_sha256": ckpt_sha,
                        "imgsz": args.imgsz,
                        "train_time_sec": round(train_dt, 2),
                        "val_time_sec": round(val_dt, 2),
                        "peak_vram_mb": round(peak_vram_mb, 1),
                    },
                    "predictions": fold_preds,
                },
                f,
                indent=2,
            )

        # Evaluate this fold alone
        sub_gt = {r["filename"]: gt_records[r["filename"]] for r in val_rows}
        f_eval = evaluate_predictions(sub_gt, fold_preds, op_confs=(0.25, 0.50), max_det=100, ap_min_conf=0.001)
        print(f"\n[Timing Fold {fold}] train={train_dt:.1f}s ({train_dt/max(args.epochs,1):.2f}s/ep nominal), val={val_dt:.2f}s, peak_vram_alloc={peak_vram_mb:.1f} MiB")
        print(format_report(f_eval, op_key="0.25"))

        fold_stats[str(fold)] = {
            "train_time_sec": round(train_dt, 2),
            "val_time_sec": round(val_dt, 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "mAP50": round(f_eval["overall"]["mAP50"], 4),
            "mAP50_95": round(f_eval["overall"]["mAP50_95"], 4),
            "malignant_AP50": round(f_eval["overall"]["malignant_AP50"], 4),
        }

    # Merge all available fold predictions into oof_preds.json
    merged_preds = {}
    avail_folds = []
    for k in range(5):
        p = os.path.join(run_dir, f"preds_fold_{k}.json")
        if os.path.isfile(p):
            with open(p, "r") as f:
                d = json.load(f)
            merged_preds.update(d["predictions"])
            avail_folds.append(k)

    oof_path = os.path.join(run_dir, "oof_preds.json")
    with open(oof_path, "w") as f:
        json.dump(
            {
                "meta": {
                    "run_name": args.run_name,
                    "model": args.model,
                    "ckpt_path": ckpt_path,
                    "ckpt_sha256": ckpt_sha,
                    "imgsz": args.imgsz,
                    "folds_included": avail_folds,
                    "args": vars(args),
                },
                "predictions": merged_preds,
            },
            f,
            indent=2,
        )

    meta_path = os.path.join(run_dir, "run_meta.json")
    with open(meta_path, "w") as f:
        json.dump(
            {
                "run_name": args.run_name,
                "model": args.model,
                "ckpt_path": ckpt_path,
                "ckpt_sha256": ckpt_sha,
                "folds_included": avail_folds,
                "fold_stats": fold_stats,
                "args": vars(args),
            },
            f,
            indent=2,
        )

    if len(avail_folds) == 5:
        print("\n==================== FULL 5-FOLD OOF EVALUATION ====================")
        full_eval = evaluate_predictions(gt_records, merged_preds, op_confs=(0.25, 0.50), max_det=100, ap_min_conf=0.001)
        print(format_report(full_eval, op_key="0.25"))
        with open(os.path.join(run_dir, "oof_eval.json"), "w") as f:
            json.dump(full_eval, f, indent=2)


if __name__ == "__main__":
    main()
