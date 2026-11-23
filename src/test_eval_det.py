#!/usr/bin/env python3
"""Unit tests verifying eval_det.py AP math (including cross-check vs pycocotools) and malignant 3-way decomposition."""

import json
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from eval_det import evaluate_predictions, xywh_norm_to_xyxy_px


def test_decomposition_and_coco_parity():
    gt_records = {
        "m1.jpg": {"w": 1000, "h": 1000, "fold": 0, "gts": [{"cls": 1, "bbox": [0.5, 0.5, 0.2, 0.2]}]},  # precise TP
        "m2.jpg": {"w": 1000, "h": 1000, "fold": 0, "gts": [{"cls": 1, "bbox": [0.5, 0.5, 0.2, 0.2]}]},  # imprecise IoU ~0.60
        "m3.jpg": {"w": 1000, "h": 1000, "fold": 1, "gts": [{"cls": 1, "bbox": [0.5, 0.5, 0.2, 0.2]}]},  # cls confusion
        "m4.jpg": {"w": 1000, "h": 1000, "fold": 1, "gts": [{"cls": 1, "bbox": [0.5, 0.5, 0.2, 0.2]}]},  # loc miss
        "b1.jpg": {"w": 1000, "h": 1000, "fold": 0, "gts": [{"cls": 0, "bbox": [0.5, 0.5, 0.2, 0.2]}]},  # benign TP
        "b2.jpg": {"w": 1000, "h": 1000, "fold": 1, "gts": [{"cls": 0, "bbox": [0.5, 0.5, 0.2, 0.2]}]},  # benign FP mal
    }
    pred_raw = {
        "m1.jpg": [{"cls": 1, "bbox": [0.5, 0.5, 0.2, 0.2], "conf": 0.90}],
        "m2.jpg": [{"cls": 1, "bbox": [0.55, 0.5, 0.2, 0.2], "conf": 0.80}],  # IoU = (0.15*0.2)/(0.08-0.03) = 0.60
        "m3.jpg": [{"cls": 0, "bbox": [0.5, 0.5, 0.2, 0.2], "conf": 0.85}],  # predicted benign!
        "m4.jpg": [{"cls": 1, "bbox": [0.1, 0.1, 0.1, 0.1], "conf": 0.60}],  # wrong location
        "b1.jpg": [{"cls": 0, "bbox": [0.5, 0.5, 0.2, 0.2], "conf": 0.95}],
        "b2.jpg": [{"cls": 1, "bbox": [0.5, 0.5, 0.2, 0.2], "conf": 0.70}],  # benign called malignant
    }

    res = evaluate_predictions(gt_records, pred_raw, op_confs=(0.25,), max_det=100, ap_min_conf=0.001)
    md = res["overall"]["operating_points"]["0.25"]["malignant_decomposition"]
    assert md["total_mal_gt"] == 4
    assert md["tp_precise_iou75"] == 1
    assert md["tp_imprecise_iou50_75"] == 1
    assert md["fn_cls_confusion"] == 1
    assert md["fn_loc_miss"] == 1

    # Cross-check AP against pycocotools
    coco_gt = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 0, "name": "benign"}, {"id": 1, "name": "malignant"}],
    }
    coco_dt = []
    ann_id = 1
    for img_id, (fn, rec) in enumerate(sorted(gt_records.items()), start=1):
        coco_gt["images"].append({"id": img_id, "width": rec["w"], "height": rec["h"], "file_name": fn})
        for g in rec["gts"]:
            xyxy = xywh_norm_to_xyxy_px(g["bbox"], rec["w"], rec["h"])
            w_px, h_px = xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]
            coco_gt["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": g["cls"],
                "bbox": [float(xyxy[0]), float(xyxy[1]), float(w_px), float(h_px)],
                "area": float(w_px * h_px),
                "iscrowd": 0,
            })
            ann_id += 1
        for p in pred_raw.get(fn, []):
            xyxy = xywh_norm_to_xyxy_px(p["bbox"], rec["w"], rec["h"])
            w_px, h_px = xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]
            coco_dt.append({
                "image_id": img_id,
                "category_id": p["cls"],
                "bbox": [float(xyxy[0]), float(xyxy[1]), float(w_px), float(h_px)],
                "score": float(p["conf"]),
            })

    coco = COCO()
    coco.dataset = coco_gt
    coco.createIndex()
    coco_res = coco.loadRes(coco_dt)
    ev = COCOeval(coco, coco_res, "bbox")
    ev.params.maxDets = [1, 10, 100]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    coco_map50_95 = float(ev.stats[0])
    coco_map50 = float(ev.stats[1])
    our_map50_95 = res["overall"]["mAP50_95"]
    our_map50 = res["overall"]["mAP50"]
    print(f"Ours: mAP50={our_map50:.6f}, mAP50:95={our_map50_95:.6f}")
    print(f"COCO: mAP50={coco_map50:.6f}, mAP50:95={coco_map50_95:.6f}")
    assert abs(our_map50 - coco_map50) < 1e-4, f"mAP50 mismatch: {our_map50} vs {coco_map50}"
    assert abs(our_map50_95 - coco_map50_95) < 1e-4, f"mAP50:95 mismatch: {our_map50_95} vs {coco_map50_95}"
    print("ALL UNIT TESTS & PYCOCOTOOLS PARITY PASSED!")


if __name__ == "__main__":
    test_decomposition_and_coco_parity()
