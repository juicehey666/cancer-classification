#!/usr/bin/env python3
"""Cache fold-matched crop-zoom detections and audit paired localization."""

import argparse
import os
import tempfile
from collections import defaultdict
from pathlib import Path

from r6_e3_common import (
    FAMILIES, FOLDS, IMAGES, OUT, PREPARED, SPLITS, ZOOM, cv2, detector_weights, dfine,
    dump_pickle, e3_source, load_pickle, np, sha256, source_signature, torch, write_json,
)
from r6_e3_geometry import SCOPES, SYM, box_iou, describe_streams, top_items, vote

from PIL import Image
from ultralytics import YOLO

from eval_det import compute_iou_matrix, xywh_norm_to_xyxy_px
from eval_fliplr_tta import run_yolo_predict_flipped
from infer_testB import extract_rtdetr_raw_queries_batch, run_yolo_predict_orig
from r6_e2_cache_dfine import DFINE_FLOOR, deduplicate, fold_signature
from r6_e2_eval_dfine import audit_buckets
from train_stage2_cls import deduplicate_stage1_boxes


def fold_path(fold):
    return OUT / f"cache_zoom_views_fold_{fold}.pkl"


def request_signature(requests):
    import hashlib
    import json

    return hashlib.sha256(json.dumps(requests, sort_keys=True, allow_nan=False).encode()).hexdigest()


def signature(fold, requests):
    return {
        "fold": fold, "Dataset": "A", "split_sha256": sha256(SPLITS),
        "requests_sha256": request_signature(requests),
        "sources": source_signature([*detector_weights(fold).values(), e3_source("zoom_cache")]),
        "dfine_ema": fold_signature(fold), "views": ["640_orig", "640_fliplr"],
        "crop_format": "integer-window lossless RGB PNG", "nms_iou": 0.55,
        "query_floors": {"rtdetr": 0.025, "dfinel": DFINE_FLOOR}, "match_iou": 0.55,
        "border_gate": 0.015,
    }


def create_crops(requests, directory):
    current = None
    for request in sorted(requests, key=lambda item: item["filename"]):
        filename = request["filename"]
        if filename != current:
            with Image.open(IMAGES / filename) as raw:
                image = raw.convert("RGB")
            assert image.size == (request["w"], request["h"])
            current = filename
        image.crop(request["pixels"]).save(directory / f"{request['id']}.png")


def rtdetr_dedup(edges, scores, w, h):
    normalized = edges / np.array([w, h, w, h], dtype=np.float32)
    normalized, valid = dfine.valid_boxes(normalized)
    boxes = dfine.xyxy_to_box(normalized)
    indices, classes = np.nonzero((scores >= 0.025) & valid[:, None])
    items = [{"bbox": boxes[i].tolist(), "cls": int(c), "conf": float(scores[i, c])}
             for i, c in zip(indices, classes)]
    return deduplicate_stage1_boxes(items, w, h, iou_thr=0.55)


def extract_views(fold, requests, directory, device):
    paths = [str(directory / f"{request['id']}.png") for request in requests]
    names = [Path(path).name for path in paths]
    dims = {name: (request["pixels"][2] - request["pixels"][0], request["pixels"][3] - request["pixels"][1])
            for name, request in zip(names, requests)}
    weights = detector_weights(fold)
    result = {name: {family: [] for family in FAMILIES} for name in names}

    for infer in (run_yolo_predict_orig, run_yolo_predict_flipped):
        predictions = infer(str(weights["yv8m"]), paths, imgsz=640, device=0)
        for name in names:
            boxes = deduplicate_stage1_boxes(predictions[name], *dims[name], iou_thr=0.55)
            result[name]["yv8m"].append(boxes)
    print(f"Fold {fold} YOLO zoom complete", flush=True)

    detector = YOLO(str(weights["rtdetr"]))
    detector.model.to(device).eval()
    for flipped in (False, True):
        for start in range(0, len(paths), 12):
            batch = paths[start:start + 12]
            pairs = extract_rtdetr_raw_queries_batch(detector, batch, imgsz=640,
                                                      flipped=flipped, device=device)
            for path, (edges, scores) in zip(batch, pairs):
                name = Path(path).name
                result[name]["rtdetr"].append(rtdetr_dedup(edges, scores, *dims[name]))
    del detector
    torch.cuda.empty_cache()
    print(f"Fold {fold} RT-DETR zoom complete", flush=True)

    state = torch.load(weights["dfinel"], map_location="cpu", weights_only=True)
    provenance = fold_signature(fold)
    assert state["fold"] == fold and state["epoch"] == provenance["epoch"] and not state["smoke"]
    assert all(state[field] == provenance[field] for field in ("split_sha256", "pretrained_sha256"))
    model, _, _, weighting = dfine.architecture()
    model.load_state_dict(state["ema"]["module"], strict=True)
    del state
    model = model.to(device=device, memory_format=torch.channels_last).eval()
    original_images = dfine.IMAGES
    try:
        # Reuse the frozen 640-pixel, Pillow-based input and native FDR decoder path.
        dfine.IMAGES = directory
        for flipped in (False, True):
            for name, edges, scores, std, ent, image_std in dfine.infer_view(
                model, names, {}, device, weighting, size=640, flipped=flipped, workers=0
            ):
                boxes = deduplicate(edges, scores, std, ent, image_std, *dims[name])
                result[name]["dfinel"].append([box for box in boxes if box["det_conf"] >= DFINE_FLOOR])
    finally:
        dfine.IMAGES = original_images
    print(f"Fold {fold} D-FINE zoom complete", flush=True)
    assert all(len(family) == 2 for views in result.values() for family in views.values())
    return result


def project_view(view, request):
    cx, cy, cw, ch = request["window"]
    scale = np.array([cw, ch, cw, ch])
    offset = np.array([cx, cy, cx, cy])
    projected = []
    crop_edges = []
    for box in view:
        crop_edges.append(dfine.box_to_xyxy(np.array(box["bbox"])))
        full = dfine.xyxy_to_box(crop_edges[-1] * scale + offset).tolist()
        entry = {**box, "bbox_crop": box["bbox"], "bbox": full}
        if "fdr_edge_std_image" in box:
            entry["fdr_edge_std_crop"] = box["fdr_edge_std_image"]
            entry["fdr_edge_std_image"] = (np.array(box["fdr_edge_std_image"]) * scale).tolist()
        projected.append(entry)
    if not projected:
        return {"boxes": [], "best_index": None, "best_iou": None, "matched_index": None, "status": "empty"}
    anchor = np.array(request["anchor"])
    anchor_edges = dfine.box_to_xyxy(anchor)
    image_edges = np.array([dfine.box_to_xyxy(np.array(box["bbox"])) for box in projected])
    ious = compute_iou_matrix(anchor_edges[None], image_edges)[0]
    best = int(np.argmax(ious))
    left, top, right, bottom = crop_edges[best]
    ax1, ay1, ax2, ay2 = anchor_edges
    edge_ok = ((left >= 0.015 or ax1 <= 0.015) and (top >= 0.015 or ay1 <= 0.015)
               and (right <= 0.985 or ax2 >= 0.985) and (bottom <= 0.985 or ay2 >= 0.985))
    status = "matched"
    if ious[best] < 0.55:
        status = "iou"
    elif not edge_ok:
        status = "border"
    return {"boxes": projected, "best_index": best, "best_iou": float(ious[best]),
            "matched_index": best if status == "matched" else None, "status": status}


def matches_for(entry):
    return {family: [view["boxes"][view["matched_index"]] for view in views
                     if view["matched_index"] is not None]
            for family, views in entry["views"].items()}


def extract(fold, prepared):
    requests = [request for request in prepared["zoom_requests"].values() if request["fold"] == fold]
    provenance = signature(fold, requests)
    destination = fold_path(fold)
    if destination.exists():
        saved = load_pickle(destination)
        if saved["signature"] == provenance:
            print(f"Verified fold {fold} crop cache", flush=True)
            return
    rows, _ = dfine.split_data()
    fold_map = {row["filename"]: int(row["fold"]) for row in rows}
    assert all(fold_map[request["filename"]] == fold for request in requests)
    device = dfine.cuda_device()
    assert requests
    with tempfile.TemporaryDirectory(prefix=f"zoom_fold_{fold}_", dir=OUT) as temporary:
        crop_dir = Path(temporary)
        create_crops(requests, crop_dir)
        raw = extract_views(fold, requests, crop_dir, device)
    entries = {}
    for request in requests:
        views = {family: [project_view(view, request) for view in family_views]
                 for family, family_views in raw[f"{request['id']}.png"].items()}
        entries[request["id"]] = {"request": request, "views": views}
    dump_pickle(destination, {"signature": provenance, "physical_gpu": int(os.environ[
        "CUDA_VISIBLE_DEVICES"]), "entries": entries})
    print(f"Fold {fold} saved {len(entries)} crop views", flush=True)


def summarize(entries, prepared, gt, quartiles):
    by_quartile = {fn: key for key, names in quartiles.items() for fn in names}
    groups = {"overall": list(entries.values()), **{key: [] for key in quartiles}}
    for entry in entries.values():
        groups[by_quartile[entry["request"]["filename"]]].append(entry)
    tops = top_items(prepared["groups"][SYM])
    result = {}
    for label, group in groups.items():
        result[label] = {
            "triggered_candidates": len(group),
            "triggered_images": len({entry["request"]["filename"] for entry in group}),
            "triggered_top1": sum(tops[entry["request"]["filename"]]["id"] == entry["request"]["id"]
                                 for entry in group),
            "family_hit_rates": {},
        }
        for family in FAMILIES:
            all_views = [view for entry in group for view in entry["views"][family]]
            counts = {status: sum(view["status"] == status for view in all_views)
                      for status in ("matched", "empty", "iou", "border")}
            candidates_hit = sum(any(view["matched_index"] is not None for view in entry["views"][family])
                                 for entry in group)
            result[label]["family_hit_rates"][family] = {
                "views": len(all_views), **counts,
                "view_match_rate": counts["matched"] / len(all_views) if all_views else None,
                "candidates_matched": candidates_hit,
                "candidate_match_rate": candidates_hit / len(group) if group else None,
            }

    for label in ("Q1", "Q2"):
        comparisons = defaultdict(list)
        for entry in groups[label]:
            request = entry["request"]
            fn, idx = request["filename"], request["id"]
            truth = gt[fn]["gts"][0]["bbox"]
            if tops[fn]["id"] != idx or box_iou(request["anchor"], truth) < 0.50:
                continue
            w, h = request["w"], request["h"]
            full, fdr_full = describe_streams(prepared["matches"][idx], w, h)
            zoom, fdr_zoom = describe_streams(matches_for(entry), w, h)
            for family in FAMILIES:
                if family in full and family in zoom:
                    boxes = [dfine.xyxy_to_box(streams[family].mean) for streams in (full, zoom)]
                    comparisons[family].append([box_iou(box, truth) for box in boxes])
            if len(zoom) >= 2:
                full_box = vote(request["anchor"], full, w, h, shared=fdr_full)[0]
                zoom_box = vote(request["anchor"], zoom, w, h, shared=fdr_zoom)[0]
                comparisons["shared_aleatoric_fusion"].append(
                    [box_iou(full_box, truth), box_iou(zoom_box, truth)])
        diagnostic = {}
        for group_name in (*FAMILIES, "shared_aleatoric_fusion"):
            pairs = np.asarray(comparisons[group_name])
            diagnostic[group_name] = {"n_paired_top1": len(pairs)}
            if len(pairs):
                delta = pairs[:, 1] - pairs[:, 0]
                diagnostic[group_name].update(
                    full_mean_iou=float(pairs[:, 0].mean()), zoom_mean_iou=float(pairs[:, 1].mean()),
                    mean_paired_delta=float(delta.mean()), zoom_wins=int((delta > 0).sum()),
                    full_iou90=int((pairs[:, 0] >= 0.90).sum()),
                    zoom_iou90=int((pairs[:, 1] >= 0.90).sum()))
        result[label]["standalone_zoom_vs_full"] = diagnostic
    return result


def combine(prepared):
    rows, gt = dfine.split_data()
    buckets, cuts = audit_buckets(rows, gt)
    entries, provenance = {}, {}
    for fold in FOLDS:
        requests = [request for request in prepared["zoom_requests"].values() if request["fold"] == fold]
        artifact = load_pickle(fold_path(fold))
        assert artifact["signature"] == signature(fold, requests)
        assert set(artifact["entries"]) == {request["id"] for request in requests}
        assert not entries.keys() & artifact["entries"].keys()
        entries.update(artifact["entries"])
        provenance[str(fold)] = {**artifact["signature"], "physical_gpu": artifact["physical_gpu"]}
    assert set(entries) == set(prepared["zoom_requests"])
    audit = summarize(entries, prepared, gt, buckets["size_quartile"])
    for scope, (cutoff, inclusive) in SCOPES.items():
        for label, names in {"overall": list(gt), **buckets["size_quartile"]}.items():
            selected = [entry["request"]["filename"] for entry in entries.values()
                        if entry["request"]["filename"] in names and
                        (entry["request"]["span"] <= cutoff if inclusive else entry["request"]["span"] < cutoff)]
            audit[label].setdefault("scope_triggers", {})[scope] = {
                "candidates": len(selected), "images": len(set(selected)),
            }
    dump_pickle(ZOOM, {"folds": provenance, "size_quartile_area_cuts": cuts,
                       "audit": audit, "entries": entries})
    write_json(OUT / "zoom_audit.json", {"folds": provenance, "size_quartile_area_cuts": cuts, "audit": audit})
    print(f"Combined {len(entries)} crops from five held-out folds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold", type=int, choices=FOLDS)
    mode.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    prepared = load_pickle(PREPARED)
    if args.combine:
        combine(prepared)
    else:
        extract(args.fold, prepared)


if __name__ == "__main__":
    main()
