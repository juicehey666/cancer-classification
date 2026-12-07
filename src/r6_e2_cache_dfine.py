#!/usr/bin/env python3
"""Cache Dataset A six-view D-FINE predictions from fixed fold EMA checkpoints."""

import argparse
import json
import pickle
import sys

sys.dont_write_bytecode = True
from r6_e2_train_dfine import (
    EPOCHS, FOLDS, OUT, SPLITS, architecture, cuda_device, dump_pickle, infer_view,
    sha256, split_data, valid_boxes, xyxy_to_box,
)

import numpy as np
import torch

from train_stage2_cls import deduplicate_stage1_boxes

VIEWS = ((640, False), (640, True), (576, False), (576, True), (704, False), (704, True))
QUERY_FLOORS = (0.015, 0.020, 0.025, 0.030)
DFINE_FLOOR = 0.025
CACHE_PATH = OUT / "cache_views_dfinel.pkl"
CACHE_VERSION = 1


def fold_signature(fold):
    path = OUT / f"fold_{fold}_last_ema.pth"
    meta = json.loads((OUT / f"fold_{fold}_run_meta.json").read_text())
    assert meta["fold"] == fold and not meta["smoke"] and meta["completed_epochs"] == EPOCHS
    digest = sha256(path)
    assert digest == meta["final_ema_sha256"]
    assert sha256(SPLITS) == meta["split_sha256"]
    return {"sha256": digest, "epoch": EPOCHS, "split_sha256": meta["split_sha256"],
            "pretrained_sha256": meta["pretrained_sha256"]}


def fold_cache(fold):
    return OUT / f"cache_views_dfinel_fold_{fold}.pkl"


def deduplicate(edges, scores, std, ent, image_std, w, h):
    bounds, valid = valid_boxes(edges)
    cxcywh = xyxy_to_box(bounds)
    indices, classes = np.nonzero((scores >= min(QUERY_FLOORS)) & valid[:, None])
    provenance, preds = {}, []
    for index, cls in zip(indices, classes):
        box = cxcywh[index].tolist()
        score = float(scores[index, cls])
        key = tuple(box), int(cls), score
        provenance.setdefault(key, int(index))
        preds.append({"bbox": box, "conf": score, "cls": int(cls)})
    dedup = deduplicate_stage1_boxes(preds, w, h, iou_thr=0.55)
    for box in dedup:
        index = provenance[tuple(box["bbox"]), box["det_cls"], box["det_conf"]]
        box.update(fdr_edge_std=std[index].tolist(), fdr_edge_ent=ent[index].tolist(),
                   fdr_edge_std_image=image_std[index].tolist(), query_index=index)
    return dedup


def extract(fold):
    signature = fold_signature(fold)
    destination = fold_cache(fold)
    if destination.is_file():
        with destination.open("rb") as handle:
            known = pickle.load(handle)
        if known["version"] == CACHE_VERSION and known["checkpoint"] == signature:
            print(f"Fold {fold} six-view cache verified", flush=True)
            return
    device = cuda_device()
    rows, gt = split_data()
    filenames = [row["filename"] for row in rows if int(row["fold"]) == fold]
    state = torch.load(OUT / f"fold_{fold}_last_ema.pth", map_location="cpu", weights_only=True)
    assert state["epoch"] == EPOCHS and state["fold"] == fold and not state["smoke"]
    assert all(state[field] == signature[field] for field in ("split_sha256", "pretrained_sha256"))
    model, _, _, weighting = architecture()
    model.load_state_dict(state["ema"]["module"], strict=True)
    model = model.to(device=device, memory_format=torch.channels_last).eval()
    del state

    by_image = {kind: {fn: [] for fn in filenames} for kind in ("raw", "dedup", "ms_aux", "query_max_scores")}
    for size, flipped in VIEWS:
        for fn, edges, scores, std, ent, image_std in infer_view(
            model, filenames, gt, device, weighting, size=size, flipped=flipped
        ):
            record = gt[fn]
            w, h = record["w"], record["h"]
            if size == 640:
                by_image["raw"][fn].append((edges * np.array([w, h, w, h], dtype=np.float32), scores))
            by_image["query_max_scores"][fn].append(scores.max(axis=1))
            target = "dedup" if size == 640 else "ms_aux"
            by_image[target][fn].append(deduplicate(edges, scores, std, ent, image_std, w, h))
        print(f"Fold {fold} cached {len(filenames)} views at size={size} flip={flipped}", flush=True)
    dump_pickle(destination, {"version": CACHE_VERSION, "fold": fold, "checkpoint": signature, **by_image})


def summarize_floors(cache):
    """Characterize the query floor without using GT or a validation score."""
    stats = {}
    for v, (size, flipped) in enumerate(VIEWS):
        scores = np.stack([items[v] for items in cache["query_max_scores"].values()])
        ordered = np.sort(scores, axis=1)
        # Exclude the highest-ranked query per image for a score-only background proxy.
        bulk = ordered[:, :-1]
        lists = cache["dedup"] if v < 2 else cache["ms_aux"]
        index = v if v < 2 else v - 2
        stats[f"{size}_{'fliplr' if flipped else 'orig'}"] = {
            "query_count": scores.size,
            "bulk_quantiles": {str(q): float(np.quantile(bulk, q)) for q in (0.5, 0.9, 0.95, 0.99, 0.999)},
            "candidate_density": {
                str(floor): {
                    "mean_queries_per_image": float(np.mean((scores >= floor).sum(axis=1))),
                    "mean_deduplicated_boxes_per_image": float(np.mean([
                        sum(item["det_conf"] >= floor for item in b[index]) for b in lists.values()
                    ])),
                } for floor in QUERY_FLOORS
            },
        }
    return {"score_floor": DFINE_FLOOR, "dedup_cache_floor": min(QUERY_FLOORS), "views": stats}


def combine():
    rows, _ = split_data()
    signature = {str(fold): fold_signature(fold) for fold in FOLDS}
    data = {kind: {} for kind in ("raw", "dedup", "ms_aux", "query_max_scores")}
    for fold in FOLDS:
        with fold_cache(fold).open("rb") as handle:
            shard = pickle.load(handle)
        assert shard["version"] == CACHE_VERSION and shard["fold"] == fold
        assert shard["checkpoint"] == signature[str(fold)]
        expected = {row["filename"] for row in rows if int(row["fold"]) == fold}
        for kind, count in zip(data, (2, 2, 4, 6)):
            assert set(shard[kind]) == expected and not expected.intersection(data[kind])
            assert all(len(items) == count for items in shard[kind].values())
            data[kind].update(shard[kind])
    data.update({"version": CACHE_VERSION, "checkpoints": signature, "view_order": VIEWS})
    data["score_floor_audit"] = summarize_floors(data)
    dump_pickle(CACHE_PATH, data)
    print(f"Wrote {CACHE_PATH} with {len(data['raw'])} out-of-fold images", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold", type=int, choices=FOLDS)
    mode.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    if args.combine:
        combine()
    else:
        extract(args.fold)


if __name__ == "__main__":
    main()
