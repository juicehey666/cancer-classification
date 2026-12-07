#!/usr/bin/env python3
"""Extract and combine six native FDR OOF views from the Seed-20270 fold EMAs."""
import argparse

from r6_e5a_train_dfine import EPOCHS, FOLDS, OUT, architecture, cuda_device, final_signature, infer_view, split_data
from r6_e2_cache_dfine import CACHE_VERSION, VIEWS, deduplicate, summarize_floors
from r6_e2_train_dfine import dump_pickle
from r6_e4_run import load_pickle

import numpy as np
import torch

CACHE_PATH = OUT / "cache_views_dfinel_s20270.pkl"
VIEWS_PER_FIELD = {"raw": 2, "dedup": 2, "ms_aux": 4, "query_max_scores": 6}


def fold_signature(fold):
    meta = final_signature(fold)
    assert meta is not None, f"Missing verified epoch-80 E5-A checkpoint for fold {fold}"
    return {"sha256": meta["final_ema_sha256"], "epoch": EPOCHS,
            "split_sha256": meta["split_sha256"], "pretrained_sha256": meta["pretrained_sha256"]}


def fold_cache(fold):
    return OUT / f"cache_views_dfinel_s20270_fold_{fold}.pkl"


def verify_views(data, filenames):
    for field, size in VIEWS_PER_FIELD.items():
        assert set(data[field]) == filenames
        assert all(len(views) == size for views in data[field].values())
    for views in data["raw"].values():
        assert all(boxes.shape == (300, 4) and scores.shape == (300, 2) for boxes, scores in views)
    for field in ("dedup", "ms_aux"):
        for views in data[field].values():
            for view in views:
                for box in view:
                    assert all(len(box[key]) == 4 for key in ("fdr_edge_std", "fdr_edge_ent", "fdr_edge_std_image"))


def extract(fold):
    signature = fold_signature(fold)
    rows, gt = split_data()
    filenames = [row["filename"] for row in rows if int(row["fold"]) == fold]
    destination = fold_cache(fold)
    if destination.is_file():
        prior = load_pickle(destination)
        if prior["version"] == CACHE_VERSION and prior["fold"] == fold and prior["checkpoint"] == signature:
            verify_views(prior, set(filenames))
            print(f"Fold {fold} six-view cache verified", flush=True)
            return
    device = cuda_device()
    state = torch.load(OUT / f"fold_{fold}_last_ema.pth", map_location="cpu", weights_only=True)
    assert (state["fold"], state["seed"], state["epoch"], state["smoke"]) == (fold, 20270 + fold, EPOCHS, False)
    assert all(state[key] == signature[key] for key in ("split_sha256", "pretrained_sha256"))
    model, _, _, weighting = architecture()
    model.load_state_dict(state["ema"]["module"], strict=True)
    model = model.to(device=device, memory_format=torch.channels_last).eval()
    del state
    data = {field: {fn: [] for fn in filenames} for field in VIEWS_PER_FIELD}
    for size, flipped in VIEWS:
        for fn, edges, scores, std, ent, image_std in infer_view(
            model, filenames, gt, device, weighting, size=size, flipped=flipped
        ):
            w, h = gt[fn]["w"], gt[fn]["h"]
            if size == 640:
                data["raw"][fn].append((edges * np.array([w, h, w, h], dtype=np.float32), scores))
            data["query_max_scores"][fn].append(scores.max(axis=1))
            field = "dedup" if size == 640 else "ms_aux"
            data[field][fn].append(deduplicate(edges, scores, std, ent, image_std, w, h))
        print(f"Fold {fold} cached {len(filenames)} views at size={size} flip={flipped}", flush=True)
    verify_views(data, set(filenames))
    dump_pickle(destination, {"version": CACHE_VERSION, "fold": fold, "checkpoint": signature, **data})


def combine():
    rows, _ = split_data()
    checkpoints = {str(fold): fold_signature(fold) for fold in FOLDS}
    data = {field: {} for field in VIEWS_PER_FIELD}
    for fold in FOLDS:
        shard = load_pickle(fold_cache(fold))
        assert shard["version"] == CACHE_VERSION and shard["fold"] == fold
        assert shard["checkpoint"] == checkpoints[str(fold)]
        expected = {row["filename"] for row in rows if int(row["fold"]) == fold}
        verify_views(shard, expected)
        for field in VIEWS_PER_FIELD:
            assert not expected.intersection(data[field])
            data[field].update(shard[field])
    verify_views(data, {row["filename"] for row in rows})
    data.update(version=CACHE_VERSION, checkpoints=checkpoints, view_order=VIEWS)
    data["score_floor_audit"] = summarize_floors(data)
    dump_pickle(CACHE_PATH, data)
    print(f"Cached {len(data['raw'])} out-of-fold Dataset A images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--fold", type=int, choices=FOLDS)
    flags.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    if args.combine:
        combine()
    else:
        extract(args.fold)
