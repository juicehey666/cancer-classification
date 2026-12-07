#!/usr/bin/env python3
"""Controlled D-FINE-L OOF fusion, fold-matched Stage 2, and statistical evaluation."""

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

from r6_e2_train_dfine import (
    FOLDS, IMAGES, OUT, ROOT, SPLITS, box_to_xyxy, cuda_device, dump_pickle, sha256,
    split_data, write_json, xyxy_to_box,
)
from r6_e2_cache_dfine import CACHE_PATH, CACHE_VERSION, DFINE_FLOOR, fold_signature

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from eval_det import AP_IOU_THRS, compute_iou_matrix, xywh_norm_to_xyxy_px
from eval_fliplr_tta import cluster_max_2cls
from eval_official import eval_ultralytics_native
from eval_sprint_b_ensemble import wbf_core_refined
from infer_testB import compute_q_matched, refine_box_coords
from r6_e1_calibration_and_ranking import (
    B, BASE, BASE_1CLS, MIN_CONF, SEED, OfficialAP, ap_summary, baseline_probabilities,
    bootstrap_weights, confidence_arrays, evaluate_variant, initialize_workers, label_candidates,
    markdown_table, paired_stats, prediction_map,
)
from train_stage2_cls import SpecialistClassifier, predict_probs
from train_stage2_multitask_refiner import MultiTaskROIRefinerNet, predict_multitask_roi

CANDIDATES = ROOT / "outputs/round5b_roi_refiner/oof_enriched_round5b.json"
HISTORICAL_RT = ROOT / "outputs/round5c_rtdetr768/oof_Single_rtdetr640_cmSafe.json"
WEIGHT_DIRS = {
    "tight": ROOT / "outputs/s2_convnexts_tight/weights",
    "mask": ROOT / "outputs/round5b_roi_refiner/weights",
}
VIEW_PATHS = {model: ROOT / f"outputs/sprint_b_ensemble/cache_views_{model}.pkl"
              for model in ("yv8m", "rtdetr")}
VIEW_PATHS["dfinel"] = CACHE_PATH
FLOORS = {"rtdetr": 0.025, "dfinel": DFINE_FLOOR}
S2_CACHE = OUT / "s2_cache_e2.pkl"
GEOMETRY_CACHE = OUT / "fusion_candidates_e2.pkl"
BACKBONE = "convnext_small.fb_in22k_ft_in1k_384"
HISTORICAL_NAME = "Single_rtdetr640_cmSafe"
FROZEN_REPLAY = "E2_Control_yv8m+rtdetr_refCrop"
R5AB_FAMILIES = ("yv8m", "rtdetr")
DECOUPLED = "E2_Decoupled_VarVoting_R5abSeed_Tri18v"
SINGLE_RT = "Single_rtdetr640_matched"
SINGLE_DF = "Single_dfinel"
PAIR_YOLO = "E2_Pair_yv8m+dfinel"
PAIR_RT = "E2_Pair_rtdetr+dfinel"
TRI = "E2_Tri_yv8m+rtdetr+dfinel"
TRI_CORE = TRI + "_core072"
TRI_PDET = TRI + "_pdet_yv8m+rtdetr"
ALPHAS = (0.25, 0.5, 1.0)
BASE_SCORES = {BASE: 84.044, BASE_1CLS: 78.933, HISTORICAL_NAME: 82.301}
FUSIONS = {
    SINGLE_DF: {"families": ("dfinel",), "core_iou": 0.0, "coord_power": 1.0},
    SINGLE_RT: {"families": ("rtdetr",), "core_iou": 0.0, "coord_power": 1.0},
    PAIR_YOLO: {"families": ("yv8m", "dfinel")},
    PAIR_RT: {"families": ("rtdetr", "dfinel")},
    TRI: {"families": ("yv8m", "rtdetr", "dfinel")},
    TRI_CORE: {"families": ("yv8m", "rtdetr", "dfinel"), "core_iou": 0.72},
}
FDR_ENSEMBLES = {TRI: "Tri", PAIR_YOLO: "Pair_yv8m+dfinel"}


def load_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def frozen_candidates(rows):
    fold_map = {row["filename"]: int(row["fold"]) for row in rows}
    saved = json.loads(CANDIDATES.read_text())
    items = []
    for fold in FOLDS:
        for item in saved[str(fold)]:
            fn = item["filename"]
            assert fold_map[fn] == fold
            items.append({**item, "fold": fold})
    assert len(items) == 1928 and {it["filename"] for it in items} == set(fold_map)
    return items


def ordered_names_by_fold(rows):
    return {fold: [row["filename"] for row in rows if int(row["fold"]) == fold] for fold in FOLDS}


def all_views(cache, family, fn):
    view_lists = cache[family]["dedup"][fn] + cache[family]["ms_aux"][fn]
    assert len(view_lists) == 6
    floor = FLOORS.get(family, 0.0)
    return [[box for box in view if box.get("det_conf", box["s_loc"]) >= floor] for view in view_lists]


def match_views(ref, view_lists, w, h):
    """Choose the same best-IoU candidate per view as the standard q_matched."""
    anchor = xywh_norm_to_xyxy_px(ref, w, h)[None]
    matches = []
    for view in view_lists:
        if not view:
            continue
        edges = np.array([xywh_norm_to_xyxy_px(box["bbox"], w, h) for box in view])
        ious = compute_iou_matrix(anchor, edges)[0]
        index = int(np.argmax(ious))
        if ious[index] >= 0.55:
            matches.append(view[index])
    return matches


def variance_vote(ref, matches, w, h):
    """Confidence-squared inverse variance voting, in normalized image units."""
    families = []
    for matched in matches.values():
        if matched:
            edges = box_to_xyxy(np.array([box["bbox"] for box in matched], dtype=np.float64))
            conf = np.square([box["s_loc"] for box in matched])
            native = np.square([box.get("fdr_edge_std_image", [0.0] * 4) for box in matched])
            mean = np.average(edges, weights=conf, axis=0)
            scatter = np.average(np.square(edges - mean), weights=conf, axis=0)
            families.append((edges, conf, native, scatter))

    if sum(len(edges) for edges, *_ in families) < 2:
        return ref
    replicated = [scatter for edges, _, _, scatter in families if len(edges) > 1]
    pooled = np.mean(replicated, axis=0) if replicated else np.zeros(4)
    pixel_variance = np.square(1.0 / np.array([w, h, w, h])) / 12.0
    weighted_edges, weights = np.zeros(4), np.zeros(4)
    for edges, conf, native, scatter in families:
        tau2 = scatter if len(edges) > 1 else pooled
        edge_weights = conf[:, None] / (tau2 + native + pixel_variance)
        weighted_edges += np.sum(edge_weights * edges, axis=0)
        weights += edge_weights.sum(axis=0)
    voted = np.clip(weighted_edges / weights, 0, 1)
    return xyxy_to_box(voted).tolist() if np.all(voted[2:] - voted[:2] > 1e-4) else ref


def dedup_voted_candidates(items, gt, iou_thr=0.55):
    """Apply class-agnostic NMS to voted boxes and count the collisions it removes."""
    by_filename = defaultdict(list)
    for item in items:
        by_filename[item["filename"]].append(item)

    kept = []
    collapsed_images = 0
    for fn, candidates in sorted(by_filename.items()):
        ranked = sorted(candidates, key=lambda item: (-item["s_loc"], -item["q_matched"], tuple(item["ref_bbox"])))
        w, h = gt[fn]["w"], gt[fn]["h"]
        boxes = np.array([xywh_norm_to_xyxy_px(item["ref_bbox"], w, h) for item in ranked])
        ious = compute_iou_matrix(boxes, boxes)
        survivors = []
        for index, item in enumerate(ranked):
            if not np.any(ious[index, survivors] >= iou_thr):
                survivors.append(index)
                kept.append(item)
        collapsed_images += len(survivors) < len(ranked)

    return kept, {
        "candidates_before": len(items),
        "candidates_after": len(kept),
        "removed_candidates": len(items) - len(kept),
        "images_with_collapsed_duplicates": collapsed_images,
    }


def fdr_certainty(matches):
    if not matches:
        return None, None
    score_weights = np.square([box["s_loc"] for box in matches])
    mean_entropy = np.mean([box["fdr_edge_ent"] for box in matches], axis=1)
    mean_std = np.mean([box["fdr_edge_std"] for box in matches], axis=1)
    return (float(np.average(1.0 - mean_entropy, weights=score_weights)),
            float(np.average(np.exp(-mean_std), weights=score_weights)))


def var_name(group):
    return "E2_VarVoting_EdgeFusion_" + FDR_ENSEMBLES[group]


def build_geometry(rows, gt):
    paths = [*VIEW_PATHS.values(), CANDIDATES, SPLITS]
    checkpoints = {str(fold): fold_signature(fold) for fold in FOLDS}
    inputs = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    # Geometry changes invalidate the exact-box Stage-2 request set on subsequent runs.
    inputs["fusion_code"] = sha256(Path(__file__))
    if GEOMETRY_CACHE.exists():
        saved = load_pickle(GEOMETRY_CACHE)
        if saved["inputs"] == inputs and saved["checkpoints"] == checkpoints:
            return saved

    cache = {model: load_pickle(path) for model, path in VIEW_PATHS.items()}
    dfine = cache["dfinel"]
    assert dfine["version"] == CACHE_VERSION and dfine["checkpoints"] == checkpoints
    for model, values in cache.items():
        for kind in ("raw", "dedup", "ms_aux"):
            assert set(values[kind]) == set(gt), (model, kind)
    groups = {name: [] for name in FUSIONS}
    voted_groups = [*(var_name(name) for name in FDR_ENSEMBLES), DECOUPLED]
    groups.update({name: [] for name in voted_groups})
    groups[FROZEN_REPLAY] = frozen_candidates(rows)
    frozen_by_filename = defaultdict(list)
    for item in groups[FROZEN_REPLAY]:
        frozen_by_filename[item["filename"]].append(item)
    raw_native = []
    for row in rows:
        fn, fold = row["filename"], int(row["fold"])
        w, h = gt[fn]["w"], gt[fn]["h"]
        views = {family: all_views(cache, family, fn) for family in cache}
        top = max(views["dfinel"][0], key=lambda box: box["s_loc"], default=None)
        if top is not None:
            q_ent, q_std = fdr_certainty([top])
            raw_native.append({"filename": fn, "fold": fold, "s_loc": top["s_loc"],
                               "ref_bbox": top["bbox"], "q_fdr": q_ent, "q_fdr_std": q_std})
        r5ab_views = views["yv8m"] + views["rtdetr"]
        tri_views = r5ab_views + views["dfinel"]
        for seed in frozen_by_filename[fn]:
            ref = seed["ref_bbox"]
            matched = {family: match_views(ref, family_views, w, h) for family, family_views in views.items()}
            voted_box = variance_vote(ref, matched, w, h)
            q_fdr, q_std = fdr_certainty(matched["dfinel"])
            groups[DECOUPLED].append({
                "filename": seed["filename"], "fold": seed["fold"], "bbox": seed["bbox"],
                "s_loc": seed["s_loc"], "p_det": seed["p_det"], "ref_bbox": voted_box,
                "q_matched": compute_q_matched(voted_box, r5ab_views, w, h),
                "q_matched_18v": compute_q_matched(voted_box, tri_views, w, h),
                "q_fdr": q_fdr, "q_fdr_std": q_std,
            })
        for name, config in FUSIONS.items():
            families = config["families"]
            cores = [view for family in families for view in views[family][:2]]
            aux = [view for family in families for view in views[family][2:]]
            group_views = cores + aux
            core_iou = config.get("core_iou", 0.68)
            power = config.get("coord_power", 2.0)
            raw = {family: cache[family]["raw"][fn] for family in families}
            assert all(len(views) == 2 for views in raw.values())
            for seed_box in wbf_core_refined(cores, w, h, cluster_iou=0.55,
                                             core_iou=core_iou, coord_power=power):
                if seed_box["s_loc"] < MIN_CONF:
                    continue
                xyxy = xywh_norm_to_xyxy_px(seed_box["bbox"], w, h)
                p_by_family = {}
                for family, raw_views in raw.items():
                    probabilities = [cluster_max_2cls(xyxy, b, p, iou_thr=0.55) for b, p in raw_views]
                    p_by_family[family] = float(np.mean([p1 / (p0 + p1 + 1e-8) for p0, p1 in probabilities]))
                ref = refine_box_coords(seed_box, aux, w, h, match_iou=0.65,
                                        power=power, base_mult=float(len(cores)))
                matched = {family: match_views(ref, views[family], w, h) for family in families}
                q_fdr, q_std = fdr_certainty(matched.get("dfinel", []))
                item = {
                    "filename": fn, "fold": fold, **seed_box, "ref_bbox": ref,
                    "p_det": float(np.mean(list(p_by_family.values()))), "p_by_family": p_by_family,
                    "q_matched": compute_q_matched(ref, group_views, w, h),
                    "q_fdr": q_fdr, "q_fdr_std": q_std,
                }
                groups[name].append(item)
                if name in FDR_ENSEMBLES:
                    voted_box = variance_vote(ref, matched, w, h)
                    groups[var_name(name)].append({**item, "ref_bbox": voted_box,
                        "q_matched": compute_q_matched(voted_box, group_views, w, h)})
    varvoting_dedup_audit = {}
    for name in voted_groups:
        groups[name], varvoting_dedup_audit[name] = dedup_voted_candidates(groups[name], gt, iou_thr=0.55)
    for name, items in groups.items():
        print(f"{name} has {len(items)} candidates", flush=True)
    artifact = {"inputs": inputs, "checkpoints": checkpoints, "groups": groups, "raw_native": raw_native,
                "score_floor_audit": dfine["score_floor_audit"], "varvoting_dedup_audit": varvoting_dedup_audit}
    dump_pickle(GEOMETRY_CACHE, artifact)
    return artifact


def box_key(item):
    return item["filename"], tuple(item["ref_bbox"])


def request_boxes(geometry, fold, filenames):
    boxes = {}
    for items in geometry["groups"].values():
        for item in items:
            if item["fold"] == fold:
                assert item["filename"] in filenames
                # Tight reads bbox and BoxMask reads ref_bbox. Both receive the actual final box.
                boxes.setdefault(box_key(item), {"filename": item["filename"],
                    "bbox": item["ref_bbox"], "ref_bbox": item["ref_bbox"]})
    return boxes


def stage2_path(fold):
    return OUT / f"s2_cache_e2_fold_{fold}.pkl"


def stage2_signature(fold):
    return {
        "fold": fold, "split_sha256": sha256(SPLITS), "crop": "final_box_384_hflip_tta_v1",
        "weights": {branch: sha256(directory / f"fold_{fold}_ema.pt")
                    for branch, directory in WEIGHT_DIRS.items()},
    }


def stage2(fold, geometry, rows, gt):
    device = cuda_device()
    names = set(ordered_names_by_fold(rows)[fold])
    requests = request_boxes(geometry, fold, names)
    path = stage2_path(fold)
    signature = stage2_signature(fold)
    saved = load_pickle(path) if path.is_file() else {}
    known = saved["scores"] if saved.get("signature") == signature else {}
    missing = [key for key in requests if key not in known]
    if not missing:
        print(f"Fold {fold} Stage-2 cache has all {len(requests)} boxes", flush=True)
        return
    image_cache = {}
    dimensions = {}
    for filename in {key[0] for key in missing}:
        image = cv2.cvtColor(cv2.imread(str(IMAGES / filename)), cv2.COLOR_BGR2RGB)
        w, h = gt[filename]["w"], gt[filename]["h"]
        assert image.shape[:2] == (h, w)
        image_cache[filename] = image
        dimensions[filename] = (w, h)
    ckpt = torch.load(WEIGHT_DIRS["tight"] / f"fold_{fold}_ema.pt", map_location="cpu", weights_only=False)
    tight_model = SpecialistClassifier(BACKBONE, use_pixel_ar=False, pretrained=False).to(device).eval()
    tight_model.load_state_dict(ckpt["state_dict"], strict=True)
    ar_mean, ar_std = ckpt["ar_mean"], ckpt["ar_std"]
    del ckpt
    ckpt = torch.load(WEIGHT_DIRS["mask"] / f"fold_{fold}_ema.pt", map_location="cpu", weights_only=False)
    mask_model = MultiTaskROIRefinerNet(BACKBONE, drop_rate=0.25, pretrained=False).to(device).eval()
    mask_model.load_state_dict(ckpt["state_dict"], strict=True)
    del ckpt
    chunk_size = 256
    for start in range(0, len(missing), chunk_size):
        keys = missing[start:start + chunk_size]
        items = [requests[key] for key in keys]
        tight = predict_probs(tight_model, items, image_cache, "tight", 384, ar_mean, ar_std,
                              device, hflip_tta=True)
        mask = predict_multitask_roi(mask_model, items, image_cache, dimensions, device, img_size=384,
                                     hflip_tta=True)
        assert len(keys) == len(tight) == len(mask)
        for key, pc, pm in zip(keys, tight, mask):
            probs = float(pc), float(pm["p_cls_roi"])
            assert all(np.isfinite(p) and 0 <= p <= 1 for p in probs)
            known[key] = probs
        dump_pickle(path, {"signature": signature, "scores": known})
        print(f"Fold {fold} scored {start + len(keys)}/{len(missing)} new boxes", flush=True)


def collect_stage2(rows, geometry):
    signatures, scores = {}, {}
    for fold, names in ordered_names_by_fold(rows).items():
        artifact = load_pickle(stage2_path(fold))
        signature = stage2_signature(fold)
        assert artifact["signature"] == signature
        keys = request_boxes(geometry, fold, set(names))
        assert not scores.keys() & keys.keys()
        scores.update({key: artifact["scores"][key] for key in keys})
        signatures[str(fold)] = signature
    dump_pickle(S2_CACHE, {"signatures": signatures, "scores": scores})
    return signatures, scores


def baseline_emissions(items, gt):
    table = pd.DataFrame(items)
    prob = baseline_probabilities(table)
    modes = {}
    for name, dual in ((BASE, True), (BASE_1CLS, False)):
        emissions = confidence_arrays(prob, table["s_loc"].to_numpy(),
                                      np.sqrt(table["q_matched"].to_numpy()), 1.0, dual)
        predictions = prediction_map(table, gt, *emissions)
        actual = eval_ultralytics_native(gt, predictions)["score_100"]
        assert round(actual, 3) == BASE_SCORES[name], (actual, BASE_SCORES[name])
        modes[name] = table, emissions, {"mode": "cmSafeDual" if dual else "1Cls",
                                         "frozen": True, "family": "frozen R5ab"}
        print(f"{name} verified at {actual:.6f}", flush=True)
    return modes


def historical_emissions(gt):
    pm = json.loads(HISTORICAL_RT.read_text())["predictions"]
    assert set(pm) == set(gt)
    actual = eval_ultralytics_native(gt, pm)["score_100"]
    assert round(actual, 3) == BASE_SCORES[HISTORICAL_NAME], actual
    table = []
    classes, confidences = [], []
    for fn, predictions in pm.items():
        pos = 0
        while pos < len(predictions):
            primary = predictions[pos]
            pos += 1
            secondary = None
            if pos < len(predictions) and predictions[pos]["bbox"] == primary["bbox"]:
                secondary = predictions[pos]
                assert secondary["cls"] == 1 - primary["cls"] and secondary["conf"] <= 0.249
                pos += 1
            table.append({"filename": fn, "ref_bbox": primary["bbox"], "s_loc": primary["conf"]})
            classes.append([primary["cls"], 1 - primary["cls"]])
            confidences.append([primary["conf"], secondary["conf"] if secondary else 0.0])
    return (pd.DataFrame(table), (np.array(classes), np.array(confidences)),
            {"mode": "cmSafeDual", "frozen": True, "family": "historical RT-DETR-640"})


def variant_grid(geometry, stage2_scores, gt):
    groups = geometry["groups"]
    variants = baseline_emissions(groups[FROZEN_REPLAY], gt)
    variants[HISTORICAL_NAME] = historical_emissions(gt)

    def add(mode_prefix, geometry_name, *, alpha=0.0, beta=1.0, p_families=None,
            q_field="q_matched", control=None):
        table = tables[geometry_name]
        quality = np.sqrt(table[q_field].to_numpy())
        if alpha:
            quality *= table["q_fdr"].fillna(1.0).to_numpy() ** alpha
        if p_families:
            p_det = np.array([np.mean([probs[family] for family in p_families])
                              for probs in table["p_by_family"]])
        else:
            p_det = table["p_det"].to_numpy()
        probability = (p_det + (table["p_cls_conv"].to_numpy() + table["r5b_p_cls"].to_numpy()) * 0.5) * 0.5
        for suffix, dual in (("cmSafe", True), ("1Cls", False)):
            tag = f"{mode_prefix}_{suffix}"
            config = {"mode": "cmSafeDual" if dual else "1Cls", "geometry": geometry_name,
                      "alpha": alpha, "beta": beta, "q_matched_field": q_field,
                      "q_matched_power": 0.5, "p_det_families": p_families}
            if control:
                config["controlled_comparison"] = f"{control}_{suffix}"
            if geometry_name in FUSIONS:
                config["fusion"] = FUSIONS[geometry_name]
            emissions = confidence_arrays(probability, table["s_loc"].to_numpy(), quality, beta, dual)
            variants[tag] = table, emissions, config

    tables = {}
    for geometry_name, items in groups.items():
        table = pd.DataFrame(items)
        probabilities = np.array([stage2_scores[box_key(item)] for item in items])
        table["p_cls_conv"] = probabilities[:, 0]
        table["r5b_p_cls"] = probabilities[:, 1]
        tables[geometry_name] = table
    controls = {SINGLE_DF: SINGLE_RT, TRI_CORE: TRI, PAIR_YOLO: FROZEN_REPLAY,
                PAIR_RT: FROZEN_REPLAY, TRI: FROZEN_REPLAY}
    for name in (FROZEN_REPLAY, SINGLE_RT, SINGLE_DF, PAIR_YOLO, PAIR_RT, TRI, TRI_CORE):
        add(name, name, control=controls.get(name))
    add(TRI_PDET, TRI, p_families=R5AB_FAMILIES, control=TRI)
    for ensemble, descriptor in FDR_ENSEMBLES.items():
        add(var_name(ensemble), var_name(ensemble), control=ensemble)
        for alpha in ALPHAS:
            name = f"E2_FDR_CertaintyRank_{descriptor}_alpha{alpha:g}"
            add(name, ensemble, alpha=alpha, control=ensemble)
        name = f"E2_FDR_CertaintyRank_{descriptor}_alpha0.5"
        add(name + "_beta0.75", ensemble, alpha=0.5, beta=0.75, control=name)
    voted_tri = var_name(TRI)
    voted_tri_pdet = voted_tri + "_pdet_yv8m+rtdetr"
    add(voted_tri_pdet, voted_tri, p_families=R5AB_FAMILIES, control=voted_tri)
    add(voted_tri_pdet + "_beta0.75", voted_tri, p_families=R5AB_FAMILIES, beta=0.75, control=voted_tri_pdet)
    add(voted_tri + "_alpha0.25", voted_tri, alpha=0.25, control=voted_tri)
    add(DECOUPLED, DECOUPLED, control=FROZEN_REPLAY)
    add(DECOUPLED + "_beta0.75", DECOUPLED, beta=0.75, control=DECOUPLED)
    decoupled_q18 = DECOUPLED + "_q18"
    add(decoupled_q18, DECOUPLED, q_field="q_matched_18v", control=DECOUPLED)
    add(decoupled_q18 + "_beta0.75", DECOUPLED, q_field="q_matched_18v", beta=0.75, control=decoupled_q18)
    return variants


def audit_buckets(rows, gt):
    resolution = defaultdict(list)
    for row in rows:
        resolution[row["res_bucket"]].append(row["filename"])
    areas = {fn: float(rec["gts"][0]["bbox"][2] * rec["gts"][0]["bbox"][3]) for fn, rec in gt.items()}
    quartiles = defaultdict(list)
    cuts = np.quantile(list(areas.values()), [0.25, 0.50, 0.75])
    for fn, area in areas.items():
        quartiles[f"Q{np.searchsorted(cuts, area, side='left') + 1}"].append(fn)
    assert len(resolution) == 5 and len(quartiles) == 4
    return {"resolution": dict(resolution), "size_quartile": dict(quartiles)}, cuts.tolist()


def geometry_audit(items, gt, quartiles):
    by_name = {}
    for item in items:
        fn = item["filename"]
        if fn not in by_name or item["s_loc"] > by_name[fn]["s_loc"]:
            by_name[fn] = item
    ious = {}
    for fn, item in by_name.items():
        record = gt[fn]
        w, h = record["w"], record["h"]
        gt_box = xywh_norm_to_xyxy_px(record["gts"][0]["bbox"], w, h)
        box = xywh_norm_to_xyxy_px(item["ref_bbox"], w, h)
        ious[fn] = float(compute_iou_matrix(gt_box[None], box[None])[0, 0])
    groups = {
        "overall": list(gt),
        "benign": [fn for fn in gt if gt[fn]["gts"][0]["cls"] == 0],
        "malignant": [fn for fn in gt if gt[fn]["gts"][0]["cls"] == 1],
        **quartiles,
    }
    breakdown = {}
    for label, names in groups.items():
        overlap = np.array([ious.get(fn, 0.0) for fn in names])
        breakdown[label] = {
            "n_images": len(names), "n_selected": sum(fn in ious for fn in names),
            "mean_iou": float(overlap.mean()), "median_iou": float(np.median(overlap)),
            "iou_thresholds": {f"{t:.2f}": {"count": int((overlap >= t).sum()),
                               "fraction": float((overlap >= t).mean())} for t in (0.85, 0.90, 0.95)},
        }
    correlation = {}
    for field in ("q_fdr", "q_fdr_std"):
        samples = [(ious[fn], item[field]) for fn, item in by_name.items() if item.get(field) is not None]
        correlation[field] = {}
        for label, floor in (("all_selected_with_fdr", 0.0), ("iou_at_least_0.5", 0.5)):
            pairs = [(i, q) for i, q in samples if i >= floor]
            rho = float(spearmanr(*zip(*pairs)).statistic) if len(pairs) >= 2 else float("nan")
            correlation[field][label] = {"n": len(pairs), "spearman_rho": rho if np.isfinite(rho) else None}
    return {"top_localization": breakdown, "certainty_vs_iou": correlation}


_METRIC_DATA = None


def initialize_metrics(data):
    global _METRIC_DATA
    _METRIC_DATA = data
    torch.set_num_threads(1)


def metric_job(task):
    name, (table, emissions, _) = task
    gt, fold_names, gidx, group_weights, buckets = _METRIC_DATA
    _, ious, *_ = label_candidates(table, gt)
    scorer = OfficialAP(table, gt, ious)
    initialize_workers((table, gt, scorer, fold_names, gidx, group_weights))
    result, boot = evaluate_variant(emissions)
    subsets = {}
    for dimension, groups in buckets.items():
        subsets[dimension] = {bucket: ap_summary(scorer.evaluate(*emissions, sorted(names)))
                              for bucket, names in sorted(groups.items())}
    result["subgroups"] = subsets
    result["fold_details"] = [ap_summary(scorer.evaluate(*emissions, sorted(fold_names[k]))) for k in FOLDS]
    print(f"{name} {result['ult']['score_100']:.4f}", flush=True)
    return name, result, boot


def metrics(variants, rows, gt, buckets, jobs):
    gidx, group_weights, strata = bootstrap_weights(rows)
    inputs = gt, ordered_names_by_fold(rows), gidx, group_weights, buckets
    with threadpool_limits(limits=1):
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("fork"),
                                 initializer=initialize_metrics, initargs=(inputs,)) as pool:
            computed = {name: (result, boot) for name, result, boot in pool.map(metric_job, variants.items())}
    result = {}
    for name, (_, _, config) in variants.items():
        current, boot = computed[name]
        controls = [BASE]
        if config["mode"] == "1Cls":
            controls.append(BASE_1CLS)
        if config.get("controlled_comparison"):
            controls.append(config["controlled_comparison"])
        if name == f"{SINGLE_DF}_cmSafe":
            controls.append(HISTORICAL_NAME)
        comparisons = {ref: paired_stats(current, computed[ref][0], boot, computed[ref][1]) for ref in controls}
        result[name] = {**current, "config": config, "comparisons": comparisons}
    for name, expected in BASE_SCORES.items():
        actual = result[name]["ult"]["score_100"]
        assert round(actual, 3) == expected, (name, actual, expected)
    return result, strata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--verify-baselines", action="store_true")
    action.add_argument("--geometry", action="store_true")
    action.add_argument("--stage2-fold", type=int, choices=FOLDS)
    action.add_argument("--evaluate", action="store_true")
    parser.add_argument("--jobs", default=8, type=int)
    args = parser.parse_args()
    rows, gt = split_data()
    if args.verify_baselines:
        modes = baseline_emissions(frozen_candidates(rows), gt)
        modes[HISTORICAL_NAME] = historical_emissions(gt)
        summary = {name: eval_ultralytics_native(gt, prediction_map(table, gt, *emissions))
                   for name, (table, emissions, _) in modes.items()}
        for name, expected in BASE_SCORES.items():
            assert round(summary[name]["score_100"], 3) == expected
        write_json(OUT / "frozen_baseline_replay.json", summary)
        return
    if args.geometry:
        build_geometry(rows, gt)
        return
    geometry = load_pickle(GEOMETRY_CACHE)
    if args.stage2_fold is not None:
        stage2(args.stage2_fold, geometry, rows, gt)
        return
    start = time.monotonic()
    signatures, scores = collect_stage2(rows, geometry)
    variants = variant_grid(geometry, scores, gt)
    buckets, area_cuts = audit_buckets(rows, gt)
    results, strata = metrics(variants, rows, gt, buckets, args.jobs)
    subgroups = {
        dimension: {bucket: {"n_images": len(names),
                             "n_malignant": sum(gt[fn]["gts"][0]["cls"] for fn in names)}
                    for bucket, names in groups.items()}
        for dimension, groups in buckets.items()
    }
    lookup = {**geometry["groups"], "D-FINE_native_640_orig": geometry["raw_native"]}
    audit = {name: geometry_audit(items, gt, buckets["size_quartile"]) for name, items in lookup.items()}
    result = {
        "status": "complete", "compliance": json.loads((OUT / "compliance_audit.json").read_text()),
        "training": json.loads((OUT / "run_meta.json").read_text()), "checkpoints": geometry["checkpoints"],
        "fusion_inputs_sha256": geometry["inputs"], "stage2": {"folds": signatures, "n_boxes": len(scores)},
        "score_floor": geometry["score_floor_audit"], "bootstrap": {"groups": 625, "strata_sizes": strata,
            "draws": B, "seed": SEED, "metric": "COCO 101-point paired group bootstrap"},
        "size_quartile_cutpoints": area_cuts, "subgroups": subgroups, "geometry": audit,
        "varvoting_dedup_audit": geometry["varvoting_dedup_audit"], "variants": results,
        "evaluation_seconds": time.monotonic() - start,
    }
    write_json(OUT / "e2_results.json", result)
    from r6_e2_report_dfine import report_text
    (OUT / "e2_report.md").write_text(report_text(result))
    print(f"Completed {len(results)} E2 evaluation variants", flush=True)


if __name__ == "__main__":
    main()
