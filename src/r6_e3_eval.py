#!/usr/bin/env python3
"""Build E3 geometry, rescore exact boxes, and evaluate stratified OOF metrics."""

import argparse
import multiprocessing as mp
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from r6_e3_common import (
    CANDIDATES, E2, FAMILIES, FOLDS, GEOMETRY, IMAGES, OUT, PREPARED, SPLITS,
    VIEW_PATHS, ZOOM, cv2, dfine, dump_pickle, e3_source, load_pickle, np, pixel_scale,
    sha256, source_signature, torch, write_json,
)
from r6_e3_geometry import (
    E2_CHAMP, EQUAL, SHARED, SYM, ZOOM_POOLED, ZOOM_REPLACE, box_from_edges, box_iou,
    crop_request, describe_streams, e2_shares, edge_residual, geometry_metrics, prepare_quality,
    summarize_shares, top_items, update_box, vote, zoom_variant_specs,
)

import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from eval_official import eval_ultralytics_native
from r6_e1_calibration_and_ranking import (
    B, BASE, BASE_1CLS, SEED, baseline_probabilities, bootstrap_weights, confidence_arrays,
    paired_stats, prediction_map,
)
from r6_e2_cache_dfine import CACHE_VERSION, fold_signature
from r6_e2_eval_dfine import (
    BACKBONE, DECOUPLED, FROZEN_REPLAY, WEIGHT_DIRS, all_views, audit_buckets, box_key,
    dedup_voted_candidates, frozen_candidates, initialize_metrics, match_views, metric_job,
    ordered_names_by_fold, stage2_signature, variance_vote,
)
from train_stage2_cls import SpecialistClassifier, predict_probs
from train_stage2_multitask_refiner import MultiTaskROIRefinerNet, predict_multitask_roi

MODES = {"cmSafeDual_beta1.0": (1.0, True), "cmSafeDual_beta0.75": (0.75, True),
         "1Cls": (1.0, False)}
EXPECTED = {BASE: 84.044, BASE_1CLS: 78.933, E2_CHAMP: 84.747,
            E2_CHAMP + "_beta0.75": 84.817, E2_CHAMP + "_1Cls": 78.962}
E2_GEOMETRY = E2 / "fusion_candidates_e2.pkl"


def warm_scores(fold):
    path = E2 / f"s2_cache_e2_fold_{fold}.pkl"
    cache = load_pickle(path)
    assert cache["signature"] == stage2_signature(fold), path
    return cache


def make_emissions(items, scores, mode, *, frozen=False):
    table = pd.DataFrame(items)
    if frozen:
        probabilities = baseline_probabilities(table)
        quality = table["q_matched"].to_numpy()
    else:
        stage2 = np.array([scores[box_key(item)] for item in items])
        probabilities = 0.5 * (table["p_det"].to_numpy() + 0.5 * (stage2[:, 0] + stage2[:, 1]))
        quality = table["q_matched_18v"].to_numpy()
    beta, dual = MODES[mode]
    return table, confidence_arrays(probabilities, table["s_loc"].to_numpy(), np.sqrt(quality), beta, dual)


def reference_variants(frozen, champion, scores):
    base_keys = dict(zip(MODES, (BASE, BASE, BASE_1CLS)))
    champion_keys = dict(zip(MODES, (E2_CHAMP, E2_CHAMP + "_beta0.75", E2_CHAMP + "_1Cls")))
    variants = {
        BASE: (*make_emissions(frozen, scores, "cmSafeDual_beta1.0", frozen=True), {}),
        BASE_1CLS: (*make_emissions(frozen, scores, "1Cls", frozen=True), {}),
    }
    for mode, key in champion_keys.items():
        variants[key] = (*make_emissions(champion, scores, mode), {})
    return variants, base_keys, champion_keys


def assert_replay(variants, gt):
    result = {}
    for key, expected in EXPECTED.items():
        table, emissions, _ = variants[key]
        predictions = prediction_map(table, gt, *emissions)
        actual = eval_ultralytics_native(gt, predictions)["score_100"]
        assert round(actual, 3) == expected, (key, actual, expected)
        result[key] = {"actual": actual, "expected_rounded": expected, "asserted": True}
        print(f"{key}: {actual:.9f}", flush=True)
    return result


def prepare(rows, gt):
    signature = source_signature([CANDIDATES, SPLITS, *VIEW_PATHS.values(), E2_GEOMETRY,
                                  *(e3_source(name) for name in ("common", "geometry", "eval"))])
    if PREPARED.exists():
        saved = load_pickle(PREPARED)
        if saved["signature"] == signature:
            print("Using verified full-image geometry", flush=True)
            return
    cache = {family: load_pickle(path) for family, path in VIEW_PATHS.items()}
    assert cache["dfinel"]["version"] == CACHE_VERSION
    assert cache["dfinel"]["checkpoints"] == {str(fold): fold_signature(fold) for fold in FOLDS}
    for family in FAMILIES:
        assert all(set(cache[family][key]) == set(gt) for key in ("dedup", "ms_aux"))
    frozen = frozen_candidates(rows)
    saved_e2 = load_pickle(E2_GEOMETRY)
    assert saved_e2["groups"][FROZEN_REPLAY] == frozen
    champion = saved_e2["groups"][DECOUPLED]
    scores = {}
    for fold in FOLDS:
        scores.update(warm_scores(fold)["scores"])
    references, _, _ = reference_variants(frozen, champion, scores)
    replay = assert_replay(references, gt)

    views = {name: {family: all_views(cache, family, name) for family in FAMILIES} for name in gt}
    quality = {name: prepare_quality(image_views, gt[name]["w"], gt[name]["h"])
               for name, image_views in views.items()}
    groups = {name: [] for name in (SYM, SHARED, EQUAL, E2_CHAMP)}
    match_by_id = {}
    for index, item in enumerate(frozen):
        fn = item["filename"]
        record = gt[fn]
        w, h = record["w"], record["h"]
        ref = item["ref_bbox"]
        matches = {family: match_views(ref, image_views, w, h)
                   for family, image_views in views[fn].items()}
        match_by_id[index] = matches
        streams, native = describe_streams(matches, w, h)
        outputs = {
            SYM: vote(ref, streams, w, h),
            SHARED: vote(ref, streams, w, h, shared=native),
            EQUAL: vote(ref, streams, w, h, equal=True),
            E2_CHAMP: (variance_vote(ref, matches, w, h), e2_shares(matches, w, h)),
        }
        for method, (box, shares) in outputs.items():
            groups[method].append({**update_box(item, box, quality[fn], w, h),
                                   "id": index, "shares": shares})

    dedup = {}
    shares = {}
    for method, items in groups.items():
        groups[method], dedup[method] = dedup_voted_candidates(items, gt)
        shares[method] = {"before_nms": summarize_shares(items),
                          "after_nms": summarize_shares(groups[method])}
        print(f"{method}: {dedup[method]}", flush=True)
    e2_rebuilt = groups.pop(E2_CHAMP)
    assert len(e2_rebuilt) == len(champion)
    for rebuilt, saved in zip(e2_rebuilt, champion):
        assert box_key(rebuilt) == box_key(saved) and rebuilt["fold"] == saved["fold"]
        for field in ("q_matched", "q_matched_18v", "s_loc", "p_det"):
            assert abs(rebuilt[field] - saved[field]) < 1e-14, (field, rebuilt, saved)
    assert dedup[E2_CHAMP] == saved_e2["varvoting_dedup_audit"][DECOUPLED]
    requests = {}
    for item in groups[SYM]:
        record = gt[item["filename"]]
        request = crop_request(item, record["w"], record["h"])
        if request is not None:
            requests[item["id"]] = request
    dump_pickle(PREPARED, {"signature": signature, "groups": groups, "quality": quality,
                           "matches": match_by_id, "replay": replay, "zoom_requests": requests,
                           "dedup": dedup, "shares": shares})
    print(f"{len(requests)} crop requests across {len({r['filename'] for r in requests.values()})} images",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "geometry", "stage2", "metrics"))
    parser.add_argument("--fold", type=int, choices=FOLDS)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    rows, gt = dfine.split_data()
    cv2.setNumThreads(0)
    if args.phase == "prepare":
        prepare(rows, gt)
    elif args.phase == "geometry":
        build_geometry(rows, gt)
    elif args.phase == "stage2":
        assert args.fold is not None
        score_stage2(args.fold, rows, gt)
    else:
        evaluate(rows, gt, args.jobs)



DAOUD = "E3c_Daoud22_EdgeContrast_Blend"
INV_MSE = "E3c_NestedOOF_InvMSE_Weights"
BIAS = "E3c_NestedOOF_BiasCalib_SymEpistemic"
BIAS_ZOOM = "E3c_NestedOOF_BiasCalib_BestZoom_lam0.5"


def zoom_geometry(sym_items, prepared, zoom_entries, gt, dedup):
    from r6_e3_zoom_cache import matches_for

    variants = {}
    scope_audit = {}
    for name, mode, cutoff, inclusive in zoom_variant_specs():
        items = []
        changed, gates = 0, 0
        for item in sym_items:
            entry = zoom_entries.get(item["id"])
            if entry is None:
                items.append(item)
                continue
            span = entry["request"]["span"]
            if (span > cutoff if inclusive else span >= cutoff):
                items.append(item)
                continue
            gates += 1
            zoom = matches_for(entry)
            if not any(zoom.values()) or (mode == ZOOM_REPLACE and sum(map(bool, zoom.values())) < 2):
                items.append(item)
                continue
            full = prepared["matches"][item["id"]]
            if mode == ZOOM_POOLED:
                matches = {family: full[family] + zoom[family] for family in FAMILIES}
            elif mode == ZOOM_REPLACE:
                matches = zoom
            else:
                matches = {f"{stream}:{family}": matches[family]
                           for stream, matches in (("full", full), ("zoom", zoom)) for family in FAMILIES}
            fn = item["filename"]
            w, h = gt[fn]["w"], gt[fn]["h"]
            streams, native = describe_streams(matches, w, h)
            box, _ = vote(item["ref_bbox"], streams, w, h, shared=0.0 if mode == ZOOM_POOLED else native)
            changed += box != item["ref_bbox"]
            items.append(update_box(item, box, prepared["quality"][fn], w, h))
        variants[name], dedup[name] = dedup_voted_candidates(items, gt)
        scope_audit[name] = {"scope_candidates": gates, "changed_boxes_before_nms": changed}
    return variants, scope_audit


def edge_contrast(gray, iqr, edges):
    offsets = np.arange(1.0, 4.0)
    result = []
    for edge, (normal_axis, normal_sign) in enumerate(((0, -1), (1, -1), (0, 1), (1, 1))):
        tangent_axis = 1 - normal_axis
        low, high = edges[tangent_axis], edges[tangent_axis + 2]
        length = high - low
        tangent = np.linspace(low + 0.15 * length, high - 0.15 * length,
                              max(2, int(np.ceil(0.70 * length))))
        outside = edges[edge] + normal_sign * offsets
        inside = edges[edge] - normal_sign * offsets
        # Box coordinates refer to pixel boundaries, interpolation indices to pixel centers.
        sample_t = np.broadcast_to(tangent[:, None], (len(tangent), len(offsets))) - 0.5
        outside_n = np.broadcast_to(outside, sample_t.shape) - 0.5
        inside_n = np.broadcast_to(inside, sample_t.shape) - 0.5
        outside_xy = (outside_n, sample_t) if normal_axis == 0 else (sample_t, outside_n)
        inside_xy = (inside_n, sample_t) if normal_axis == 0 else (sample_t, inside_n)
        outside_values = map_coordinates(gray, outside_xy[::-1], order=1, mode="nearest")
        inside_values = map_coordinates(gray, inside_xy[::-1], order=1, mode="nearest")
        result.append(float(np.mean(np.abs(outside_values - inside_values) / (2 * offsets)) / iqr))
    return result


def contrast_audit(samples, group_index, group_weights):
    from scipy.stats import rankdata

    def correlation(xs, ys):
        val = spearmanr(xs, ys).statistic
        return float(val) if np.isfinite(val) else None

    def stats(data):
        _, _, scores, errors, picked, median, mean = zip(*data)
        result = {
            "image_edge_pairs": len(data), "family_observations": sum(map(len, scores)),
            "spearman_rho": correlation(np.concatenate(scores), np.concatenate(errors)),
            "within_image_edge_rank_rho": correlation(
                np.concatenate([rankdata(x) for x in scores]),
                np.concatenate([rankdata(x) for x in errors])),
        }
        sample_groups = np.array([group_index[name] for name, *_ in data])
        denominators = np.bincount(sample_groups, minlength=group_weights.shape[1])
        bootstrap_denominator = group_weights @ denominators
        for label, comparators in (("median_edge", median), ("mean_edge", mean)):
            difference = np.array(picked) - np.array(comparators)
            ties = np.isclose(difference, 0.0, rtol=0.0, atol=1e-9)
            wins = (difference < 0) & ~ties
            group_wins = np.bincount(sample_groups, weights=wins, minlength=len(denominators))
            accuracy_samples = (group_weights @ group_wins) / bootstrap_denominator
            result[label] = {
                "wins": int(wins.sum()), "ties": int(ties.sum()),
                "losses": int((~wins & ~ties).sum()),
                "strict_win_fraction": float(wins.mean()),
                "strict_win_fraction_ci95": np.percentile(accuracy_samples, [2.5, 97.5]).tolist(),
                "mean_picked_minus_reference_error_px": float(difference.mean()),
            }
        return result

    return {"citation": {"zotero_item": "AYBIJEVJ", "doi": "10.3390/s22186721"},
            "top1_images": len({fn for fn, *_ in samples}),
            "duplicate_isolated_groups": len({group_index[fn] for fn, *_ in samples}),
            "overall": stats(samples),
            "by_edge": {edge: stats([x for x in samples if x[1] == index])
                        for index, edge in enumerate(("x1", "y1", "x2", "y2"))}}


def contrast_geometry(frozen, sym_items, prepared, gt, rows):
    grouped = defaultdict(list)
    for index, item in enumerate(frozen):
        grouped[item["filename"]].append({**item, "id": index})
    sym_top = top_items(sym_items)
    outputs, samples = [], []
    for fn, items in grouped.items():
        record = gt[fn]
        w, h = record["w"], record["h"]
        scale = pixel_scale(w, h)
        gray_raw = cv2.imread(str(IMAGES / fn), cv2.IMREAD_GRAYSCALE)
        assert gray_raw.shape == (h, w)
        q25, q75 = np.percentile(gray_raw, [25, 75])
        iqr = max(float(q75 - q25), 1.0)
        gray = gaussian_filter(gray_raw.astype(np.float32), sigma=1.5, mode="nearest")
        top = sym_top[fn]
        truth = record["gts"][0]["bbox"]
        top_matches_truth = box_iou(top["ref_bbox"], truth) >= 0.50
        for item in items:
            streams, _ = describe_streams(prepared["matches"][item["id"]], w, h)
            if not streams:
                outputs.append(update_box(item, item["ref_bbox"], prepared["quality"][fn], w, h))
                continue
            means = np.array([stream.mean * scale for stream in streams.values()])
            contrasts = np.array([edge_contrast(gray, iqr, mean) for mean in means])
            centered = contrasts - contrasts.mean(axis=0)
            sd = contrasts.std(axis=0)
            z_score = np.divide(centered, sd, out=np.zeros_like(centered), where=sd > 0)
            modifiers = np.exp(0.5 * np.clip(z_score, -2, 2))
            box, _ = vote(item["ref_bbox"], streams, w, h, modifiers=modifiers)
            outputs.append(update_box(item, box, prepared["quality"][fn], w, h))
            if item["id"] == top["id"] and top_matches_truth and len(streams) == 3:
                target = dfine.box_to_xyxy(np.asarray(truth)) * scale
                errors = abs(means - target)
                for edge in range(4):
                    chosen = np.argmax(contrasts[:, edge])
                    samples.append((fn, edge, contrasts[:, edge], errors[:, edge], errors[chosen, edge],
                                    abs(np.median(means[:, edge]) - target[edge]),
                                    abs(np.mean(means[:, edge]) - target[edge])))
    group_index, group_weights, _ = bootstrap_weights(rows)
    return outputs, contrast_audit(samples, group_index, group_weights)


def calibration_samples(items, gt, fold_by_fn, bucket_by_fn, outer_fold):
    selected = []
    for fn, item in top_items(items).items():
        record = gt[fn]
        if fold_by_fn[fn] != outer_fold and box_iou(item["ref_bbox"], record["gts"][0]["bbox"]) >= 0.50:
            selected.append((item, record, bucket_by_fn[fn]))
    return selected


def residual_summary(samples):
    errors = np.asarray([edge_residual(item, record) for item, record, _ in samples])
    return {"n": len(errors), "median_signed_residual_px": np.median(errors, axis=0).tolist(),
            "mean_absolute_error_px": np.abs(errors).mean(axis=0).tolist()} if len(errors) else {"n": 0}


def bias_audit(samples):
    buckets = defaultdict(list)
    for sample in samples:
        buckets[sample[2]].append(sample)
    return {"overall": residual_summary(samples),
            "device_resolution_buckets": {name: residual_summary(bucket) for name, bucket in buckets.items()}}


def calibrate(rows, gt, frozen, prepared, variants, zoom_names, nested_zoom, dedup):
    sym = variants[SYM]
    quality = prepared["quality"]
    fold_by_fn = {row["filename"]: int(row["fold"]) for row in rows}
    bucket_by_fn = {row["filename"]: row["res_bucket"] for row in rows}
    groups_by_fold = {fold: {row["group_id"] for row in rows if int(row["fold"]) == fold} for fold in FOLDS}
    bias_names = {0.5: BIAS + "_lam0.5", 1.0: BIAS + "_lam1.0"}
    outputs = {name: [] for name in (INV_MSE, *bias_names.values())}
    if nested_zoom:
        outputs[BIAS_ZOOM] = []
    audit = {}
    for fold in FOLDS:
        other_folds = [j for j in FOLDS if j != fold]
        training_groups = set.union(*(groups_by_fold[j] for j in other_folds))
        assert not (training_groups & groups_by_fold[fold])
        train = calibration_samples(sym, gt, fold_by_fn, bucket_by_fn, fold)
        assert {item["fold"] for item, *_ in train} == set(other_folds)
        mse_samples = defaultdict(list)
        for item, record, _ in train:
            w, h = record["w"], record["h"]
            streams, _ = describe_streams(prepared["matches"][item["id"]], w, h)
            target = dfine.box_to_xyxy(np.asarray(record["gts"][0]["bbox"]))
            for family, stream in streams.items():
                mse_samples[family].append(((target - stream.mean) * pixel_scale(w, h)) ** 2)
        mse = {family: np.mean(mse_samples[family], axis=0) for family in FAMILIES}
        assert all(np.isfinite(values).all() and np.all(values > 0) for values in mse.values())
        parameters = {
            "training_folds": other_folds, "training_groups": len(training_groups),
            "heldout_groups": len(groups_by_fold[fold]),
            "mse_px_squared": {family: values.tolist() for family, values in mse.items()},
            "mse_sample_counts": {family: len(mse_samples[family]) for family in FAMILIES},
            "sym_bias": bias_audit(train),
        }
        for index, item in enumerate(frozen):
            if item["fold"] != fold:
                continue
            fn = item["filename"]
            w, h = gt[fn]["w"], gt[fn]["h"]
            streams, _ = describe_streams(prepared["matches"][index], w, h)
            box, _ = vote(item["ref_bbox"], streams, w, h, mse=mse)
            outputs[INV_MSE].append(update_box({**item, "id": index}, box, quality[fn], w, h))

        bias_jobs = [(name, sym, parameters["sym_bias"], lam) for lam, name in bias_names.items()]
        if nested_zoom:
            training_names = [fn for fn in gt if fold_by_fn[fn] != fold]

            def train_iou(items):
                top = top_items(item for item in items if item["fold"] != fold)
                return float(np.mean([box_iou(top[fn]["ref_bbox"], gt[fn]["gts"][0]["bbox"])
                                      if fn in top else 0.0 for fn in training_names]))

            selection = {name: train_iou(variants[name]) for name in (SYM, *zoom_names)}
            best_name = max(selection, key=selection.get)
            best = variants[best_name]
            zoom_train = calibration_samples(best, gt, fold_by_fn, bucket_by_fn, fold)
            parameters["zoom_selection"] = {"training_mean_iou": selection, "selected": best_name}
            parameters["zoom_bias"] = bias_audit(zoom_train)
            bias_jobs.append((BIAS_ZOOM, best, parameters["zoom_bias"], 0.5))

        for name, source, fit, lam in bias_jobs:
            delta = np.asarray(fit["overall"]["median_signed_residual_px"])
            before, after = [], []
            for item in source:
                if item["fold"] != fold:
                    continue
                fn = item["filename"]
                record = gt[fn]
                w, h = record["w"], record["h"]
                edges = dfine.box_to_xyxy(np.asarray(item["ref_bbox"])) + lam * delta / pixel_scale(w, h)
                box = box_from_edges(edges, item["ref_bbox"])
                updated = update_box(item, box, quality[fn], w, h)
                before.append(item)
                after.append(updated)
            outputs[name].extend(after)
            before_top, after_top = top_items(before), top_items(after)
            eligible = [fn for fn, item in before_top.items()
                        if box_iou(item["ref_bbox"], gt[fn]["gts"][0]["bbox"]) >= 0.50]
            parameters.setdefault("heldout_bias_diagnostics", {})[name] = {
                label: bias_audit([(top[fn], gt[fn], bucket_by_fn[fn]) for fn in eligible])
                for label, top in (("before", before_top), ("after_before_postcalibration_nms", after_top))
            }
        audit[str(fold)] = parameters
    for name, items in outputs.items():
        outputs[name], dedup[name] = dedup_voted_candidates(items, gt)
    return outputs, audit


def build_geometry(rows, gt):
    prepared = load_pickle(PREPARED)
    zoom = load_pickle(ZOOM)
    assert set(zoom["entries"]) == set(prepared["zoom_requests"])
    for index, entry in zoom["entries"].items():
        assert entry["request"] == prepared["zoom_requests"][index]
    frozen = frozen_candidates(rows)
    champion = load_pickle(E2_GEOMETRY)["groups"][DECOUPLED]
    variants, dedup = prepared["groups"], prepared["dedup"]
    zoom_variants, zoom_scope_audit = zoom_geometry(variants[SYM], prepared, zoom["entries"], gt, dedup)
    variants.update(zoom_variants)
    buckets, cuts = audit_buckets(rows, gt)
    quartiles, devices = buckets["size_quartile"], buckets["resolution"]
    geo = {name: geometry_metrics(items, gt, quartiles, devices)
           for name, items in {BASE: frozen, E2_CHAMP: champion, **variants}.items()}
    sym_iou = geo[SYM]["overall"]["mean_iou"]
    zoom_delta = {name: geo[name]["overall"]["mean_iou"] - sym_iou for name in zoom_variants}
    nested_zoom = max(zoom_delta.values()) > 0
    contrasted, contrast = contrast_geometry(frozen, variants[SYM], prepared, gt, rows)
    variants[DAOUD], dedup[DAOUD] = dedup_voted_candidates(contrasted, gt)
    calibrated, calibration = calibrate(rows, gt, frozen, prepared, variants,
                                        tuple(zoom_variants), nested_zoom, dedup)
    variants.update(calibrated)
    for name in (DAOUD, *calibrated):
        geo[name] = geometry_metrics(variants[name], gt, quartiles, devices)
    for name, items in variants.items():
        assert {item["filename"] for item in items} == set(gt)
        for item in items:
            seed = frozen[item["id"]]
            assert all(seed[key] == item[key] for key in ("filename", "fold", "s_loc", "p_det"))
        print(name, len(items), f"Top-1 mean IoU {geo[name]['overall']['mean_iou']:.6f}", flush=True)
    quality_audit = {name: {
        field: float(np.mean([item[field] for item in items])) for field in ("q_matched_12v", "q_matched_18v")
    } for name, items in variants.items()}
    dump_pickle(GEOMETRY, {"variants": variants, "geometry": geo, "dedup": dedup,
                           "replay": prepared["replay"], "shares": prepared["shares"], "contrast": contrast,
                           "zoom_audit": zoom["audit"], "zoom_checkpoints": zoom["folds"],
                           "zoom_scopes": zoom_scope_audit, "quartile_cuts": cuts,
                           "calibration": calibration, "q_audit": quality_audit, "input_signature": prepared["signature"],
                           "conditional_zoom": {"evaluated": nested_zoom, "trigger_metric": "overall Top-1 mean IoU",
                                                "zoom_minus_sym": zoom_delta}})


def stage2_e3_path(fold):
    return OUT / f"s2_cache_e3_fold_{fold}.pkl"


def exact_requests(geometry, fold, names):
    requests = {}
    for items in geometry["variants"].values():
        for item in items:
            if item["fold"] == fold:
                filename, box = box_key(item)
                assert filename in names
                requests.setdefault((filename, box), {"filename": filename, "bbox": box, "ref_bbox": box})
    return requests


def score_stage2(fold, rows, gt):
    geometry = load_pickle(GEOMETRY)
    names = set(ordered_names_by_fold(rows)[fold])
    requests = exact_requests(geometry, fold, names)
    frozen = warm_scores(fold)
    signature = frozen["signature"]
    warm_path = E2 / f"s2_cache_e2_fold_{fold}.pkl"
    warm_hash = sha256(warm_path)
    destination = stage2_e3_path(fold)
    existing = load_pickle(destination) if destination.is_file() else {}
    local = existing.get("scores", {}) if existing.get("signature") == signature else {}
    known = {key: frozen["scores"][key] for key in requests if key in frozen["scores"]}
    reused_e2 = len(known)
    known.update({key: local[key] for key in requests if key not in known and key in local})
    missing = [key for key in requests if key not in known]
    artifact = {
        "signature": signature, "scores": known, "warm_cache_path": str(warm_path.relative_to(OUT.parent.parent)),
        "warm_cache_sha256": warm_hash, "requested": len(requests), "reused_e2": reused_e2,
        "new_exact_coordinates": len(requests) - reused_e2,
        "gpu": int(os.environ["CUDA_VISIBLE_DEVICES"]),
    }
    if not missing:
        dump_pickle(destination, artifact)
        print(f"Fold {fold}: {reused_e2} E2 warm hits, all {len(requests)} boxes scored", flush=True)
        return
    device = dfine.cuda_device()
    image_cache = {}
    dimensions = {}
    for filename in sorted({key[0] for key in missing}):
        image = cv2.cvtColor(cv2.imread(str(IMAGES / filename)), cv2.COLOR_BGR2RGB)
        w, h = gt[filename]["w"], gt[filename]["h"]
        assert image.shape[:2] == (h, w)
        image_cache[filename], dimensions[filename] = image, (w, h)
    checkpoint = torch.load(WEIGHT_DIRS["tight"] / f"fold_{fold}_ema.pt", map_location="cpu",
                            weights_only=False)
    tight = SpecialistClassifier(BACKBONE, use_pixel_ar=False, pretrained=False).to(device).eval()
    tight.load_state_dict(checkpoint["state_dict"], strict=True)
    ar_mean, ar_std = checkpoint["ar_mean"], checkpoint["ar_std"]
    del checkpoint
    checkpoint = torch.load(WEIGHT_DIRS["mask"] / f"fold_{fold}_ema.pt", map_location="cpu",
                            weights_only=False)
    mask = MultiTaskROIRefinerNet(BACKBONE, drop_rate=0.25, pretrained=False).to(device).eval()
    mask.load_state_dict(checkpoint["state_dict"], strict=True)
    del checkpoint
    for start in range(0, len(missing), 256):
        batch = missing[start:start + 256]
        items = [requests[key] for key in batch]
        p_tight = predict_probs(tight, items, image_cache, "tight", 384, ar_mean, ar_std,
                                device, hflip_tta=True)
        p_mask = predict_multitask_roi(mask, items, image_cache, dimensions, device, img_size=384,
                                       hflip_tta=True)
        assert len(batch) == len(p_tight) == len(p_mask)
        for key, pt, pm in zip(batch, p_tight, p_mask):
            prediction = float(pt), float(pm["p_cls_roi"])
            assert all(np.isfinite(p) and 0 <= p <= 1 for p in prediction)
            known[key] = prediction
        dump_pickle(destination, artifact)
        print(f"Fold {fold}: {start + len(batch)}/{len(missing)} new boxes scored", flush=True)
    assert known.keys() == requests.keys()


def combine_stage2(geometry, rows):
    scores, fold_audit, signatures = {}, {}, {}
    for fold, names in ordered_names_by_fold(rows).items():
        requests = exact_requests(geometry, fold, set(names))
        artifact = load_pickle(stage2_e3_path(fold))
        assert artifact["signature"] == stage2_signature(fold)
        assert not scores.keys() & requests.keys()
        scores.update({key: artifact["scores"][key] for key in requests})
        signatures[str(fold)] = artifact["signature"]
        fold_audit[str(fold)] = {key: value for key, value in artifact.items()
                                 if key not in ("scores", "signature")}
    dump_pickle(OUT / "s2_cache_e3.pkl", {"signatures": signatures, "scores": scores, "folds": fold_audit})
    return scores, fold_audit


def evaluate(rows, gt, jobs):
    geometry = load_pickle(GEOMETRY)
    scores, stage2_audit = combine_stage2(geometry, rows)
    frozen = frozen_candidates(rows)
    champion = load_pickle(E2_GEOMETRY)["groups"][DECOUPLED]
    for fold in FOLDS:
        warm = warm_scores(fold)
        scores.update({key: value for key, value in warm["scores"].items() if key not in scores})
    variants, base_keys, champion_keys = reference_variants(frozen, champion, scores)
    replay = assert_replay(variants, gt)
    for name, items in geometry["variants"].items():
        for mode in MODES:
            key = f"{name}/{mode}"
            variants[key] = (*make_emissions(items, scores, mode), {"geometry": name, "mode": mode})
    buckets, _ = audit_buckets(rows, gt)
    group_index, group_weights, strata = bootstrap_weights(rows)
    assert group_weights.shape == (5000, 625)
    inputs = gt, ordered_names_by_fold(rows), group_index, group_weights, buckets
    with threadpool_limits(limits=1), ProcessPoolExecutor(
        max_workers=jobs, mp_context=mp.get_context("fork"), initializer=initialize_metrics, initargs=(inputs,)
    ) as pool:
        computed = {name: (result, boots) for name, result, boots in pool.map(metric_job, variants.items())}
    results = {}
    for name in geometry["variants"]:
        results[name] = {}
        for mode in MODES:
            result, boots = computed[f"{name}/{mode}"]
            comparisons = {}
            for reference in (base_keys[mode], champion_keys[mode]):
                ref, ref_boots = computed[reference]
                comparisons[reference] = paired_stats(result, ref, boots, ref_boots)
            results[name][mode] = {**result, "comparisons": comparisons}
    references = {name: computed[name][0] for name in EXPECTED}
    for name, expected in EXPECTED.items():
        assert round(references[name]["ult"]["score_100"], 3) == expected
    audit = {key: value for key, value in geometry.items() if key != "variants"}
    dump_pickle(OUT / "e3_evaluation.pkl", {
        "variants": results, "references": references, "reference_replays": replay,
        "stage2": stage2_audit, "bootstrap": {"resamples": B, "groups": len(set(group_index.values())),
                                           "seed": SEED, "strata_fold_class": strata},
        "n_images": len(rows), "n_folds": len(FOLDS), **audit,
    })


if __name__ == "__main__":
    main()
