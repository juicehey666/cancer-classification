"""Evaluate both AP protocols on common fold/class-stratified group draws."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

from r6_e5a_upstream import dfine

import numpy as np
from threadpoolctl import threadpool_limits
from ultralytics.utils.metrics import compute_ap

from eval_det import AP_IOU_THRS
from r6_e1_calibration_and_ranking import (
    B, MAX_DET, MIN_CONF, SEED, OfficialAP, bootstrap_weights, label_candidates, prediction_map,
)
from r6_e4v2_eval import init_metrics, measure, stratify_subgroups
from stat_inference import RECALL_PTS, precompute_class_detections

_WORKERS = None


def native_detections(scorer, classes, scores, group_index):
    """Keep native per-image localization matches fixed under group replication."""
    lengths, correct, confidence, labels, target, groups = [], [], [], [], [], []
    for fn, (positions, actual) in scorer.images.items():
        confidence_flat = scores[positions].ravel()
        order = np.argsort(-confidence_flat, kind="stable")[:MAX_DET]
        order = order[confidence_flat[order] >= MIN_CONF]
        emitted = classes[positions].ravel()[order]
        overlaps = np.where(emitted == actual, scorer.ious[positions[order // scores.shape[1]]], -1)
        matches = np.zeros((len(order), len(AP_IOU_THRS)), dtype=bool)
        for j, threshold in enumerate(AP_IOU_THRS):
            eligible = np.flatnonzero(overlaps >= threshold)
            if len(eligible):
                # Match eval_ultralytics_native, including its reversal on equal-IoU ties.
                winner = eligible[overlaps[eligible].argsort()[-1]]
                matches[winner, j] = True
        lengths.append(len(order))
        correct.append(matches)
        confidence.append(confidence_flat[order])
        labels.append(emitted)
        target.append(actual)
        groups.append(group_index[fn])
    lengths = np.array(lengths)
    return (lengths, np.cumsum(lengths) - lengths, np.concatenate(correct), np.concatenate(confidence),
            np.concatenate(labels), np.asarray(target), np.asarray(groups))


def native_ap(precomputed, weights):
    lengths, starts, correct, conf, labels, target, groups = precomputed
    images = np.repeat(np.arange(len(groups)), weights[groups])
    lens = lengths[images]
    starts_in_draw = np.cumsum(lens) - lens
    indices = np.repeat(starts[images] - starts_in_draw, lens) + np.arange(lens.sum())
    order = indices[np.argsort(-conf[indices])]
    gt_count = np.bincount(target[images], minlength=2)
    grid = np.zeros((2, len(AP_IOU_THRS)))
    for cls in (0, 1):
        index = order[labels[order] == cls]
        if len(index):
            tp = np.cumsum(correct[index], axis=0)
            precision = tp / np.arange(1, len(tp) + 1)[:, None]
            recall = tp / (gt_count[cls] + 1e-16)
            grid[cls] = [compute_ap(r, p)[0] for r, p in zip(recall.T, precision.T)]
    return grid


def coco_ap(precomputed, weights):
    grid = np.zeros((2, len(AP_IOU_THRS)))
    for cls, (groups, tp, fp, gt) in enumerate(precomputed):
        counts = weights[groups]
        eligible = counts > 0
        if not eligible.any():
            continue
        mult = counts[eligible, None]
        tp_cum = np.cumsum(tp[eligible] * mult, axis=0)
        fp_cum = np.cumsum(fp[eligible] * mult, axis=0)
        recall = np.vstack([np.zeros(10), tp_cum / (gt @ weights), np.ones(10)])
        precision = np.vstack([np.zeros(10), tp_cum / (tp_cum + fp_cum), np.zeros(10)])
        envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
        grid[cls] = [p[np.searchsorted(r, RECALL_PTS, side="left")].mean() for r, p in zip(recall.T, envelope.T)]
    return grid


def summarize_grid(grid):
    mean = grid.mean(axis=(-2, -1))
    map50 = grid[..., :, 0].mean(axis=-1)
    mal50 = grid[..., 1, 0]
    result = {
        "score_100": 75 * mean + 15 * map50 + 10 * mal50, "mAP50_95": mean,
        "ben_AP50_95": grid[..., 0, :].mean(axis=-1), "mal_AP50_95": grid[..., 1, :].mean(axis=-1),
        "mAP50": map50, "ben_AP50": grid[..., 0, 0], "mal_AP50": mal50,
    }
    for index, threshold in enumerate(AP_IOU_THRS):
        if index >= 7:
            label = f"{threshold:.2f}"
            result[f"mAP@{label}"] = grid[..., :, index].mean(axis=-1)
            result[f"BenAP@{label}"] = grid[..., 0, index]
            result[f"MalAP@{label}"] = grid[..., 1, index]
    return result


def initialize(data, weights):
    global _WORKERS
    _WORKERS = (data, weights)
    init_metrics(data)


def worker(task):
    (name, formula, mode), (classes, scores) = task
    data, weights = _WORKERS
    tables, scorers, gt, _, group_index, _, _ = data
    key, measurement, _ = measure(task)
    pm = prediction_map(tables[name], gt, classes, scores)
    native = native_detections(scorers[name], classes, scores, group_index)
    coco = [precompute_class_detections(gt, pm, group_index, cls, min_conf=MIN_CONF, max_det=MAX_DET)
            for cls in (0, 1)]
    draws = {}
    unit = np.ones(weights.shape[1], dtype=int)
    for protocol, points, prepared, calculate in (
        ("official", measurement["ult"], native, native_ap), ("coco", measurement["coco"], coco, coco_ap),
    ):
        unweighted = calculate(prepared, unit)
        expected = np.array([[points["ap_by_iou"][f"{t:.2f}"][name] for t in AP_IOU_THRS]
                             for name in ("benign", "malignant")])
        np.testing.assert_allclose(unweighted, expected, rtol=0, atol=1e-12)
        draws[protocol] = np.array([calculate(prepared, sample) for sample in weights])
    print(f"Finished {B} paired draws for {name} / {formula} / {mode}", flush=True)
    return key, measurement, draws


def compute(tables, tasks, gt, rows, jobs):
    scorers = {}
    for name, table in tables.items():
        _, overlap, _, _ = label_candidates(table, gt)
        scorers[name] = OfficialAP(table, gt, overlap)
    group_index, weights, strata = bootstrap_weights(rows)
    assert B == 5000 and SEED == 2026 and weights.shape == (5000, 625)
    folds = {fold: sorted(row["filename"] for row in rows if int(row["fold"]) == fold) for fold in range(5)}
    subgroups, cuts = stratify_subgroups(rows, gt)
    data = (tables, scorers, gt, folds, group_index, np.ones((1, 625)), subgroups)
    with threadpool_limits(limits=1):
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("fork"), initializer=initialize,
                                 initargs=(data, weights.astype(int))) as pool:
            measurements = {key: (value, draws) for key, value, draws in pool.map(worker, tasks)}
    counts = {dimension: {label: {"images": len(names),
                                  "malignant": sum(gt[fn]["gts"][0]["cls"] for fn in names)}
                          for label, names in buckets.items()} for dimension, buckets in subgroups.items()}
    return measurements, {
        "resamples": B, "groups": 625, "seed": SEED, "strata": strata,
        "replication_unit": "Duplicate-isolated groups stratified by fold and lesion class",
        "official": "Recompute native Ultralytics AP on image replicas using cached per-image matches",
        "coco": "COCO-101 AP with integer group weights",
        "confidence_interval": "Paired percentile 95%, shared draws for all variants and references",
        "area_quartile_cutpoints": cuts, "subgroup_counts": counts,
    }


def compare(candidate, reference):
    cand, cand_draws = candidate
    ref, ref_draws = reference
    paired = {}
    for protocol in ("official", "coco"):
        a, b = (summarize_grid(source[protocol]) for source in (cand_draws, ref_draws))
        fields = {}
        for metric in a:
            delta = a[metric] - b[metric]
            points = ("ult" if protocol == "official" else "coco")
            if "@" in metric:
                statistic, threshold = metric.split("@")
                category = {"mAP": "overall", "BenAP": "benign", "MalAP": "malignant"}[statistic]
                point = cand[points]["ap_by_iou"][threshold][category] - ref[points]["ap_by_iou"][threshold][category]
            else:
                point = cand[points][metric] - ref[points][metric]
            fields[metric] = {"delta": point, "ci95": np.percentile(delta, [2.5, 97.5]).tolist(),
                              "p_boot": float(min(1, 2 * min(np.mean(delta <= 0), np.mean(delta >= 0))))}
        paired[protocol] = fields
    delta = np.subtract(cand["fold_ult_scores"], ref["fold_ult_scores"])
    paired["fold_official_deltas"] = delta.tolist()
    paired["fold_win_count"] = int((delta > 1e-10).sum())
    return paired
