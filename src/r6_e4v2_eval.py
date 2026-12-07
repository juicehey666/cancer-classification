"""Frozen replay, standalone lesion audit, and paired detection evaluation."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import multiprocessing as mp

import cv2
import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits

from eval_official import eval_ultralytics_native
from r6_e1_calibration_and_ranking import (
    BASE, B, SEED, OfficialAP, ap_summary, bootstrap_weights, evaluate_variant, initialize_workers,
    label_candidates, paired_stats, prediction_map,
)
from r6_e4_radiomics_and_eval import (
    MODES, branch_metrics, emissions, frozen_tables, key, reference_probs, triparadigm,
)
from r6_e4_run import FOLDS, GEOMETRIES, ROOT, dump_pickle, load_pickle, split_data, write_json
from r6_e4v2_audit import BACKBONES, OUT, sha256

CHAMPION, SYMMETRIC = GEOMETRIES
EXPECTED = {
    (BASE, "cmSafeDual_beta1.0"): 84.044, (BASE, "1Cls"): 78.933,
    (SYMMETRIC, "cmSafeDual_beta0.75"): 85.043, (SYMMETRIC, "1Cls"): 79.079,
    (CHAMPION, "cmSafeDual_beta0.75"): 85.433, (CHAMPION, "1Cls"): 79.692,
}
LESION_BRANCHES = ("p_det_r5ab", "p_det_tri", "p_tight_old", "p_mask_old", "p_e4a_v1",
                   "p_e4v2a_cnx", "p_e4v2b_swin", "p_e4v2ab_mean")


def replay(tables, gt):
    frozen = json.loads((ROOT / "outputs/r6_e4/frozen_replay.json").read_text())
    results = {}
    for name, table in tables.items():
        p = reference_probs(name, table)
        for mode in MODES:
            predictions = prediction_map(table, gt, *emissions(table, p, mode, frozen=name == BASE))
            score = eval_ultralytics_native(gt, predictions)["score_100"]
            expected = EXPECTED.get((name, mode))
            frozen_score = frozen[name][mode]["score"]
            assert abs(score - frozen_score) < 1e-12, (name, mode, score, frozen_score)
            if expected is not None:
                assert round(score, 3) == expected, (name, mode, score, expected)
            results.setdefault(name, {})[mode] = {
                "score": score, "frozen_full_precision_score": frozen_score,
                "expected_rounded": expected, "asserted": expected is not None,
            }
            print(f"Frozen {name} / {mode} = {score:.12f}", flush=True)
    assert sum(m["asserted"] for modes in results.values() for m in modes.values()) == len(EXPECTED)
    write_json(OUT / "frozen_replay.json", results)
    return results


def lesion_audit(table, gt, labels, top):
    y = labels[top]
    wide = np.array([(gt[fn]["w"], gt[fn]["h"]) == (768, 576) for fn in table.filename[top]])
    assert (len(y), int(y.sum()), int(y[wide].sum())) == (637, 138, 67)
    metrics, errors = {}, {}
    for name in LESION_BRANCHES:
        p = table[name].to_numpy()[top]
        assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
        precision, recall, thresholds = precision_recall_curve(y, p)
        f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1]).clip(1e-15)
        best = np.flatnonzero(f1 == f1.max())[-1]
        pred = p >= .5
        errors[name] = pred != y
        metrics[name] = {**branch_metrics(y, p, wide), "fp_at_0.5": int((pred & (y == 0)).sum()),
                         "fn_at_0.5": int((~pred & (y == 1)).sum()), "best_f1": float(f1[best]),
                         "fraction_abs_logit_ge_4_2": float(((p <= expit(-4.2)) | (p >= expit(4.2))).mean()),
                         "best_f1_threshold": float(thresholds[best])}
    pairwise = {}
    for a, b in combinations(LESION_BRANCHES, 2):
        ea, eb = errors[a], errors[b]
        shared, union = int((ea & eb).sum()), int((ea | eb).sum())
        pairwise[f"{a} / {b}"] = {"jaccard": shared / union if union else 1.0, "both": shared,
                                   "a_only": int((ea & ~eb).sum()), "b_only": int((eb & ~ea).sum())}
    return {"lesions": len(y), "malignant": int(y.sum()), "malignant_768x576": int(y[wide].sum()),
            "metrics": metrics, "error_overlap": pairwise}


def fusions(table):
    d, tri, tight, mask, cnx, swin = (table[name].to_numpy() for name in
                                    ("p_det_r5ab", "p_det_tri", "p_tight_old", "p_mask_old",
                                     "p_e4v2a_cnx", "p_e4v2b_swin"))
    dual = (cnx + swin) / 2
    all4 = (tight + mask + cnx + swin) / 4
    clean3 = (tight + cnx + swin) / 3
    assert all(((0 < p) & (p < 1)).all() for p in (tri, tight, cnx, swin))
    return {
        "E4v2a_CNX_ReplaceS2": .5 * d + .5 * cnx,
        "E4v2b_Swin_ReplaceS2": .5 * d + .5 * swin,
        "E4v2ab_NewDualAnat_ReplaceOld": .5 * d + .5 * dual,
        "E4v2ab_NewDualAnat_TriPdet": .5 * tri + .5 * dual,
        "E4v2ab_All4S2_Equal": .5 * d + .5 * all4,
        "E4v2ab_All4S2_TriPdet": .5 * tri + .5 * all4,
        "E4v2ab_Clean3S2_NoOldMask_TriPdet": .5 * tri + .5 * clean3,
        "E4v2ab_LogitEqual_Clean3S2_TriPdet": expit(
            .5 * logit(tri) + .5 * (logit(tight) + logit(cnx) + logit(swin)) / 3),
        "E4v2ab_Det60_Clean3S2_40": .6 * tri + .4 * clean3,
        "E4v2ab_Det60_All4S2_40": .6 * tri + .4 * all4,
    }


def stratify_subgroups(rows, gt):
    resolution, quartile = defaultdict(list), defaultdict(list)
    area = {fn: rec["gts"][0]["bbox"][2] * rec["gts"][0]["bbox"][3] for fn, rec in gt.items()}
    cuts = np.quantile(list(area.values()), [.25, .5, .75])
    for row in rows:
        fn = row["filename"]
        resolution[row["res_bucket"]].append(fn)
        quartile[f"Q{np.searchsorted(cuts, area[fn], side='left') + 1}"].append(fn)
    assert len(resolution) == 5 and len(quartile) == 4
    return {"resolution": resolution, "size_quartile": quartile}, cuts.tolist()


_WORKER_DATA = None


def init_metrics(data):
    global _WORKER_DATA
    _WORKER_DATA = data


def measure(task):
    (name, variant, mode), scores = task
    tables, scorers, gt, fold_images, group_index, weights, subgroups = _WORKER_DATA
    table, scorer = tables[name], scorers[name]
    initialize_workers((table, gt, scorer, fold_images, group_index, weights))
    result, bootstrap = evaluate_variant(scores)
    result["alt_above"] = result["secondary_predictions_at_operating_points_before_max_det"]
    curves = scorer.evaluate(*scores, scorer.images, with_curves=True)
    idx = np.searchsorted(curves[10], result["ult"]["best_f1_conf"])
    assert curves[10][idx] == result["ult"]["best_f1_conf"]
    p, r = curves[7][:, idx], curves[8][:, idx]
    result["pr_at_exact_best_f1"] = {
        cls: {"precision": float(precision), "recall": float(recall)}
        for cls, precision, recall in (("macro", p.mean(), r.mean()),
                                       ("benign", p[0], r[0]), ("malignant", p[1], r[1]))
    }
    result["subgroups"] = {
        dimension: {label: ap_summary(scorer.evaluate(*scores, sorted(images)))
                    for label, images in sorted(buckets.items())}
        for dimension, buckets in subgroups.items()
    }
    print(f"{name} / {variant} / {mode} = {result['ult']['score_100']:.6f}", flush=True)
    return (name, variant, mode), result, bootstrap


def reference_keys(mode, name):
    refs = [(BASE, mode), (CHAMPION, mode)]
    if mode == "cmSafeDual_beta0.75":
        refs.append((BASE, "cmSafeDual_beta1.0"))
    if mode == "cmSafeDual_beta1.0":
        refs.append((CHAMPION, "cmSafeDual_beta0.75"))
    if name == SYMMETRIC:
        refs.append((SYMMETRIC, mode))
    return refs


def evaluate(rows, gt, tables, replayed, jobs):
    raw = load_pickle(ROOT / "outputs/r6_e2/cache_views_dfinel.pkl")["raw"]
    archives = {"p_e4a_v1": load_pickle(ROOT / "outputs/r6_e4/s2_e4a_fullimg.pkl")["scores"]}
    geometry_sha = sha256(ROOT / "outputs/r6_e3/geometry_e3.pkl")
    exact = {name: {key(item) for item in tables[name].to_dict("records")} for name in GEOMETRIES}
    exact_union = set().union(*exact.values())
    for branch, column in (("cnx", "p_e4v2a_cnx"), ("swin", "p_e4v2b_swin")):
        cache = load_pickle(OUT / BACKBONES[branch]["score_cache"])
        assert cache["epochs"] == 16 and cache["hflip_tta"] and cache["geometries"] == GEOMETRIES
        assert cache["geometry_sha256"] == geometry_sha and set(cache["checkpoints"]) == set(FOLDS)
        assert cache["scores"].keys() == exact_union
        archives[column] = cache["scores"]
    tasks, lesions, tri_matches, scorers = [], {}, {}, {}
    for name, table in tables.items():
        labels, ious, top, _ = label_candidates(table, gt)
        scorers[name] = OfficialAP(table, gt, ious)
        probabilities = {"reference": reference_probs(name, table)}
        if name != BASE:
            table["p_det_r5ab"] = table.p_det
            table["p_det_tri"], tri_matches[name] = triparadigm(table, gt, raw)
            keys = [key(item) for item in table.to_dict("records")]
            for column, scores in archives.items():
                table[column] = [scores[k]["prob"] for k in keys]
            table["p_e4v2ab_mean"] = .5 * (table.p_e4v2a_cnx + table.p_e4v2b_swin)
            lesions[name] = lesion_audit(table, gt, labels, top)
            probabilities.update(fusions(table))
        for variant, p in probabilities.items():
            for mode in MODES:
                tasks.append(((name, variant, mode), emissions(table, p, mode, frozen=name == BASE)))

    assert len(tasks) == 69
    group_index, weights, strata = bootstrap_weights(rows)
    assert B == 5000 and SEED == 2026 and weights.shape == (5000, 625)
    fold_images = {fold: [r["filename"] for r in rows if int(r["fold"]) == fold] for fold in FOLDS}
    subgroups, cuts = stratify_subgroups(rows, gt)
    data = (tables, scorers, gt, fold_images, group_index, weights, subgroups)
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("fork"),
                             initializer=init_metrics, initargs=(data,)) as pool:
        measured = {key: (value, boot) for key, value, boot in pool.map(measure, tasks)}
    references, results = {}, {}
    for (name, variant, mode), (value, boot) in measured.items():
        if variant == "reference":
            assert abs(value["ult"]["score_100"] - replayed[name][mode]["score"]) < 1e-12
            references.setdefault(name, {})[mode] = value
            continue
        comparisons = {}
        for ref_name, ref_mode in reference_keys(mode, name):
            ref, ref_boot = measured[ref_name, "reference", ref_mode]
            comparisons[f"{ref_name}/{ref_mode}"] = paired_stats(value, ref, boot, ref_boot)
        results.setdefault(name, {}).setdefault(variant, {})[mode] = {**value, "comparisons": comparisons}

    assert all(len(variants) == 10 for variants in results.values())
    dump_pickle(OUT / "paired_bootstrap.pkl", {k: boot for k, (_, boot) in measured.items()})
    write_json(OUT / "e4v2_results.json", {
        "references": references, "replay": replayed, "detection": results, "classification": lesions,
        "n_images": len(rows), "dfinel_matches_by_view_count": tri_matches,
        "prediction_coverage": {"unique_exact_boxes_per_branch": len(exact_union),
                                "unique_exact_boxes_by_geometry": {n: len(k) for n, k in exact.items()},
                                "ema_epochs": 16, "hflip_tta": True},
        "training": {
            branch: {"smoke": json.loads((OUT / f"{branch}_smoke_fold_0.json").read_text()),
                     "folds": [json.loads((OUT / f"{branch}_final_fold_{fold}.json").read_text())
                               for fold in FOLDS]} for branch in BACKBONES
        },
        "classification_cohort": "Highest-s_loc candidate with GT IoU >= 0.50 per image",
        "classification_best_f1": "Malignant-class F1. Highest observed score threshold on ties.",
        "bootstrap": {"resamples": B, "groups": 625, "seed": SEED, "strata": strata,
                      "method": "Paired COCO-101 weighted AP with groups stratified by fold and class"},
        "oof_fusion_tuning": False, "gt_area_quartile_cutpoints": cuts,
        "subgroup_counts": {
            dimension: {label: {"images": len(images), "malignant": sum(gt[fn]["gts"][0]["cls"] for fn in images)}
                        for label, images in buckets.items()} for dimension, buckets in subgroups.items()
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("replay", "evaluate"))
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows, gt = split_data()
    tables = frozen_tables(rows)
    replayed = replay(tables, gt)
    if args.phase == "evaluate":
        with threadpool_limits(limits=1):
            evaluate(rows, gt, tables, replayed, args.jobs)


if __name__ == "__main__":
    main()
