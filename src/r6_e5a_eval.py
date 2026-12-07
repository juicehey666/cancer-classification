#!/usr/bin/env python3
"""Build E5-A geometry, replay frozen references, and evaluate exact-box scores."""
import argparse
import json

from r6_e5a_geometry import CALIBRATION, GEOMETRY_PATH, STANDALONE, build
from r6_e5a_isolation import OUT, ROOT, sha256, write_json
from r6_e5a_metrics import compare, compute
from r6_e5a_stage2 import BRANCHES, collect, score_fold

import numpy as np
import pandas as pd

from eval_official import eval_ultralytics_native
from r6_e1_calibration_and_ranking import BASE, confidence_arrays, prediction_map
from r6_e2_train_dfine import dump_pickle, split_data
from r6_e4_radiomics_and_eval import MODES, emissions, frozen_tables, key, reference_probs, triparadigm
from r6_e4_run import FOLDS, GEOMETRIES, load_pickle
from r6_e4v2_eval import EXPECTED, fusions

E3C, E3A = GEOMETRIES
CHAMPION = "E4v2_Champion"
E4_FORMULA = "E4v2ab_Det60_All4S2_40"
APPROVED = "Det60_All4S2_40"
LOCALIZATION = "FrozenOldS2"
REFERENCE = "reference"
Q24 = "q_matched_24v"
BETA1 = "cmSafeDual_beta1.0"
BETA075 = "cmSafeDual_beta0.75"
E4V2 = ROOT / "outputs/r6_e4v2"
ROUNDED = {**EXPECTED, (CHAMPION, BETA075): 85.464, (CHAMPION, BETA1): 85.429, (CHAMPION, "1Cls"): 79.968}


def replay(rows, gt):
    tables = frozen_tables(rows)
    champ = tables[E3C].copy()
    raw = load_pickle(ROOT / "outputs/r6_e2/cache_views_dfinel.pkl")["raw"]
    champ["p_det_r5ab"] = champ["p_det"]
    champ["p_det_tri"], _ = triparadigm(champ, gt, raw)
    e3_hash = sha256(ROOT / "outputs/r6_e3/geometry_e3.pkl")
    compliance = json.loads((OUT / "compliance_audit.json").read_text())
    for branch in ("cnx", "swin"):
        scores = {}
        for fold in FOLDS:
            path = E4V2 / f"{branch}_scores_fold_{fold}.pkl"
            prior = load_pickle(path)
            expected = compliance["upstream_checkpoints"][branch][str(fold)]["sha256"]
            assert (prior["fold"], prior["branch"], prior["geometry_sha256"],
                    prior["checkpoint_sha256"], prior["hflip_tta"]) == (fold, branch, e3_hash, expected, True)
            assert not set(prior["scores"]).intersection(scores)
            scores.update(prior["scores"])
        champ[BRANCHES[branch]] = [scores[key(item)]["prob"] for item in champ.to_dict("records")]
    probabilities = {name: reference_probs(name, table) for name, table in tables.items()}
    tables[CHAMPION] = champ
    probabilities[CHAMPION] = fusions(champ)[E4_FORMULA]
    frozen = json.loads((E4V2 / "frozen_replay.json").read_text())
    frozen_champ = json.loads((E4V2 / "e4v2_results.json").read_text())["detection"][E3C][E4_FORMULA]
    tasks, values = [], {}
    for name, table in tables.items():
        for mode in MODES:
            data = emissions(table, probabilities[name], mode, frozen=name == BASE)
            score = eval_ultralytics_native(gt, prediction_map(table, gt, *data))["score_100"]
            expected = ROUNDED.get((name, mode))
            prior_score = (frozen_champ[mode]["ult"]["score_100"] if name == CHAMPION
                           else frozen[name][mode]["score"])
            assert abs(score - prior_score) < 1e-12, (name, mode, score, prior_score)
            if expected is not None:
                assert round(score, 3) == expected, (name, mode, score, expected)
            values.setdefault(name, {})[mode] = {"score": score, "expected_rounded": expected,
                                                 "frozen_full_precision_score": prior_score}
            print(f"Replayed {name} / {mode} = {score:.9f}", flush=True)
            tasks.append(((name, REFERENCE, mode), data))
    assert sum(value["expected_rounded"] is not None for ref in values.values() for value in ref.values()) == 9
    write_json(OUT / "frozen_replay.json", values)
    return tables, tasks, values


def references_for(mode, geometry):
    e3 = E3C if geometry.endswith(CALIBRATION) else E3A
    matched = [(BASE, mode), (e3, mode), (CHAMPION, mode)]
    if mode != "1Cls":
        matched.extend([(BASE, BETA1), (e3, BETA075), (CHAMPION, BETA075)])
    return list(dict.fromkeys(matched))


def evaluation_tasks(tables, tasks, geometry, scores):
    for name, items in geometry["variants"].items():
        table = pd.DataFrame(items)
        keys = [key(item) for item in items]
        for branch, column in BRANCHES.items():
            table[column] = [scores[branch][entry] for entry in keys]
        tables[name] = table
        stages = table[list(BRANCHES.values())].to_numpy()
        probabilities = {
            APPROVED: 0.6 * table["p_det_tri_bag"].to_numpy() + 0.4 * stages.mean(axis=1),
            LOCALIZATION: 0.5 * table["p_det_r5ab"].to_numpy() + 0.5 * stages[:, :2].mean(axis=1),
        }
        for formula, p in probabilities.items():
            assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
            fields = ["q_bal3", Q24] if name == geometry["q24_control_geometry"] else ["q_bal3"]
            for field in fields:
                label = formula + ("_q24" if field == Q24 else "")
                for mode, config in MODES.items():
                    data = confidence_arrays(p, table["s_loc"].to_numpy(), np.sqrt(table[field].to_numpy()), *config)
                    tasks.append(((name, label, mode), data))
    assert len(tasks) == 54


def evaluate(rows, gt, jobs):
    tables, tasks, replayed = replay(rows, gt)
    geometry = load_pickle(GEOMETRY_PATH)
    scores, stage2 = collect(geometry, rows)
    evaluation_tasks(tables, tasks, geometry, scores)
    measurements, bootstrap = compute(tables, tasks, gt, rows, jobs)
    references, results = {}, {}
    for (name, formula, mode), (value, _) in measurements.items():
        if formula == REFERENCE:
            assert abs(value["ult"]["score_100"] - replayed[name][mode]["score"]) < 1e-12
            references.setdefault(name, {})[mode] = value
            continue
        sample = measurements[name, formula, mode]
        pairs = {f"{ref}/{ref_mode}": compare(sample, measurements[ref, REFERENCE, ref_mode])
                 for ref, ref_mode in references_for(mode, name)}
        if formula.endswith("_q24"):
            pairs["q_bal3_same_geometry_and_formula"] = compare(sample, measurements[name, formula[:-4], mode])
        results.setdefault(name, {}).setdefault(formula, {})[mode] = {**value, "comparisons": pairs}
    dump_pickle(OUT / "paired_bootstrap.pkl",
                {"iou_thresholds": np.linspace(0.5, 0.95, 10), "classes": ("benign", "malignant"),
                 "samples": {entry: draws for entry, (_, draws) in measurements.items()}, "settings": bootstrap})
    result = {
        "references": references, "frozen_replay": replayed, "detection": results,
        "standalone": geometry["standalone"], "geometry": geometry["geometry"],
        "bias_calibration": geometry["calibration"], "q24_control_geometry": geometry["q24_control_geometry"],
        "bootstrap": bootstrap, "stage2_exact_boxes": {"folds": stage2, "total_unique": len(next(iter(scores.values())))},
        "dataset": {"images": len(rows), "groups": 625, "folds": len(FOLDS), "frozen_seed_boxes": geometry["seeds"]},
        "training": json.loads((OUT / "run_meta.json").read_text()),
        "input_view_sha256": geometry["input_view_sha256"],
        "seed_initialization": geometry["seed_audit"],
    }
    write_json(OUT / "e5a_results.json", result)
    report(result)
    report_summary(result)


def report(result):
    smoke = result["training"]["smoke"]
    probe = smoke["fixed_train_probe"]
    geo = result["geometry"]
    lines = [
        "# Innovation E5-A", "",
        "Dataset A includes 637 images in 625 duplicate-isolated groups. Seed 20270 plus fold was used for each "
        "independent D-FINE-L run. Each run used its fixed epoch-80 EMA. The eight randomly initialized head "
        "tensors had disjoint hashes across the two seed sets. Seven score biases use the native constant "
        "initialization.", "",
        f"Fold 0 fixed-input smoke loss fell from {probe['before']:.4f} to {probe['after']:.4f} over two epochs. "
        f"The shuffled augmented epoch means were {smoke['history'][0]['loss']:.4f} and "
        f"{smoke['history'][1]['loss']:.4f}. Peak reserved memory was "
        f"{smoke['peak_reserved_vram_bytes'] / 2**30:.2f} GiB. FDR extraction passed at 576, 640 and 704 pixels.", "",
        "## Standalone D-FINE", "",
        "| Detector | Misses (all / malignant) | E2 malignant misses recovered | Mean IoU | Median IoU | ≥0.85 / ≥0.90 / ≥0.95 | ROC-AUC | PR-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in STANDALONE:
        values = result["standalone"][name]
        g = values["top_localization"]
        top, mal = g["overall"], g["malignant"]
        matched = values["classification_common_top1_matched"]
        high = " / ".join(str(v["count"]) for v in top["iou_thresholds"].values())
        lines.append(f"| {name} | {top['misses_iou_lt_0.50']} / {mal['misses_iou_lt_0.50']} | "
                     f"{len(values['recovered_e2_malignant_misses'])} of 5 | {top['mean_iou']:.4f} | "
                     f"{top['median_iou']:.4f} | {high} | {matched['roc_auc']:.4f} | "
                     f"{matched['pr_auc_average_precision']:.4f} |")
    n = result["standalone"][STANDALONE[0]]["classification_common_top1_matched"]["n"]
    lines.extend(["", f"AUCs use the common cohort of {n} images where all three top-1 boxes had IoU ≥ 0.50 and "
                  "a qualifying raw 640 view. PR-AUC is average precision. JSON includes each detector's own "
                  "matched cohort and the benign, malignant and Q1–Q4 threshold counts.", "",
                  "## Geometry and nested calibration", "",
                  "The three fusion laws use the same frozen R5ab seeds and localization scores. At each calibration "
                  "fold the four pixel offsets are half the median signed residual of matched top-1 OOF boxes from the "
                  "other four folds. Candidate generation and NMS use the resulting boxes and frozen localization scores. "
                  "Calibration uses the existing fivefold detector fits, so the detectors producing the other folds’ "
                  "OOF boxes can have trained on the fold held out of the calibration fit.", "",
                  "| Geometry | Final candidates | Top-1 mean IoU | Top-1 malignant misses | Top-1 ≥0.95 |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for name, g in geo.items():
        o = g["top_localization"]["overall"]
        m = g["top_localization"]["malignant"]
        lines.append(f"| {name} | {g['nms']['candidates_after']} | {o['mean_iou']:.5f} | "
                     f"{m['misses_iou_lt_0.50']} | {o['iou_thresholds']['0.95']['count']} |")
    lines.extend(["", f"The unweighted q24 control uses `{result['q24_control_geometry']}`, which had the highest "
                  "top-1 mean IoU among the six prespecified geometries.", "",
                  "## Frozen reference replay", "",
                  "| Reference | cmSafeDual β=1 | cmSafeDual β=0.75 | 1Cls |",
                  "| --- | ---: | ---: | ---: |"])
    for name, modes in result["frozen_replay"].items():
        row = " | ".join(f"{modes[mode]['score']:.6f}" for mode in MODES)
        lines.append(f"| {name} | {row} |")
    lines.extend(["", "## Full detection evaluation", "",
                  f"Four fold-matched Stage 2 branches scored {result['stage2_exact_boxes']['total_unique']} unique "
                  "final boxes with horizontal flip TTA. Each comparison uses the same 5,000 bootstrap draws, "
                  "stratified by fold and class. Brackets show paired percentile intervals for official score deltas. "
                  "The JSON includes corresponding COCO intervals, AP by class and IoU, five fold scores and win counts, "
                  "quartiles, resolution buckets, confusion matrices, Best-F1 precision and recall, and secondary emissions. "
                  "The intervals and bootstrap p-values are unadjusted for the ablation grid.",
                  "", "| Geometry | Probability formula | Mode | Official | COCO | Δ R5ab [95% CI] | Δ matched E3 [95% CI] | Δ E4-v2 [95% CI] |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for geometry, formulas in result["detection"].items():
        for formula, modes in formulas.items():
            for mode, values in modes.items():
                refs = references_for(mode, geometry)[:3]
                deltas = []
                for ref, ref_mode in refs:
                    delta = values["comparisons"][f"{ref}/{ref_mode}"]["official"]["score_100"]
                    lo, hi = delta["ci95"]
                    deltas.append(f"{delta['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                lines.append(f"| {geometry} | {formula} | {mode} | {values['ult']['score_100']:.3f} | "
                             f"{values['coco']['score_100']:.3f} | " + " | ".join(deltas) + " |")
    (OUT / "e5a_report.md").write_text("\n".join(lines) + "\n")


def report_summary(result):
    bagged = result["standalone"][STANDALONE[-1]]
    g = bagged["top_localization"]
    auc = bagged["classification_common_top1_matched"]
    best_name, best = max(((name, formulas[APPROVED][BETA075]) for name, formulas in result["detection"].items()),
                          key=lambda item: item[1]["ult"]["score_100"])
    comparison = best["comparisons"][f"{CHAMPION}/{BETA075}"]
    delta = comparison["official"]["score_100"]
    lo, hi = delta["ci95"]
    text = [
        "# E5-A quantitative summary", "",
        f"- Two-seed standalone D-FINE recovered {len(bagged['recovered_e2_malignant_misses'])} of E2's five "
        f"malignant misses. It had {g['overall']['misses_iou_lt_0.50']} total misses and "
        f"{g['malignant']['misses_iou_lt_0.50']} malignant misses at IoU 0.50. Mean top-1 IoU was "
        f"{g['overall']['mean_iou']:.4f}. On {auc['n']} common matched lesions the ROC-AUC was "
        f"{auc['roc_auc']:.4f} and PR-AUC was {auc['pr_auc_average_precision']:.4f}.",
        f"- The highest observed E5-A score with the approved four-branch formula at β=0.75 was "
        f"{best['ult']['score_100']:.3f} for `{best_name}`. The delta versus E4-v2 Champion was "
        f"{delta['delta']:+.3f} points, with paired 95% CI [{lo:+.3f}, {hi:+.3f}] and "
        f"{comparison['fold_win_count']}/5 fold wins.",
        f"- All nine specified replay assertions passed. The four Stage 2 branches covered "
        f"{result['stage2_exact_boxes']['total_unique']} unique exact boxes.",
    ]
    (OUT / "e5a_summary.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--geometry", action="store_true")
    actions.add_argument("--stage2-fold", type=int, choices=FOLDS)
    actions.add_argument("--evaluate", action="store_true")
    actions.add_argument("--replay-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    rows, gt = split_data()
    if args.geometry:
        build(rows, gt)
    elif args.stage2_fold is not None:
        score_fold(args.stage2_fold, load_pickle(GEOMETRY_PATH), rows, gt)
    elif args.replay_only:
        replay(rows, gt)
    else:
        evaluate(rows, gt, args.jobs)
