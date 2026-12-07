#!/usr/bin/env python3
"""Render the E3 experiment results and report under outputs/r6_e3."""

import pickle

from r6_e3_run import OUT, write_json

BASE = "BASE_R5ab"
BASE_1CLS = "BASE_R5ab_1Cls"
CHAMPION = "E2_Decoupled_VarVoting_R5abSeed_Tri18v_q18"
SYM = "E3a_SymEpistemic_VV"
MODES = ("cmSafeDual_beta1.0", "cmSafeDual_beta0.75", "1Cls")
HEADERS = ("cmSafeDual β=1.0", "cmSafeDual β=0.75", "1Cls")
EDGES = ("x1", "y1", "x2", "y2")
QUARTILES = ("Q1", "Q2", "Q3", "Q4")


def table(headers, rows):
    header = "| " + " | ".join(headers) + " |"
    rule = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    return "\n".join([header, rule, *body])


def score(result):
    return result["ult"]["score_100"]


def percent(value):
    return f"{100 * value:.2f}%" if value is not None else "—"


def metric_tables(result):
    variants, refs = result["variants"], result["references"]
    rows = [
        [BASE, f"{score(refs[BASE]):.3f}", "—", f"{score(refs[BASE_1CLS]):.3f}"],
        [CHAMPION, f"{score(refs[CHAMPION]):.3f}", f"{score(refs[CHAMPION + '_beta0.75']):.3f}",
         f"{score(refs[CHAMPION + '_1Cls']):.3f}"],
    ]
    rows += [[name, *(f"{score(modes[mode]):.3f}" for mode in MODES)] for name, modes in variants.items()]
    parts = ["## OOF official scores", "", table(("Geometry", *HEADERS), rows), "",
             "All five reference scores replayed within their specified three-decimal precision.", "",
             "## Paired bootstrap comparisons", "",
             "Each row gives the official score difference and the paired percentile 95% interval "
             "for the COCO-grid score difference. All comparisons use the same 5,000 resamples "
             "of 625 duplicate-isolated groups, stratified by fold and true class with seed 2026. "
             "The intervals are pointwise and unadjusted for the number of variants. "
             "The dual comparisons use the frozen β=1.0 R5ab reference and the β-matched E2 reference. "
             "The 1Cls comparisons use the two strict single-class references.", ""]
    for mode, header in zip(MODES, HEADERS):
        rows = []
        for name, modes in variants.items():
            row = [name]
            for comparison in modes[mode]["comparisons"].values():
                stat = comparison["score_100"]
                low, high = stat["ci95"]
                row.append(f"{stat['delta_official']:+.3f} [{low:+.3f}, {high:+.3f}]")
            rows.append(row)
        parts.extend([f"### {header}", "", table(("Geometry", "vs. R5ab", "vs. E2"), rows), ""])
    return parts


def geometry_tables(result):
    rows = []
    for method, values in result["geometry"].items():
        overall = values["overall"]
        count = result["dedup"].get(method, {}).get("removed_candidates", 0)
        rows.append([method, f"{overall['mean_iou']:.5f}",
                     percent(overall["iou_thresholds"]["0.85"]["fraction"]),
                     percent(overall["iou_thresholds"]["0.90"]["fraction"]),
                     percent(overall["iou_thresholds"]["0.95"]["fraction"]),
                     percent(values["Q1"]["iou_thresholds"]["0.90"]["fraction"]), count])
    return [
        "## Localization and post-vote NMS", "",
        "Top-1 selects the highest preserved R5ab localization score per image. "
        "Quartiles are defined by Dataset A ground-truth lesion area and used for reporting. "
        "Crop triggering uses only the predicted anchor span and localization score.", "",
        table(("Geometry", "Mean IoU", "IoU ≥ .85", "IoU ≥ .90", "IoU ≥ .95", "Q1 IoU ≥ .90",
               "NMS removals"), rows),
        "", "E3-B and bias calibration start from candidates surviving the preceding geometry's NMS. "
        "Their removals count the additional pass. The results JSON includes per-variant consensus "
        "scores and localization metrics for every size quartile and resolution bucket.", "",
    ]


def share_table(result):
    rows = [[variant, family, *(percent(values["overall_fraction"][edge]) for edge in EDGES)]
            for variant, audits in result["shares"].items()
            for family, values in audits["after_nms"]["families"].items()]
    return [
        "## Effective family weights", "",
        "Shares average across surviving candidates with a vote. An absent family contributes "
        "zero to the overall average. The JSON also reports conditional means and pre-NMS means.", "",
        table(("Geometry", "Family", *EDGES), rows), "",
    ]


def zoom_tables(result):
    audit = result["zoom_audit"]
    families = ("yv8m", "rtdetr", "dfinel")
    rows = []
    for label in ("overall", *QUARTILES):
        group = audit[label]
        rates = group["family_hit_rates"]
        scopes = group["scope_triggers"]
        rows.append([label, group["triggered_candidates"], group["triggered_images"], group["triggered_top1"],
                     scopes["Q1Q2"]["candidates"], scopes["Q1only"]["candidates"],
                     *(f"{rates[f]['matched']}/{rates[f]['views']} ({percent(rates[f]['view_match_rate'])})"
                       for f in families)])
    pairs = []
    for label in ("Q1", "Q2"):
        for family, stats in audit[label]["standalone_zoom_vs_full"].items():
            if stats["n_paired_top1"]:
                pairs.append([label, family, stats["n_paired_top1"], f"{stats['full_mean_iou']:.5f}",
                              f"{stats['zoom_mean_iou']:.5f}", f"{stats['mean_paired_delta']:+.5f}",
                              stats["full_iou90"], stats["zoom_iou90"]])
    return [
        "## Crop-zoom coverage", "",
        "The per-family denominator is two attempted crop views per triggered candidate. "
        "The Q1Q2 and Q1-only columns count the pre-specified predicted-span scopes.", "",
        table(("GT quartile", "Crops", "Images", "Top-1 crops", "Span < .165", "Span < .120",
               *families), rows), "",
        "The standalone comparison uses matched Top-1 anchors with full-image IoU ≥ 0.50 "
        "and paired full-image and zoom proposals. The shared fusion diagnostic requires at least "
        "two matched zoom families.", "",
        table(("GT quartile", "Family or fusion", "Pairs", "Full mean IoU", "Zoom mean IoU",
               "Paired difference", "Full IoU ≥ .90", "Zoom IoU ≥ .90"), pairs), "",
    ]


def calibration_tables(result):
    contrast = result["contrast"]
    rows = []
    for label, part in {"Overall": contrast["overall"], **contrast["by_edge"]}.items():
        rows.append([label, part["image_edge_pairs"], f"{part['spearman_rho']:+.5f}",
                     f"{part['within_image_edge_rank_rho']:+.5f}",
                     *(f"{part[edge]['wins']}/{part['image_edge_pairs']} "
                       f"({percent(part[edge]['strict_win_fraction'])})"
                       for edge in ("median_edge", "mean_edge"))])
    bias = []
    for fold, values in result["calibration"].items():
        stats = values["sym_bias"]["overall"]
        bias.append([fold, stats["n"], *(f"{x:+.4f}" for x in stats["median_signed_residual_px"])])
    condition = result["conditional_zoom"]
    best_zoom = max(condition["zoom_minus_sym"], key=condition["zoom_minus_sym"].get)
    decision = (f"BestZoom bias calibration ran with fold-local selection on training-fold mean IoU. "
                f"The largest pooled E3-B mean IoU change was {condition['zoom_minus_sym'][best_zoom]:+.6f} "
                f"for {best_zoom}.") if condition["evaluated"] else (
                f"The BestZoom bias diagnostic did not meet its inclusion criterion. The largest "
                f"E3-B change in mean IoU was {condition['zoom_minus_sym'][best_zoom]:+.6f} for {best_zoom}.")
    return [
        "## Daoud22 contrast audit", "",
        f"The paired audit used {contrast['top1_images']} IoU ≥ 0.50 Top-1 images in "
        f"{contrast['duplicate_isolated_groups']} groups, with all three family proposals available. "
        "The Pearson correlation of within-image-edge ranks checks whether the pooled Spearman "
        "relationship also holds across families on the same edge. Ties count separately in JSON. "
        "E3 measures the mean absolute mirrored normal gradient at offsets 1, 2 and 3 pixels "
        "after Gaussian smoothing and divides by the raw grayscale image IQR. "
        "Family contrasts are centered and divided by their within-edge population standard deviation "
        "before clipping and modulation. Zotero item AYBIJEVJ. "
        "[Daoud et al., Sensors 2022](https://doi.org/10.3390/s22186721)", "",
        table(("Edge", "Image-edge pairs", "Spearman ρ", "Within-edge rank ρ",
               "Contrast beats median", "Contrast beats mean"), rows), "",
        "## Nested edge calibration", "",
        "Each fit uses Top-1 candidates at IoU ≥ 0.50 from the four non-held-out OOF folds. "
        "The frozen fold-j detector used to generate each training proposal was itself trained "
        "on the current held-out fold k. The calibration labels and duplicate groups are isolated "
        "by outer fold, with this inherited dependence in the proposal inputs. The resolution "
        "buckets are device proxies and the JSON includes their training and held-out residuals.", "",
        table(("Held-out fold", "Training matches", *(f"Δ {edge} (px)" for edge in EDGES)), bias), "",
        decision, "",
    ]


def highlights(result):
    variants = result["variants"]
    rows = []
    for mode, label in zip(MODES, HEADERS):
        name = max(variants, key=lambda key: score(variants[key][mode]))
        metrics = variants[name][mode]
        e2 = next(value for ref, value in metrics["comparisons"].items() if ref.startswith(CHAMPION))
        delta = e2["score_100"]
        lo, hi = delta["ci95"]
        rows.append([label, name, f"{score(metrics):.3f}", f"{delta['delta_official']:+.3f}",
                     f"[{lo:+.3f}, {hi:+.3f}]"])
    geo = result["geometry"]
    best_geometry = max(variants, key=lambda name: geo[name]["overall"]["iou_thresholds"]["0.90"]["fraction"])
    current = geo[best_geometry]
    e2_geometry = geo[CHAMPION]

    def iou90(metrics, bucket):
        return percent(metrics[bucket]["iou_thresholds"]["0.90"]["fraction"])

    return [
        "## Summary", "",
        table(("Mode", "Highest-scoring variant", "Official", "Official Δ vs. E2",
               "Paired COCO Δ 95% CI"), rows), "",
        f"{best_geometry} reached Top-1 IoU ≥ 0.90 on {iou90(current, 'overall')} of all images "
        f"and {iou90(current, 'Q1')} of Q1 images. E2 reached {iou90(e2_geometry, 'overall')} "
        f"overall and {iou90(e2_geometry, 'Q1')} in Q1.", "",
    ]


def report(result):
    stage2 = result["stage2"]
    requested = sum(values["requested"] for values in stage2.values())
    warm = sum(values["reused_e2"] for values in stage2.values())
    document = [
        "# E3 zero-retrain localization", "",
        f"Dataset A only. {result['n_images']} images, {result['bootstrap']['groups']} "
        f"duplicate-isolated groups and {result['n_folds']} held-out folds. "
        f"Fold-matched Stage 2 used the Tight and BoxMask EMA classifiers with horizontal-flip TTA "
        f"on {requested:,} unique final-box coordinates, including {warm:,} exact warm-cache hits "
        f"and {requested - warm:,} newly scored coordinates. GPU inference used physical devices 0–2.", "",
    ]
    for section in (highlights, metric_tables, geometry_tables, share_table, zoom_tables, calibration_tables):
        document.extend(section(result))
    return "\n".join(document) + "\n"


def main():
    with (OUT / "e3_evaluation.pkl").open("rb") as handle:
        result = pickle.load(handle)
    write_json(OUT / "e3_results.json", result)
    (OUT / "e3_report.md").write_text(report(result))


if __name__ == "__main__":
    main()
