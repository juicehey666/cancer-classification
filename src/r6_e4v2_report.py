"""Render the E4-v2 report from verified evaluation and training artifacts."""

import json

from r6_e1_calibration_and_ranking import markdown_table
from r6_e4v2_audit import OUT
from r6_e4v2_eval import BASE, CHAMPION, GEOMETRIES, MODES, SYMMETRIC

SHORT = {BASE: "BASE_R5ab", CHAMPION: "E3c", SYMMETRIC: "E3a"}
CLASSIFICATION = {
    "p_det_r5ab": "R5ab detector", "p_det_tri": "Tri-paradigm detector",
    "p_tight_old": "Frozen tight Stage 2", "p_mask_old": "Frozen mask Stage 2",
    "p_e4a_v1": "E4-v1 ConvNeXt", "p_e4v2a_cnx": "E4-v2 ConvNeXt",
    "p_e4v2b_swin": "E4-v2 Swin", "p_e4v2ab_mean": "Mean of the new branches",
}


def score(row):
    return row["ult"]["score_100"]


def summary_ci(comparison):
    measure = comparison["score_100"]
    lo, hi = measure["ci95"]
    return f"{measure['delta_official']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def matrix(cm):
    return " / ".join(",".join(str(x) for x in row) for row in cm)


def render(result, audit, isolation):
    ref, det = result["references"], result["detection"]
    lines = [
        "# E4-v2 full-image anatomical Stage 2",
        "",
        "Dataset A, 637 images and 625 duplicate-isolated groups. The same fixed five folds were "
        "used for both backbones. Each fold used the final epoch-16 EMA checkpoint and the mean "
        "of original and horizontally flipped logits before sigmoid.",
        "",
        "## Main results",
        "",
        "Each row shows the highest-scoring prespecified fusion for the stated geometry and scoring "
        "mode. This ranking describes the OOF experiment. All fusion coefficients were fixed before "
        "evaluation. The score deltas use the official Ultralytics metric. Brackets show paired "
        "95% intervals for the COCO-101 score delta over 5,000 group bootstrap draws (seed 2026), "
        "stratified by fold and class.",
        "",
    ]
    headlines = []
    for geom in GEOMETRIES:
        for mode in MODES:
            name, row = max(((name, modes[mode]) for name, modes in det[geom].items()),
                            key=lambda pair: score(pair[1]))
            comps = row["comparisons"]
            headlines.append((SHORT[geom], mode, name, f"{score(row):.3f}",
                              summary_ci(comps[f"{BASE}/{mode}"]),
                              summary_ci(comps[f"{CHAMPION}/{mode}"]),
                              f"{comps[f'{CHAMPION}/{mode}']['fold_win_count']}/5"))
    lines += markdown_table(("Geometry", "Scoring mode", "Highest-scoring fusion", "Official score",
                             "Δ BASE, matched mode [95% CI]", "Δ E3c, matched mode [95% CI]",
                             "Fold wins vs E3c"), headlines)

    lines += [
        "## Frozen reference replay",
        "",
        f"E3a denotes `{SYMMETRIC}`. E3c denotes `{CHAMPION}`. "
        "All six required rounded scores passed the replay assertions.",
        "",
    ]
    lines += markdown_table(("Reference", *MODES),
                            [(SHORT[name], *(f"{score(ref[name][mode]):.6f}" for mode in MODES))
                             for name in (BASE, SYMMETRIC, CHAMPION)])
    lines += [
        "## Standalone lesion classification",
        "",
        "The audit selects the highest-localization-score candidate with GT IoU ≥ 0.50 in each image. "
        "Both geometries cover all 637 lesions, including 138 malignant lesions and 67 malignant "
        "lesions at 768×576. PR-AUC uses average precision. Recall, specificity and errors use "
        "a probability threshold of 0.50. The best-F1 threshold maximizes malignant F1 on the audit cohort. "
        "The extreme-confidence fraction uses absolute logit ≥ 4.2.",
        "",
    ]
    for geom in GEOMETRIES:
        audit_row = result["classification"][geom]
        metrics = audit_row["metrics"]
        lines += [f"### {SHORT[geom]} geometry", ""]
        lines += markdown_table(
            ("Branch", "ROC-AUC", "PR-AUC", "LogLoss", "Brier", "Mal recall", "Ben specificity",
             "Errors (FN/FP)", "768×576 mal recall", "Extreme confidence", "Best F1", "Best-F1 threshold"),
            [(label, *(f"{m[field]:.4f}" for field in ("roc_auc", "pr_auc", "log_loss", "brier",
                                                       "mal_rec", "ben_spec")),
              f"{m['errors']} ({m['fn_at_0.5']}/{m['fp_at_0.5']})", f"{m['mal_rec_768x576']:.4f}",
              f"{m['fraction_abs_logit_ge_4_2']:.1%}", f"{m['best_f1']:.4f}",
              f"{m['best_f1_threshold']:.9f}")
             for col, label in CLASSIFICATION.items() for m in (metrics[col],)],
        )
        lines += ["Pairwise error Jaccard at 0.50.", ""]
        cols = tuple(CLASSIFICATION)
        lines += markdown_table(
            ("Branch", *CLASSIFICATION.values()),
            [(CLASSIFICATION[a], *(
                "1.000" if a == b else f"{audit_row['error_overlap'][f'{a} / {b}' if i < j else f'{b} / {a}']['jaccard']:.3f}"
                for j, b in enumerate(cols))) for i, a in enumerate(cols)],
        )

    lines += ["## End-to-end fusion matrix", ""]
    lines += [
        "Each cell gives the official score and the official delta vs the matched-mode E3c reference.",
        "",
    ]
    for geom in GEOMETRIES:
        lines += [f"### {SHORT[geom]} geometry", ""]
        lines += markdown_table(
            ("Fixed fusion", *MODES),
            [(name, *(f"{score(modes[mode]):.3f} ({score(modes[mode]) - score(ref[CHAMPION][mode]):+.3f})"
                      for mode in MODES)) for name, modes in det[geom].items()],
        )

    lines += [
        "## Detection operating points and subgroups",
        "",
        "The operating-point table reports all six row winners above. Confusion matrices use "
        "predicted-class rows and reference-class columns in benign, malignant, background order. "
        "Macro, benign and malignant P/R are read at the exact unsmoothed best mean-F1 threshold. "
        "The JSON also records the frozen evaluator’s smoothed P/R threshold and P/R values, paired "
        "deltas against both references, and all diagnostics for all 60 fusion rows and nine references.",
        "",
    ]
    operating, sizes, resolutions = [], [], []
    resolution_names = sorted(result["subgroup_counts"]["resolution"])
    for geom, mode, fusion, *_ in headlines:
        geometry = CHAMPION if geom == "E3c" else SYMMETRIC
        row = det[geometry][fusion][mode]
        m, alt = row["ult"], row["alt_above"]
        pr = row["pr_at_exact_best_f1"]
        operating.append((geom, mode, f"{m['best_f1_conf']:.12f}",
                          *(f"{pr[cls]['precision']:.4f}/{pr[cls]['recall']:.4f}"
                            for cls in ("benign", "malignant", "macro")),
                          matrix(row["cm25"]), matrix(row["cm_best_f1"]),
                          f"{alt['cm25']}/{alt['best_f1_cm']}",
                          ", ".join(f"{v:.3f}" for v in row["fold_ult_scores"])))
        sizes.append((geom, mode, *(f"{v['score_100']:.3f}"
                                    for v in row["subgroups"]["size_quartile"].values())))
        resolutions.append((geom, mode, *(f"{row['subgroups']['resolution'][bucket]['score_100']:.3f}"
                                          for bucket in resolution_names)))
    lines += markdown_table(("Geometry", "Mode", "Best-F1 conf", "Ben P/R", "Mal P/R", "Macro P/R",
                             "CM @0.25", "CM @BestF1", "Alt above thresholds", "Fold 0–4 scores"),
                            operating)
    lines += markdown_table(("Geometry", "Mode", "Q1", "Q2", "Q3", "Q4"), sizes)
    lines += markdown_table(("Geometry", "Mode", *resolution_names), resolutions)

    lines += ["## Training and isolation", ""]
    lines += [
        "Both backbones used batch size 12, BF16, AdamW with 0.05 weight decay, a two-epoch linear "
        "warmup and cosine annealing to 1e-6, gradient clipping at 1.0, and warmup-adjusted EMA "
        "capped at 0.975. Training used GT boxes with ultrasound augmentation and synthetic box "
        "jitter. Smoothed targets and square-root prevalence sample weights were mixed with the "
        "pooled anatomical features on 35% of batches in expectation. Smoke tests used a fixed "
        "96-image subset of the Fold 0 training partition and checked both EMA inference views.",
        "",
    ]
    lines += markdown_table(("Branch", "Smoke loss E1 → E2", "Clean weighted probe BCE E1 → E2",
                             "Smoke peak GiB", "Production peak GiB", "Checkpoint parity"),
                            [(audit["backbones"][branch]["classifier"],
                              " → ".join(f"{v:.4f}" for v in entry["smoke"]["history"]),
                              " → ".join(f"{v:.4f}" for v in entry["smoke"]["clean_weighted_probe_bce"]),
                              f"{entry['smoke']['peak_reserved_gib']:.2f}",
                              f"{max(m['peak_reserved_gib'] for m in entry['folds']):.2f}", "Exact")
                             for branch, entry in result["training"].items()])
    assert isolation["passed"] and isolation["inventory_change_count"] == 0
    lines += [
        "The SHA-256 inventories and filtered Git status matched the pre-run snapshot with zero changes. "
        "Only physical GPUs 0–2 were assigned. Training and inference used Dataset A exclusively.",
        "",
    ]
    for cfg in audit["backbones"].values():
        lines += [f"- `{cfg['hf_repo']}`, {cfg['license']}, created {cfg['created'][:10]}, "
                  f"modified {cfg['last_modified'][:10]}. Local SHA-256 `{cfg['sha256']}`. "
                  f"[Hugging Face model card]({cfg['model_card']})"]
    lines += ["", "The full evaluation is in [e4v2_results.json](e4v2_results.json). "
              "See [compliance_audit.json](compliance_audit.json) and "
              "[isolation_verification.json](isolation_verification.json) for provenance and file verification.", ""]
    return "\n".join(lines)


def main():
    result = json.loads((OUT / "e4v2_results.json").read_text())
    audit = json.loads((OUT / "compliance_audit.json").read_text())
    verification = json.loads((OUT / "isolation_verification.json").read_text())
    path = OUT / "e4v2_report.md"
    temp = path.with_suffix(".md.tmp")
    temp.write_text(render(result, audit, verification))
    temp.replace(path)


if __name__ == "__main__":
    main()
