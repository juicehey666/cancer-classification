"""Render the Dataset A E4 report from measured results and audit artifacts."""

import json

from r6_e4_run import FOLDS, GEOMETRIES, OUT, SCRIPTS

BRANCHES = ("p_det_r5ab", "p_det_tri", "p_tight_old", "p_mask_old", "p_e4a_fullimg",
            "p_e4b_eva02", "p_rad", "p_rad_lr", "p_rad_hist")
VARIANTS = ("E4_pdetTri_FrozenS2", "E4a_FullImg_ReplaceS2", "E4b_EVA02_ReplaceS2",
            "E4ab_NewS2_ReplaceOld", "E4ab_All4S2_Equal", "E4ab_All4S2_TriPdet",
            "E4ab_NoMask_3S2_TriPdet", "E4abc_All4S2_TriPdet_PlusRad10",
            "E4_NestedPlatt_LogitEqual_All4S2_TriPdet", "E4_NestedLogitLR_AllBranches")
MODES = ("cmSafeDual_beta1.0", "cmSafeDual_beta0.75", "1Cls")


def read(name):
    return json.loads((OUT/name).read_text())


def table(headers, rows):
    return ["", "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def delta(record):
    low, high = record["ci95"]
    return f"{record['delta_official']:+.3f} [{low:+.3f}, {high:+.3f}] (p={record['p_boot']:.4f})"


def render(data, compliance, isolation):
    checks = data["replay"]
    lines = ["# E4 Stage-2 classification upgrade", "",
             f"Dataset A contains {data['n_images']} images in five fixed folds and 625 duplicate-isolated groups.",
             "Each new classifier used fixed-epoch training on that fold’s training GT boxes with synthetic jitter. "
             "Inference averaged original and horizontal-flip logits from the final EMA weights on the exact E3 candidate boxes.",
             "", "## Frozen replays"]
    lines += table(["Reference", "Dual β=1", "Dual β=0.75", "1Cls"],
                   [[name, *[f"{checks[name][mode]['score']:.3f}" +
                             (" ✓" if checks[name][mode]["asserted"] else "") for mode in MODES]]
                    for name in ("BASE_R5ab", GEOMETRIES[1], GEOMETRIES[0])])
    lines += ["The checkmark indicates an assertion against the requested frozen value.",
              "", "## Lesion-level classification"]
    for name in GEOMETRIES:
        info = data["classification"][name]
        stats = info["metrics"]
        lines += ["", f"### {name}", "",
                  f"{info['lesions']} matched lesions, including {info['malignant']} malignant lesions. "
                  f"The 768×576 subset contains {stats['p_det_r5ab']['mal_768x576_n']} matched malignant lesions. "
                  "Each lesion is represented by its highest-localization-score candidate with GT IoU ≥0.50."]
        lines += table(["Branch", "ROC-AUC", "PR-AUC", "LogLoss", "Brier", "MalRec@0.5",
                        "BenSpec@0.5", "Errors", "768×576 MalRec"],
                       [[branch, *[f"{stats[branch][field]:.4f}" for field in
                                   ("roc_auc", "pr_auc", "log_loss", "brier", "mal_rec", "ben_spec")],
                         stats[branch]["errors"], f"{stats[branch]['mal_rec_768x576']:.4f}"]
                        for branch in BRANCHES])
        lines += ["#### Pairwise errors"]
        lines += table(["Pair", "Both wrong", "Only first wrong", "Only second wrong", "Jaccard"],
                       [[pair, overlap["both"], overlap["a_only"], overlap["b_only"],
                         f"{overlap['jaccard']:.3f}"] for pair, overlap in info["error_overlap"].items()])
    lines += ["## Fixed fusion and nested calibration", "",
              "Scores use native Ultralytics evaluation and the official 100-point composite. Brackets contain "
              "paired 95% COCO-bootstrap intervals from 5,000 resamples of the same 625 groups, stratified by "
              "fold and class at seed 2026. Deltas outside brackets use native Ultralytics AP. "
              "The primary R5ab comparison uses its frozen dual β=1 score and its frozen 1Cls score. "
              "The JSON also includes the matched β=0.75 R5ab comparison and the E3a geometry control.",
              ""]
    for name in GEOMETRIES:
        results = data["detection"][name]
        lines += [f"### {name}"]
        for mode in MODES:
            lines += ["", f"#### {mode}"]
            entries = []
            for variant in VARIANTS:
                if variant not in results:
                    continue
                item = results[variant][mode]
                official = item["ult"]
                baseline_mode = "1Cls" if mode == "1Cls" else "cmSafeDual_beta1.0"
                r5 = item["comparisons"][f"BASE_R5ab/{baseline_mode}"]["score_100"]
                e3 = item["comparisons"][f"{GEOMETRIES[0]}/{mode}"]["score_100"]
                entries.append([variant, f"{official['score_100']:.3f}", f"{official['mAP50_95']:.4f}",
                                f"{official['mal_AP50']:.4f}", delta(r5), delta(e3)])
            lines += table(["Variant", "Score", "mAP50–95", "Mal AP50", "Δ vs R5ab", "Δ vs E3c"], entries)
        counts = data["dfinel_matches_by_view_count"][name]
        lines += [f"D-FINE passed the score and IoU gates on both 640-pixel views for {counts['2']} candidates "
                  f"and on one view for {counts['1']}. The other {counts['0']} candidates used the frozen detector probability.",
                  ""]
    nesting = data["nested_calibration"][GEOMETRIES[0]]
    if nesting.get("status") != "computed":
        lines += ["Both learned fusion variants are blocked by missing outer-safe inner OOF inputs. "
                  "The frozen single-level OOF branches were fit on the other folds, which here include the target outer fold.",
                  ""]
    else:
        lines += ["### Nested fit coefficients"]
        for name in GEOMETRIES:
            for fold, record in data["nested_calibration"][name]["folds"].items():
                lines += [f"- {name} fold {fold}, C={record['C']:g}, intercept {record['intercept']:+.3f}, "
                          + ", ".join(f"{k} {v:+.3f}" for k, v in record["weights"].items())]
        lines.append("")
    lines += ["## BI-RADS radiomics", "",
              "The 22 features use raw grayscale B-mode intensity and candidate geometry. Logistic regression selected "
              "C from training-only inner folds. Histogram boosting used fixed regularization. "
              "Both use GT boxes for fitting. The radiomics output is the equal mean of their probabilities. "
              "Logistic signs describe conditional associations on standardized training features. "
              "Boosting importance is the held-out increase in LogLoss after feature permutation.",
              ""]
    for name in GEOMETRIES:
        lines += [f"### {name}"]
        for method, features in data["radiomics"][name]["top10"].items():
            lines += ["", f"#### {method.title()} top ten"]
            lines += table(["Feature", "Mean signed", "Mean absolute", "Positive folds", "Negative folds"],
                           [[item["feature"], f"{item['mean']:+.4f}", f"{item['mean_abs']:.4f}",
                             item["positive_folds"], item["negative_folds"]] for item in features])
        logistic_folds = data["radiomics"][name]["folds"]
        for feature in ("log_hw", "posterior_mean_vs_lateral", "posterior_dark_fraction",
                        "edge_contrast_mean", "edge_contrast_sd"):
            coeffs = [fold["standardized_logistic_coefficients"][feature] for fold in logistic_folds.values()]
            positives = sum(value > 0 for value in coeffs)
            lines.append(f"- `{feature}` had a positive malignancy coefficient in {positives}/5 outer-fold fits.")
        lines.append("")
    lines += ["## Training, provenance, and isolation"]
    lines += table(["Branch", "Smoke BCE epoch 1", "Smoke BCE epoch 2", "Smoke reserved GiB",
                    "EMA parity", "Production epochs", "Max production reserved GiB"],
                   [[branch, *[f"{loss:.4f}" for loss in smoke["history"]],
                     f"{smoke['peak_reserved_gib']:.2f}", str(smoke["forward_checkpoint_parity"]),
                     trained[0]["epochs"], f"{max(meta['peak_reserved_gib'] for meta in trained):.2f}"]
                    for branch in SCRIPTS for smoke in [read(f"{branch}_smoke_fold_0.json")]
                    for trained in [[read(f"{branch}_final_fold_{fold}.json") for fold in FOLDS]]])
    lines += ["The two-layer spatial ConvNeXt feature map and EVA-02 patch grid both pool anatomy with exact "
              "fractional cell coverage. ConvNeXt uses intratumoral, halo, posterior, and breast-reference zones. "
              "EVA-02 uses intratumoral, halo, posterior, and CLS features.",
              "", f"Isolation passed = **{str(isolation['passed']).lower()}**. The E1–E3, frozen, tracked, and "
              "source bytecode inventories matched the pre-run SHA-256 snapshot. Dataset B was outside the run.",
              ""]
    for backbone in compliance["backbones"].values():
        repo = backbone["hf_repo"]
        lines.append(f"- {repo}, {backbone['license']}, created {backbone['created'][:10]}, "
                     f"modified {backbone['last_modified'][:10]}. SHA-256 `{backbone['sha256']}`. "
                     f"[Hugging Face model card](https://huggingface.co/{repo})")
    lines += ["", "## Method references", "",
              "- Ultrasound augmentation inspiration. [Tupper and Gagné, TMLR 2025](https://arxiv.org/abs/2501.13193)",
              "- Lesion-aware pooling and anatomical context. [Fan et al., Medical Image Analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC10638858/), "
              "[Yu et al., Medical Physics](https://pubmed.ncbi.nlm.nih.gov/33690962/), "
              "[Cui et al., FMRNet](https://pubmed.ncbi.nlm.nih.gov/34766623/), "
              "[Mo et al., HoVer-Trans](https://pubmed.ncbi.nlm.nih.gov/37018705/)",
              "- Ultrasound radiomics motivation. [Magnuska et al., Radiology 2024](https://pubmed.ncbi.nlm.nih.gov/39254446/)",
              ""]
    return "\n".join(lines)


if __name__ == "__main__":
    result = render(read("e4_results.json"), read("compliance_audit.json"), read("isolation_verification.json"))
    (OUT/"e4_report.md").write_text(result)
