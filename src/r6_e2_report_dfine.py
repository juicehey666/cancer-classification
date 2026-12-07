"""Render the E2 statistical audit from the structured evaluation result."""

from r6_e1_calibration_and_ranking import markdown_table

FROZEN = ("BASE_R5ab", "BASE_R5ab_1Cls")
IOU_LABELS = [f"{0.5 + i * 0.05:.2f}" for i in range(10)]


def metric_row(name, result):
    ult = result["ult"]
    comp = result["comparisons"][FROZEN[0]]["score_100"]
    lo, hi = comp["ci95"]
    return (
        name, result["config"]["mode"], f"{ult['score_100']:.3f}",
        f"{result['coco']['score_100']:.3f}", f"{comp['delta_official']:+.3f}",
        f"[{lo:+.3f}, {hi:+.3f}]", f"{comp['p_boot']:.4f}", f"{ult['mAP50_95']:.4f}",
        f"{ult['mAP50']:.4f}", f"{ult['mal_AP50']:.4f}",
    )


def report_text(data):
    variants = data["variants"]
    pre = data["compliance"]["pretrained"]
    repo = data["compliance"]["repository"]
    smoke = data["training"]["smoke"]
    single = [name for name in variants if name.startswith("Single_")]
    combinations = [name for name in variants if name.startswith(("E2_Control_", "E2_Pair_", "E2_Tri_"))]
    fdr = [name for name in variants if name.startswith(("E2_VarVoting_", "E2_Decoupled_VarVoting_", "E2_FDR_"))]
    best_by_mode = {
        mode: max((name for name in variants if variants[name]["config"]["mode"] == mode
                   and not variants[name]["config"].get("frozen")),
                  key=lambda name: variants[name]["ult"]["score_100"])
        for mode in ("cmSafeDual", "1Cls")
    }
    lines = [
        "# Innovation E2 · D-FINE-L and per-edge FDR uncertainty",
        "",
        "Dataset A contains 637 images in 625 duplicate-isolated groups. All E2 metrics use held-out "
        "predictions from the matching outer fold. Ground-truth IoU enters only the diagnostic and "
        "metric calculations. No OOF metric governs epoch selection, floor selection, or the set of "
        "ensemble variants. Comparisons across this ablation grid are exploratory and use the same OOF images.",
        "",
    ]
    for mode, name in best_by_mode.items():
        baseline = FROZEN[int(mode == "1Cls")]
        score = variants[name]["ult"]["score_100"]
        pair = variants[name]["comparisons"][baseline]["score_100"]
        lo, hi = pair["ci95"]
        lines.append(f"- **{mode}** · `{name}` scored **{score:.3f}**. "
                     f"Official delta versus `{baseline}` was {pair['delta_official']:+.3f} points "
                     f"with paired COCO Δ95% CI [{lo:+.3f}, {hi:+.3f}].")
    lines += [
        "",
        "## Compliance and training",
        "",
        f"- D-FINE upstream commit `{repo['commit']}`, {repo['license']}. "
        "[Official D-FINE implementation](https://github.com/Peterande/D-FINE)",
        f"- The author-published Objects365 → MS COCO checkpoint asset was created "
        f"{pre['asset_created_at_utc']}, before the {pre['cutoff_date']} cutoff. It contains {pre['size_bytes']:,} "
        f"bytes and has SHA256 `{pre['sha256']}`. "
        f"[Official release asset]({pre['url']})",
        "- The Objects365 training log records initialization of the B4 backbone from stage-1 "
        "weights. PaddleClas documents the corresponding stage-1 lineage as ImageNet-1K and "
        "ImageNet-22K. This experiment loaded the specified D-FINE checkpoint directly. "
        f"[Objects365 training log]({pre['detector_training_logs']['objects365']['url']}) "
        f"[PaddleClas stage-1 documentation]({pre['backbone_initialization']['paddleclas_documentation']})",
        "- The upstream project flags that the Objects365 terms may apply to this checkpoint. "
        f"[D-FINE checkpoint terms note]({pre['upstream_weights_terms_url']})",
        f"- Dataset A split SHA256 `{data['compliance']['split_sha256']}`. "
        "Every detector trained for exactly 80 epochs. The final EMA from each fold generated "
        "all six views for that fold’s held-out images.",
        "- The input was RGB in [0, 1] at 640 × 640. Affine augmentation ran through epoch 68. "
        "Horizontal flips and mild photometric perturbations continued through epoch 80. "
        "Training used batch 12, BF16 model autocast, FP32 native criterion, AdamW with a "
        "5-epoch warmup and cosine schedule, clipping at gradient norm 0.1, and native EMA "
        "with decay 0.996 and warmup 200 updates.",
        f"- The checkpoint supplied {len(smoke['pretrained_load']['loaded_keys'])} state tensors "
        f"and {smoke['pretrained_load']['source_parameter_fraction']:.4%} of source parameter elements. "
        f"The {len(smoke['pretrained_load']['skipped'])} skipped tensors belonged to "
        "the encoder and decoder class scores and the denoising class embedding. The JSON contains each key and shape.",
        f"- The separate smoke run decreased training loss from {smoke['history'][0]['loss']:.4f} to "
        f"{smoke['history'][1]['loss']:.4f}. Its epoch-2 EMA obtained held-out "
        f"mAP@50 {smoke['history'][1]['validation_diagnostic']['mAP50']:.5f} and "
        f"mAP@50:95 {smoke['history'][1]['validation_diagnostic']['mAP50_95']:.5f}. "
        f"Peak allocated GPU memory was {smoke['peak_vram_bytes'] / 2**30:.2f} GiB. "
        "Native FDR extraction passed the shape, finiteness, and box checks at 576, 640, and 704.",
        "",
    ]
    lines += markdown_table(
        ["Fold", "GPU", "Train / held out", "EMA updates", "Epoch 1 loss", "Epoch 80 loss", "Peak GiB",
         "Training wall min", "Epoch-80 EMA SHA256"],
        ((fold, run["physical_gpu"], f"{run['train_count']} / {run['val_count']}",
          run["history"][-1]["updates"], f"{run['history'][0]['loss']:.3f}",
          f"{run['history'][-1]['loss']:.3f}", f"{run['peak_vram_bytes'] / 2**30:.2f}",
          f"{run['wall_seconds'] / 60:.1f}", f"`{run['final_ema_sha256']}`")
         for fold, run in data["training"]["folds"].items()),
    )
    lines += [
        "The mid-training `validation_diagnostic` takes the top 300 query/class scores from all "
        "300 raw decoder queries and passes valid boxes directly to native Ultralytics evaluation without NMS. "
        "Max-IoU matching can give a lower-confidence duplicate the GT match ahead of a "
        "higher-confidence query. Held-out OOF inference applies `deduplicate_stage1_boxes(iou_thr=0.55)`.",
        "",
    ]
    lines += markdown_table(
        ["Fold", "Epoch", "Train loss", "Diagnostic mAP@50", "Diagnostic mAP@50:95"],
        ((fold, record["epoch"], f"{record['loss']:.4f}", f"{diag['mAP50']:.4f}", f"{diag['mAP50_95']:.4f}")
         for fold, run in data["training"]["folds"].items() for record in run["history"]
         if (diag := record.get("validation_diagnostic")) is not None),
    )
    lines += [
        "## Controlled comparisons",
        "",
        "The historical R5ab baseline uses the frozen OOF candidates and stored Stage-2 scores. "
        "The Tight branch originally cropped the core-WBF box while BoxMask cropped the refined box. "
        "The R5ab refCrop control and all new E2 variants use the actual final box for both crops, "
        "scored by each image’s fold-specific frozen ConvNeXt-Small Tight and 4-channel BoxMask with horizontal-flip TTA. "
        f"The exact-box Stage-2 cache contains {data['stage2']['n_boxes']:,} entries.",
        "",
        "The historical standalone RT-DETR 82.301 reference uses Tight-only Stage 2 and no "
        "geometric ranking. The matched RT-DETR control applies the E2 standalone recipe, allowing a "
        "detector-only comparison with D-FINE. In paired and three-family ensembles, the pipeline "
        "clusters the two 640 views per family, uses confidence-squared core WBF, refines coordinates "
        "from matched 576 and 704 views, and multiplies confidence by the square root of mean matched IoU. "
        "All participating families contribute equally to detector probabilities unless the row explicitly uses "
        "only YOLOv8m and RT-DETR probabilities. Both evaluation modes use the same primary class. "
        "cmSafeDual also emits the alternate class with the 0.48 attenuation and a 0.249 cap.",
        "",
        "Official scores use native Ultralytics AP matching. Bootstrap intervals use paired COCO "
        f"101-point score deltas over {data['bootstrap']['draws']:,} draws (seed {data['bootstrap']['seed']}), "
        "stratified by fold and class at the duplicate-group level. The intervals describe the same "
        "score formula under COCO matching and interpolation. Patient identifiers are unavailable. "
        "The bootstrap p-values are descriptive and unadjusted for the ablation grid.",
        "",
    ]
    headers = ["Variant", "Mode", "Official", "COCO", "Official Δ vs R5ab", "Paired COCO Δ95% CI",
               "p_boot", "mAP50:95", "mAP50", "Mal AP50"]
    for title, names in (("Frozen references and standalone detectors", [*FROZEN, *single]),
                         ("Pairwise and three-family ensembles", combinations),
                         ("Variance voting and certainty ranking", fdr)):
        lines += [f"### {title}", ""]
        lines += markdown_table(headers, (metric_row(name, variants[name]) for name in names))
    lines += ["### Paired deltas against matched controls", ""]
    rows = []
    for name, result in variants.items():
        refs = [ref for ref in result["comparisons"] if ref != FROZEN[0]]
        for ref in refs:
            summary = result["comparisons"][ref]
            score = summary["score_100"]
            ap = summary["mAP50_95"]
            lo, hi = score["ci95"]
            ap_lo, ap_hi = ap["ci95"]
            rows.append((name, ref, f"{score['delta_official']:+.3f}", f"{score['delta_coco']:+.3f}",
                         f"[{lo:+.3f}, {hi:+.3f}]", f"{score['p_boot']:.4f}", f"[{ap_lo:+.4f}, {ap_hi:+.4f}]",
                         f"{summary['fold_win_count']}/5"))
    lines += markdown_table(
        ["Variant", "Control", "Official Δ", "COCO Δ", "COCO score Δ95% CI", "p_boot", "COCO mAP50:95 Δ95% CI",
         "Official fold wins"], rows,
    )

    lines += [
        "## Native FDR and localization",
        "",
        "Each query has four final-decoder distributions over 33 nonuniform D-FINE project values. "
        "For each edge, the conditional standard deviation in reference-box fractions is the "
        "probability-weighted standard deviation of the project values divided by reg_scale (4). "
        "For voting, the result is multiplied by the decoder reference width (left and right) or "
        "height (top and bottom) to obtain normalized image-coordinate units. Entropy is Shannon "
        "entropy divided by log(33). Horizontal unflipping swaps the left and right statistics.",
        "",
        "Variance voting uses one best IoU ≥ 0.55 match per available view, up to 18 views for "
        "the three-family ensemble. Each edge gets weight confidence² divided by the sum of "
        "within-family weighted cross-view variance, native D-FINE edge variance when available, "
        "and one-pixel quantization variance. Families represented by one view borrow the mean "
        "within-family variance from replicated families. Candidate seeds, detector class probabilities, "
        "and localization confidence are shared with the standard geometry control. Consensus and "
        "Stage 2 are recomputed at each voted box.",
        "",
        "The decoupled ablation starts from the frozen R5ab refined boxes and preserves their "
        "localization confidence and detector probability. It votes with all three families and "
        "computes ranking consensus with the 12 YOLOv8m and RT-DETR views. The `q18` variants "
        "use consensus from all 18 views and share the same voted boxes and Stage-2 scores.",
        "",
        "Each voted geometry uses class-agnostic NMS at IoU ≥ 0.55, ordered by localization confidence, "
        "then its default consensus score (12 views for the decoupled geometry), then box coordinates.",
        "",
    ]
    lines += markdown_table(
        ["Voted geometry", "Candidates before", "Candidates after", "Removed candidates", "Images with removals"],
        ((name, summary["candidates_before"], summary["candidates_after"], summary["removed_candidates"],
          summary["images_with_collapsed_duplicates"])
         for name, summary in data["varvoting_dedup_audit"].items()),
    )
    lines += [
        "Certainty ranking multiplies the geometric consensus term by "
        "`q_fdr^alpha`, with `q_fdr` given by the confidence-squared weighted mean of "
        "`1 − mean(edge entropy)` across matched D-FINE views. Candidates without a "
        "D-FINE match receive a neutral multiplier of one. The certainty-ranking beta control changes the class "
        "posterior exponent to 0.75 at alpha 0.5.",
        "",
        "Geometry uses the highest localization-confidence candidate in each image before class "
        "emission. Images without a candidate contribute zero to the geometry summaries. The native "
        "640 original-view row uses the D-FINE proposal before fusion. Certainty correlations use "
        "only candidates with an available native distribution.",
        "",
    ]
    geometry_rows, correlation_rows = [], []
    for variant, result in data["geometry"].items():
        for label, stats in result["top_localization"].items():
            geometry_rows.append((
                variant, label, stats["n_images"], stats["n_selected"],
                f"{stats['mean_iou']:.4f}", f"{stats['median_iou']:.4f}",
                *(f"{stats['iou_thresholds'][t]['count']} ({stats['iou_thresholds'][t]['fraction']:.1%})"
                  for t in ("0.85", "0.90", "0.95")),
            ))
        for field, scopes in result["certainty_vs_iou"].items():
            for label, stats in scopes.items():
                if stats["n"]:
                    rho = stats["spearman_rho"]
                    correlation_rows.append((variant, field, label, stats["n"],
                                             f"{rho:+.4f}" if rho is not None else "NA"))
    lines += markdown_table(
        ["Geometry", "Group", "Images", "Selected", "Mean IoU", "Median IoU",
         "IoU ≥ 0.85", "IoU ≥ 0.90", "IoU ≥ 0.95"], geometry_rows,
    )
    lines += markdown_table(["Geometry", "Certainty", "Scope", "N", "Spearman ρ"], correlation_rows)
    lines += [
        "### Background-score floor sensitivity",
        "",
        f"The analysis uses the fixed {data['score_floor']['score_floor']:.3f} representative-score floor. "
        f"The cache keeps deduplicated predictions down to {data['score_floor']['dedup_cache_floor']:.3f}. "
        "Bulk-score quantiles omit each image/view’s maximum, giving a label-free proxy for the "
        "background query distribution. Each threshold cell reports mean remaining raw queries "
        "and deduplicated boxes per image.",
        "",
    ]
    floor_rows = []
    for view, summary in data["score_floor"]["views"].items():
        floor_rows.append((
            view, summary["query_count"],
            *(f"{summary['bulk_quantiles'][q]:.4f}" for q in ("0.5", "0.95", "0.99", "0.999")),
            *(f"{summary['candidate_density'][t]['mean_queries_per_image']:.2f} / "
              f"{summary['candidate_density'][t]['mean_deduplicated_boxes_per_image']:.2f}"
              for t in ("0.015", "0.02", "0.025", "0.03")),
        ))
    lines += markdown_table(
        ["View", "Queries", "Bulk P50", "P95", "P99", "P99.9", "≥ .015", "≥ .020", "≥ .025", "≥ .030"],
        floor_rows,
    )

    lines += ["## Fold scores and operating points", ""]
    lines += markdown_table(
        ["Variant", "Fold 0", "Fold 1", "Fold 2", "Fold 3", "Fold 4",
         "Best-F1 conf", "Macro P / R", "Benign P / R", "Malignant P / R"],
        ((name, *(f"{score:.3f}" for score in result["fold_ult_scores"]),
          f"{u['best_f1_conf']:.4f}",
          *(f"{u[f'{c}_P_bestF1']:.4f} / {u[f'{c}_R_bestF1']:.4f}" for c in ("macro", "ben", "mal")))
         for name, result in variants.items() for u in (result["ult"],)),
    )
    lines += [
        "Confusion matrix rows are predicted benign, malignant, and background. Columns are true "
        "benign, malignant, and background. Matching uses IoU 0.50. The last column counts alternate "
        "emissions above the Best-F1 CM threshold before the per-image max-det cap.",
        "",
    ]
    lines += markdown_table(
        ["Variant", "CM @ 0.25", "CM @ Best-F1", "Alternate above Best-F1"],
        ((name, f"`{result['cm25']}`", f"`{result['cm_best_f1']}`",
          result["secondary_predictions_at_operating_points_before_max_det"]["best_f1_cm"])
         for name, result in variants.items()),
    )

    lines += ["## AP by class and IoU threshold", ""]
    for metric, heading in (("ult", "Ultralytics-native AP"), ("coco", "COCO 101-point AP")):
        lines += [f"### {heading}", ""]
        lines += markdown_table(
            ["Variant", "Class", *[f"AP@{i}" for i in IOU_LABELS], "AP50:95"],
            ((name, cls, *(f"{result[metric]['ap_by_iou'][i][cls]:.4f}" for i in IOU_LABELS),
              f"{result[metric][agg]:.4f}")
             for name, result in variants.items()
             for cls, agg in (("benign", "ben_AP50_95"), ("malignant", "mal_AP50_95"))),
        )

    cuts = ", ".join(f"{value:.6f}" for value in data["size_quartile_cutpoints"])
    lines += [
        "## Resolution and lesion-size subgroups",
        "",
        f"Lesion-area quartiles use the GT box fraction of the image. Cutpoints are {cuts}. "
        "Each row uses native AP within its own subgroup. These breakdowns are descriptive.",
        "",
    ]
    for dimension, title in (("resolution", "Resolution"), ("size_quartile", "Lesion-size quartile")):
        for bucket, count in sorted(data["subgroups"][dimension].items()):
            lines += [f"### {title} {bucket} ({count['n_images']} images, {count['n_malignant']} malignant)", ""]
            lines += markdown_table(
                ["Variant", "Official", "mAP50:95", "Ben AP50:95", "Mal AP50:95", "Mal AP50"],
                ((name, f"{m['score_100']:.3f}", f"{m['mAP50_95']:.4f}", f"{m['ben_AP50_95']:.4f}",
                  f"{m['mal_AP50_95']:.4f}", f"{m['mal_AP50']:.4f}")
                 for name, result in variants.items() for m in (result["subgroups"][dimension][bucket],)),
            )
    lines += [
        "## Artifacts",
        "",
        "- `e2_results.json` includes the complete metrics, paired comparisons, fold checkpoints, "
        "input fingerprints, Stage-2 weight hashes, and provenance.",
        "- `run_meta.json` contains the full training histories and checkpoint loading audit.",
        "- `cache_views_dfinel.pkl` contains the six views per image, 300 raw queries per original "
        "and flipped 640 view, and native FDR per-edge statistics on each deduplicated box.",
        "- `s2_cache_e2.pkl` stores both fold-specific classifier scores per final box.",
        "- `isolation_verification.json` records the Git status and frozen tree inventory comparison.",
        "",
    ]
    return "\n".join(lines)
