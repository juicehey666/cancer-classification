"""Fuse 24 views around frozen R5ab anchors and fit fold-excluded edge offsets."""
from collections import Counter, defaultdict
from dataclasses import replace
import json
import random

from r6_e5a_upstream import load_geometry_helpers

load_geometry_helpers()

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from eval_det import compute_iou_matrix, xywh_norm_to_xyxy_px
from eval_sprint_b_ensemble import wbf_core_refined
from infer_testB import refine_box_coords
from r6_e1_calibration_and_ranking import MIN_CONF
from r6_e2_eval_dfine import (
    VIEW_PATHS, all_views, audit_buckets, dedup_voted_candidates, frozen_candidates, match_views,
)
from r6_e2_train_dfine import FOLDS, SEED as E2_SEED, architecture, box_to_xyxy, dump_pickle, torch
from r6_e3_common import pixel_scale
from r6_e3_geometry import box_from_edges, box_iou, describe_streams, edge_residual, top_items, vote
from r6_e4_run import load_pickle
from r6_e5a_cache_dfine import CACHE_PATH, CACHE_VERSION, VIEWS, fold_signature
from r6_e5a_isolation import OUT, ROOT, sha256, write_json
from r6_e5a_train_dfine import SEED_E5A, head_digests

GEOMETRY_PATH = OUT / "geometry_e5a.pkl"
BALANCED = "E5a_Bal3Fam_DF12v_SymEpistemic"
RAW_COUNT = "E5a_RawCount_DF12v_SymEpistemic"
SEPARATE = "E5a_4Stream_SepSeeds_SymEpistemic"
CALIBRATION = "_BiasCalib_lam0.5"
LAWS = (BALANCED, RAW_COUNT, SEPARATE)
STREAMS = ("yv8m", "rtdetr", "s2026:dfinel", "s20270:dfinel")
STANDALONE = ("Single_dfinel_s2026", "Single_dfinel_s20270", "Bagged_dfinel_2seed_12v")


def audit_independent_seeds():
    metadata = json.loads((OUT / "run_meta.json").read_text())
    current = {fold: metadata["folds"][str(fold)]["initial_head_sha256"] for fold in FOLDS}
    assert [metadata["folds"][str(fold)]["seed"] for fold in FOLDS] == [SEED_E5A + fold for fold in FOLDS]
    names = set(current[0])
    assert len(names) == 15 and all(set(digests) == names for digests in current.values())
    historical = {}
    torch.set_num_threads(2)
    for fold in FOLDS:
        seed = E2_SEED + fold
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        model, _, _, _ = architecture()
        historical[fold] = head_digests(model, names)
        del model
    shared_constants, independent = [], []
    for name in sorted(names):
        e2 = {digests[name] for digests in historical.values()}
        e5a = {digests[name] for digests in current.values()}
        if name.endswith(".bias"):
            assert len(e2) == 1 and e2 == e5a
            shared_constants.append(name)
        else:
            assert len(e2) == len(e5a) == 5 and e2.isdisjoint(e5a), name
            independent.append(name)
    assert len(shared_constants) == 7 and len(independent) == 8
    result = {
        "e2_seeds": [E2_SEED + fold for fold in FOLDS], "e5a_seeds": [SEED_E5A + fold for fold in FOLDS],
        "shuffle_seed": "seed * 1000 + epoch", "augmentation_seed_sequence": ["seed", "epoch", "index"],
        "random_tensors_with_disjoint_hashes": independent, "shared_native_constant_biases": shared_constants,
        "e2_reconstructed_initialization_sha256": historical, "e5a_initialization_sha256": current,
    }
    path = OUT / "compliance_audit.json"
    compliance = json.loads(path.read_text())
    compliance["seed_initialization"] = result
    write_json(path, compliance)
    return result


def load_views(rows):
    paths = dict(zip(STREAMS, (VIEW_PATHS["yv8m"], VIEW_PATHS["rtdetr"], VIEW_PATHS["dfinel"], CACHE_PATH)))
    caches = {name: load_pickle(path) for name, path in paths.items()}
    expected = {row["filename"] for row in rows}
    for name, cache in caches.items():
        assert all(set(cache[field]) == expected for field in ("raw", "dedup", "ms_aux")), name
        if name.endswith(":dfinel"):
            assert cache["version"] == CACHE_VERSION and cache["view_order"] == VIEWS
    new = caches[STREAMS[3]]
    assert new["checkpoints"] == {str(fold): fold_signature(fold) for fold in FOLDS}
    audit = json.loads((OUT / "compliance_audit.json").read_text())
    old = caches[STREAMS[2]]["checkpoints"]
    assert old == {str(fold): {"sha256": audit["upstream_checkpoints"]["dfinel_s2026"][str(fold)]["sha256"],
                              "epoch": 80, "split_sha256": audit["split_sha256"],
                              "pretrained_sha256": audit["pretrained"]["sha256"]}
                   for fold in FOLDS}
    return caches, {str(path.relative_to(ROOT)): sha256(path) for path in paths.values()}


def matched_probabilities(box, raw_views, w, h):
    """Use the normalized E4-v2 per-view cluster maxima on qualified raw views."""
    anchor = xywh_norm_to_xyxy_px(box, w, h)[None, :]
    probabilities = []
    for boxes, scores in raw_views:
        overlap = compute_iou_matrix(anchor, boxes)[0] >= 0.55
        if overlap.any():
            p0, p1 = scores[overlap].max(axis=0).astype(float)
            if max(p0, p1) >= 0.025:
                probabilities.append(float(p1 / (p0 + p1 + 1e-8)))
    return probabilities


class ImageViews:
    def __init__(self, filename, record, caches):
        self.w, self.h = record["w"], record["h"]
        self.views = {}
        for name in STREAMS:
            family = name.rsplit(":", 1)[-1]
            self.views[name] = all_views({family: caches[name]}, family, filename)
        self.raw = {name: caches[name]["raw"][filename] for name in STREAMS[2:]}
        assert all(len(views) == 2 for views in self.raw.values())
        self.packed = {}
        for name, views in self.views.items():
            boxes, offsets = [], []
            for view in views:
                if view:
                    offsets.append(len(boxes))
                    boxes.extend(xywh_norm_to_xyxy_px(d["bbox"], self.w, self.h) for d in view)
            self.packed[name] = np.asarray(boxes, dtype=float).reshape(-1, 4), offsets

    def update(self, item, box):
        anchor = xywh_norm_to_xyxy_px(box, self.w, self.h)[None, :]
        matches = {}
        for name, (edges, offsets) in self.packed.items():
            maxima = np.maximum.reduceat(compute_iou_matrix(anchor, edges)[0], offsets) if offsets else np.empty(0)
            matches[name] = maxima[maxima >= 0.55]
        yolo, rt, first, second = (float(values.mean()) if len(values) else 0.50 for values in matches.values())
        q_bal3 = (yolo + rt + 0.5 * (first + second)) / 3
        all_ious = np.concatenate(list(matches.values()))
        q24 = float(all_ious.mean()) if len(all_ious) else 0.50
        probs = matched_probabilities(box, self.raw[STREAMS[2]] + self.raw[STREAMS[3]], self.w, self.h)
        p_bag = float(np.mean(probs)) if probs else None
        p_r5ab = item["p_det"]
        return {
            **item, "ref_bbox": box, "q_matched": q_bal3, "q_bal3": q_bal3, "q_matched_24v": q24,
            "q_per_stream": dict(zip(STREAMS, (yolo, rt, first, second))),
            "p_det_r5ab": p_r5ab, "p_dfinel_bag": p_bag, "p_dfinel_valid_views": len(probs),
            "p_det_tri_bag": (2 * p_r5ab + p_bag) / 3 if probs else p_r5ab,
        }


def voted_items(item, image):
    ref, w, h = item["ref_bbox"], image.w, image.h
    matched = {name: match_views(ref, views, w, h) for name, views in image.views.items()}
    for name in STREAMS[2:]:
        assert all("fdr_edge_std_image" in view for view in matched[name])
    pooled_matches = {name: matched[name] for name in STREAMS[:2]}
    pooled_matches["dfinel"] = matched[STREAMS[2]] + matched[STREAMS[3]]
    pooled, _ = describe_streams(pooled_matches, w, h)
    balanced = dict(pooled)
    if "dfinel" in balanced:
        stream = balanced["dfinel"]
        balanced["dfinel"] = replace(stream, strength=0.5 * stream.strength)
    separated, _ = describe_streams(matched, w, h)
    for law, streams in zip(LAWS, (balanced, pooled, separated)):
        box, shares = vote(ref, streams, w, h)
        yield law, image.update({**item, "edge_weight_shares": {s: v.tolist() for s, v in shares.items()},
                                 "matched_views": {s: len(v) for s, v in matched.items()}}, box)


def localization(items, gt, buckets):
    top = top_items(items)
    values = {fn: box_iou(item["ref_bbox"], gt[fn]["gts"][0]["bbox"]) for fn, item in top.items()}
    classes = {label: [fn for fn in gt if gt[fn]["gts"][0]["cls"] == i]
               for i, label in enumerate(("benign", "malignant"))}
    by_bucket = {}
    for label, names in {"overall": list(gt), **classes, **buckets}.items():
        iou = np.array([values.get(fn, 0.0) for fn in names])
        by_bucket[label] = {
            "images": len(names), "top1": sum(fn in top for fn in names),
            "misses_iou_lt_0.50": int((iou < 0.5).sum()),
            "mean_iou": float(iou.mean()), "median_iou": float(np.median(iou)),
            "iou_thresholds": {
                f"{t:.2f}": {"count": int((iou >= t).sum()), "fraction": float((iou >= t).mean())}
                for t in (0.85, 0.90, 0.95)
            },
        }
    return by_bucket, values, top


def standalone(images, gt, quartiles):
    groups = defaultdict(list)
    for fn, image in images.items():
        for name, seeds in zip(STANDALONE, ((STREAMS[2],), (STREAMS[3],), STREAMS[2:])):
            core = [view for seed in seeds for view in image.views[seed][:2]]
            auxiliary = [view for seed in seeds for view in image.views[seed][2:]]
            raw = [view for seed in seeds for view in image.raw[seed]]
            for item in wbf_core_refined(core, image.w, image.h, cluster_iou=0.55, core_iou=0.0, coord_power=1.0):
                if item["s_loc"] >= MIN_CONF:
                    ref = refine_box_coords(item, auxiliary, image.w, image.h, match_iou=0.65,
                                            power=1.0, base_mult=float(len(core)))
                    valid = matched_probabilities(ref, raw, image.w, image.h)
                    groups[name].append({**item, "filename": fn, "ref_bbox": ref,
                                         "p_dfinel": float(np.mean(valid)) if valid else None})
    results, cohorts, matched_cohorts, misses = {}, {}, {}, {}
    for name in STANDALONE:
        summary, ious, top = localization(groups[name], gt, quartiles)
        cohorts[name] = {fn: item["p_dfinel"] for fn, item in top.items()
                         if ious[fn] >= 0.50 and item["p_dfinel"] is not None}
        matched = top_items(item for item in groups[name]
                            if item["p_dfinel"] is not None and
                            box_iou(item["ref_bbox"], gt[item["filename"]]["gts"][0]["bbox"]) >= 0.50)
        matched_cohorts[name] = {fn: item["p_dfinel"] for fn, item in matched.items()}
        misses[name] = {fn for fn in gt if gt[fn]["gts"][0]["cls"] == 1 and ious.get(fn, 0.0) < 0.50}
        results[name] = {"top_localization": summary, "malignant_miss_filenames": sorted(misses[name])}

    def auc(probabilities, names):
        names = sorted(names)
        labels = [gt[fn]["gts"][0]["cls"] for fn in names]
        p = [probabilities[fn] for fn in names]
        return {"n": len(names), "n_malignant": sum(labels), "roc_auc": float(roc_auc_score(labels, p)),
                "pr_auc_average_precision": float(average_precision_score(labels, p))}

    common = set.intersection(*(set(cohort) for cohort in cohorts.values()))
    common_matched = set.intersection(*(set(cohort) for cohort in matched_cohorts.values()))
    assert len(misses[STANDALONE[0]]) == 5
    for name in STANDALONE:
        results[name]["classification_top1_matched"] = auc(cohorts[name], cohorts[name])
        results[name]["classification_common_top1_matched"] = auc(cohorts[name], common)
        results[name]["classification_best_localized_candidate"] = auc(matched_cohorts[name], matched_cohorts[name])
        results[name]["classification_common_best_localized_candidate"] = auc(matched_cohorts[name], common_matched)
        results[name]["recovered_e2_malignant_misses"] = sorted(misses[STANDALONE[0]] - misses[name])
        results[name]["new_malignant_misses_vs_e2"] = sorted(misses[name] - misses[STANDALONE[0]])
    return results


def calibrate(source, pre_nms, images, gt, rows):
    """Fit the E3 half-shrunk pixel residual on matched training-fold top-1 boxes."""
    by_fold = {fold: {row["group_id"] for row in rows if int(row["fold"]) == fold} for fold in FOLDS}
    calibrated = []
    audit = {}
    top = top_items(source)
    for fold in FOLDS:
        train_folds = [j for j in FOLDS if j != fold]
        training_groups = set.union(*(by_fold[j] for j in train_folds))
        assert not (training_groups & by_fold[fold])
        train = []
        for item in top.values():
            if item["fold"] not in train_folds:
                continue
            rec = gt[item["filename"]]
            if box_iou(item["ref_bbox"], rec["gts"][0]["bbox"]) >= 0.50:
                train.append(edge_residual(item, rec))
        assert train
        median = np.median(train, axis=0)
        assert median.shape == (4,) and np.isfinite(median).all()
        audit[fold] = {"training_folds": train_folds, "training_groups": len(training_groups),
                       "heldout_groups": len(by_fold[fold]), "training_top1_matched": len(train),
                       "median_signed_gt_minus_prediction_px": median.tolist(), "lambda": 0.5}
        for item in pre_nms:
            if item["fold"] == fold:
                image = images[item["filename"]]
                raw = np.asarray(item["ref_bbox"])
                offsets = 0.5 * median / pixel_scale(image.w, image.h)
                box = box_from_edges(box_to_xyxy(raw) + offsets, item["ref_bbox"])
                calibrated.append(image.update(item, box))
    return calibrated, audit


def build(rows, gt):
    caches, signature = load_views(rows)
    seed_audit = audit_independent_seeds()
    seeds = frozen_candidates(rows)
    images = {fn: ImageViews(fn, record, caches) for fn, record in gt.items()}
    buckets, cuts = audit_buckets(rows, gt)
    standalone_diagnostics = standalone(images, gt, buckets["size_quartile"])
    by_law = defaultdict(list)
    for i, item in enumerate(seeds):
        for law, updated in voted_items({**item, "id": i}, images[item["filename"]]):
            by_law[law].append(updated)
    variants, calibration, nms = {}, {}, {}
    for name in LAWS:
        pre_nms = by_law[name]
        variants[name], nms[name] = dedup_voted_candidates(pre_nms, gt)
        calibrated, calibration[name] = calibrate(variants[name], pre_nms, images, gt, rows)
        final_name = name + CALIBRATION
        variants[final_name], nms[final_name] = dedup_voted_candidates(calibrated, gt)

    summaries = {}
    for name, items in variants.items():
        assert {item["filename"] for item in items} == set(gt)
        for item in items:
            reference = seeds[item["id"]]
            assert all(item[key] == reference[key] for key in ("filename", "fold", "s_loc", "p_det"))
        geo, _, top = localization(items, gt, {**buckets["size_quartile"], **buckets["resolution"]})
        summaries[name] = {
            "top_localization": geo, "nms": nms[name],
            "mean_q_top1": {field: float(np.mean([i[field] for i in top.values()]))
                           for field in ("q_bal3", "q_matched_24v")},
            "dfine_matching_raw_views": dict(sorted(Counter(item["p_dfinel_valid_views"] for item in items).items())),
        }
        shares = defaultdict(list)
        for item in top.values():
            for stream, weights in item["edge_weight_shares"].items():
                shares[stream].append(weights)
        summaries[name]["top1_edge_weights"] = {
            stream: {"matched_candidates": len(values), "mean_when_present": np.mean(values, axis=0).tolist()}
            for stream, values in shares.items()
        }
        print(f"{name} {len(items)} candidates, top-1 mean IoU {geo['overall']['mean_iou']:.6f}", flush=True)
    quality_top = max(summaries, key=lambda name: summaries[name]["top_localization"]["overall"]["mean_iou"])
    dump_pickle(GEOMETRY_PATH, {
        "variants": variants, "geometry": summaries, "calibration": calibration, "standalone": standalone_diagnostics,
        "input_view_sha256": signature, "q24_control_geometry": quality_top,
        "area_quartile_cutpoints": cuts, "seeds": len(seeds), "seed_audit": seed_audit,
    })
