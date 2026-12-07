#!/usr/bin/env python3
"""Dataset A-only Round 6 E1 calibration and localization ranking ablation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

# Imports from the frozen evaluation pipeline must never create src/__pycache__.
sys.dont_write_bytecode = True
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np
import pandas as pd
import sklearn
import ultralytics
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from ultralytics.utils.metrics import ap_per_class, smooth

from eval_det import (
    AP_IOU_THRS, coco_ap_101, compute_iou_matrix, evaluate_predictions,
    load_gt_from_splits, xywh_norm_to_xyxy_px,
)
from eval_fliplr_tta import cluster_max_2cls
from eval_official import eval_ultralytics_native
from stat_inference import fast_weighted_ap, precompute_class_detections
from verify_sprint_b_champions import run_ultralytics_cm


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/r6_e1"
IMAGES = ROOT / "datasetA_train/images"
LABELS = ROOT / "datasetA_train/labels"
SPLITS = ROOT / "splits/splits_5fold.csv"
CANDIDATES = ROOT / "outputs/round5b_roi_refiner/oof_enriched_round5b.json"
VIEWS = {model: ROOT / f"outputs/sprint_b_ensemble/cache_views_{model}.pkl"
         for model in ("yv8m", "rtdetr")}
FOLDS = tuple(range(5))
B = 5000
SEED = 2026
BASE = "BASE_R5ab"
BASE_1CLS = "BASE_R5ab_1Cls"
BASE_QUALITY = "q_matched"
MIN_CONF = 0.001
MAX_DET = 100
SECONDARY_CAP = 0.249
EXPECTED_BASE = 84.044
GAMMAS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
BETAS = (0.5, 0.75, 1.0)
ALPHAS = (1.0, 10.0, 50.0, 100.0)
CS = (0.05, 0.1, 0.3, 1.0)
PLATEAU_WIDTH = 0.30

BRANCHES = ("det", "det_yv8m", "det_rtdetr", "tight", "mask")
BRANCH_COLUMNS = ("p_det", "p_det_yv8m", "p_det_rtdetr", "p_cls_conv", "r5b_p_cls")
LOGIT_SETS = {3: ("det", "tight", "mask"), 4: ("det_yv8m", "det_rtdetr", "tight", "mask")}
UNC = ("one_minus_q_cross", "one_minus_q_matched", "mean_edge_std", "max_edge_std",
       "abs_diff_det_s2", "abs_diff_tight_mask", "abs_diff_yv8m_rtdetr_p")
PHYSICS = ("log_pixel_ar", "log_norm_area", "posterior_shadow_idx", "intra_peri_contrast",
           "intra_std_norm", "edge_grad_mean", "edge_grad_min")
META_EXTRAS = {
    "E1b_1_Logits+BoundaryUnc": UNC,
    "E1b_2_Logits+USPhysics": PHYSICS,
    "E1b_3_Logits+Unc+USPhysics": UNC + PHYSICS,
}
EDGES = ("std_x1_rel", "std_y1_rel", "std_x2_rel", "std_y2_rel")
GRADIENTS = ("edge_grad_L", "edge_grad_R", "edge_grad_T", "edge_grad_B", "edge_grad_mean", "edge_grad_min")
QUALITY_COLUMNS = (
    "q_matched", "q_cross", "q_cov", "q_joint", "n_views_matched", "s_loc",
    "q_yv8m", "q_rtdetr", "n_yv8m_views", "n_rtdetr_views", "iou_yv8m_vs_rtdetr_640",
) + EDGES + (
    "mean_edge_std", "max_edge_std", "log_pixel_ar", "log_norm_area", "log_area_px", "log_min_side_px",
) + GRADIENTS
TEMP_NAMES = ("E1a_1_TempCal_EqualProb", "E1a_2_TempCal_EqualLogit")
RIDGE_NAMES = ("E1c_1_NestedIoURidge_IoU", "E1c_2_NestedIoURidge_mAPUtil")
HGBR = "E1c_3_NestedIoU_HGBR"


def atomic_write(path, data):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_bytes(data)
    pending.replace(path)


def input_signature(rows):
    files = [CANDIDATES, *VIEWS.values(), SPLITS, *(IMAGES / row["filename"] for row in rows)]
    return {
        str(path.relative_to(ROOT)): (stat.st_size, stat.st_mtime_ns)
        for path in files for stat in [path.stat()]
    }


def matched_views(ref_box, views, w, h):
    matched = []
    for view_id, view in enumerate(views):
        if not view:
            continue
        boxes = np.array([b["bbox"] for b in view])
        corners = np.array([xywh_norm_to_xyxy_px(box, w, h) for box in boxes])
        overlaps = compute_iou_matrix(ref_box[None, :], corners)[0]
        best = int(np.argmax(overlaps))
        if overlaps[best] >= 0.55:
            matched.append((view_id, overlaps[best], boxes[best], view[best]["s_loc"], corners[best]))
    return matched


def weighted_box(matches):
    scores = np.array([item[3] for item in matches]) ** 2
    boxes = np.array([item[2] for item in matches])
    return (scores[:, None] * boxes).sum(axis=0) / max(scores.sum(), 1e-8)


def cross_iou(left, right, w, h):
    if not left or not right:
        return np.nan
    box_a = xywh_norm_to_xyxy_px(weighted_box(left), w, h)
    box_b = xywh_norm_to_xyxy_px(weighted_box(right), w, h)
    return compute_iou_matrix(box_a[None, :], box_b[None, :])[0, 0]


def geometry_features(candidate, views, raw, w, h):
    original = xywh_norm_to_xyxy_px(candidate["bbox"], w, h)
    refined = xywh_norm_to_xyxy_px(candidate["ref_bbox"], w, h)
    separate = []
    for model_raw in raw:
        probabilities = []
        for raw_boxes, raw_scores in model_raw:
            p0, p1 = cluster_max_2cls(original, raw_boxes, raw_scores, iou_thr=0.55)
            probabilities.append(p1 / (p0 + p1 + 1e-8))
        separate.append(np.mean(probabilities))
    np.testing.assert_allclose(np.mean(separate), candidate["p_det"], rtol=0, atol=1e-12)

    yolo, rtdetr = (matched_views(refined, v, w, h) for v in views)
    combined = yolo + rtdetr
    q_matched = np.mean([m[1] for m in combined]) if combined else 0.50
    q_cross = cross_iou(yolo, rtdetr, w, h) if yolo and rtdetr else 0.50 * q_matched
    q_cov = len(combined) / 12
    q_joint = np.sqrt(q_matched * max(q_cross, 0.1))
    np.testing.assert_allclose(
        (q_matched, q_cross, q_cov, q_joint),
        [candidate[k] for k in ("q_matched", "q_cross", "q_cov", "q_joint")],
        rtol=0, atol=1e-12,
    )

    width, height = refined[2:] - refined[:2]
    edge_std = np.full(4, np.nan)
    if combined:
        residuals = np.array([m[4] - refined for m in combined]) / [width, height, width, height]
        edge_std = residuals.std(axis=0)
    stage2 = 0.5 * candidate["p_cls_conv"] + 0.5 * candidate["r5b_p_cls"]
    return {
        "p_det_yv8m": separate[0], "p_det_rtdetr": separate[1],
        "q_matched": candidate["q_matched"], "q_cross": candidate["q_cross"],
        "q_cov": q_cov, "q_joint": q_joint,
        "n_views_matched": len(combined), "n_views_matched_core640": candidate["n_views_matched"],
        "q_yv8m": np.mean([m[1] for m in yolo]) if yolo else np.nan,
        "q_rtdetr": np.mean([m[1] for m in rtdetr]) if rtdetr else np.nan,
        "n_yv8m_views": len(yolo), "n_rtdetr_views": len(rtdetr),
        "iou_yv8m_vs_rtdetr_640": cross_iou([m for m in yolo if m[0] < 2],
                                           [m for m in rtdetr if m[0] < 2], w, h),
        **dict(zip(EDGES, edge_std)),
        "mean_edge_std": edge_std.mean(), "max_edge_std": edge_std.max(),
        "one_minus_q_cross": 1.0 - q_cross, "one_minus_q_matched": 1.0 - q_matched,
        "abs_diff_det_s2": abs(candidate["p_det"] - stage2),
        "abs_diff_tight_mask": abs(candidate["p_cls_conv"] - candidate["r5b_p_cls"]),
        "abs_diff_yv8m_rtdetr_p": abs(separate[0] - separate[1]),
    }


def clipped_bounds(box, w, h):
    x1, y1, x2, y2 = box
    return (
        min(w, max(0, int(np.floor(x1)))), min(h, max(0, int(np.floor(y1)))),
        min(w, max(0, int(np.ceil(x2)))), min(h, max(0, int(np.ceil(y2)))),
    )


def texture_features(gray, gx, gy, fov_std, bbox):
    h, w = gray.shape
    x1, y1, x2, y2 = xywh_norm_to_xyxy_px(bbox, w, h)
    _, _, bw, bh = bbox
    wp, hp = bw * w, bh * h
    assert wp > 0 and hp > 0

    def region(box):
        xa, ya, xb, yb = clipped_bounds(box, w, h)
        return gray[ya:yb, xa:xb]

    # Reuse rounded boundaries so the three tissue samples share a depth interval
    # and the lateral reference excludes any pixels assigned to the lesion strip.
    bottom = y2 + 0.50 * hp
    cone = region((x1 + 0.15 * wp, y2, x2 - 0.15 * wp, bottom))
    left = region((x1 - 0.40 * wp, y2, np.floor(x1), bottom))
    right = region((np.ceil(x2), y2, x2 + 0.40 * wp, bottom))
    n_flank = left.size + right.size
    shadow = np.nan
    if cone.size and n_flank:
        shadow = (cone.mean() - (left.sum() + right.sum()) / n_flank) / fov_std

    cx1, cy1, cx2, cy2 = clipped_bounds((x1, y1, x2, y2), w, h)
    outer = (x1 - 0.175 * wp, y1 - 0.175 * hp, x2 + 0.175 * wp, y2 + 0.175 * hp)
    core = gray[cy1:cy2, cx1:cx2]
    local = region(outer)
    ring_count = local.size - core.size
    contrast, intra_std = np.nan, np.nan
    gradients = np.full(4, np.nan)
    if core.size:
        intra_std = core.std() / fov_std
        if ring_count > 0:
            ring_mean = (local.sum() - core.sum()) / ring_count
            contrast = (core.mean() - ring_mean) / fov_std
        local_std = max(local.std(), 1.0)
        left_x, right_x = np.clip(np.rint([x1, x2]).astype(int), 0, w - 1)
        top_y, bottom_y = np.clip(np.rint([y1, y2]).astype(int), 0, h - 1)
        gradients = np.array([
            gx[cy1:cy2, left_x].mean(), gx[cy1:cy2, right_x].mean(),
            gy[top_y, cx1:cx2].mean(), gy[bottom_y, cx1:cx2].mean(),
        ]) / local_std

    return {
        "log_pixel_ar": np.log(wp / hp), "log_norm_area": np.log(bw * bh),
        "log_area_px": np.log(wp * hp), "log_min_side_px": np.log(min(wp, hp)),
        "posterior_shadow_idx": shadow, "intra_peri_contrast": contrast, "intra_std_norm": intra_std,
        **dict(zip(GRADIENTS, [*gradients, gradients.mean(), gradients.min()])),
    }


def feature_table(rows):
    cache = OUT / "e1_features.pkl"
    signature = input_signature(rows)
    version = 1
    if cache.exists():
        with cache.open("rb") as f:
            saved = pickle.load(f)
        if saved["version"] == version and saved["inputs"] == signature:
            print(f"Loaded {len(saved['features'])} cached feature rows", flush=True)
            return saved["features"]

    with CANDIDATES.open() as f:
        enriched = json.load(f)
    models = []
    for path in VIEWS.values():
        with path.open("rb") as f:
            models.append(pickle.load(f))

    image_rows = {row["filename"]: row for row in rows}
    records = []
    for fold in FOLDS:
        by_image = defaultdict(list)
        for candidate in enriched[str(fold)]:
            by_image[candidate["filename"]].append(candidate)
        for filename, candidates in by_image.items():
            row = image_rows[filename]
            assert int(row["fold"]) == fold
            w, h = int(row["width"]), int(row["height"])
            gray = cv2.imread(str(IMAGES / filename), cv2.IMREAD_GRAYSCALE)
            assert gray is not None and gray.shape == (h, w), filename
            inner = gray[int(0.05 * h):int(0.95 * h), int(0.05 * w):int(0.95 * w)]
            fov_std = max(inner.std(), 1.0)
            gx = abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8))
            gy = abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8))
            yolo, rtdetr = (m["dedup"][filename] + m["ms_aux"][filename] for m in models)
            rtdetr = [[p for p in view if p["det_conf"] >= 0.025] for view in rtdetr]
            assert len(yolo) == len(rtdetr) == 6
            raw = [m["raw"][filename] for m in models]
            assert all(len(v) == 2 for v in raw)
            for candidate in candidates:
                records.append({
                    "filename": filename, "fold": fold, "candidate_index": len(records),
                    "bbox": candidate["bbox"], "ref_bbox": candidate["ref_bbox"],
                    "s_loc": candidate["s_loc"], "p_det": candidate["p_det"],
                    "p_cls_conv": candidate["p_cls_conv"], "r5b_p_cls": candidate["r5b_p_cls"],
                    **geometry_features(candidate, (yolo, rtdetr), raw, w, h),
                    **texture_features(gray, gx, gy, fov_std, candidate["ref_bbox"]),
                })
        print(f"Extracted features through fold {fold} ({len(records)} candidates)", flush=True)
    table = pd.DataFrame.from_records(records)
    assert len(table) == 1928 and table["filename"].nunique() == 637
    atomic_write(cache, pickle.dumps({"version": version, "inputs": signature, "features": table}))
    return table


def label_candidates(table, gt):
    """Keep label-derived targets and training selectors outside the feature cache."""
    labels = np.empty(len(table), dtype=int)
    ious = np.empty(len(table))
    top = np.zeros(len(table), dtype=bool)
    top_unfiltered = top.copy()
    for fn, part in table.groupby("filename", sort=False):
        rec = gt[fn]
        assert len(rec["gts"]) == 1, "This OOF run expects one annotated lesion per image."
        target = rec["gts"][0]
        labels[part.index] = target["cls"]
        w, h = rec["w"], rec["h"]
        gt_box = xywh_norm_to_xyxy_px(target["bbox"], w, h)
        boxes = np.array([xywh_norm_to_xyxy_px(b, w, h) for b in part["ref_bbox"]])
        overlap = compute_iou_matrix(gt_box[None, :], boxes)[0]
        ious[part.index] = overlap
        top_unfiltered[part["s_loc"].idxmax()] = True
        eligible = part[overlap >= 0.5]
        if not eligible.empty:
            top[eligible["s_loc"].idxmax()] = True
    return labels, ious, top, top_unfiltered


def baseline_probabilities(table):
    stage2 = 0.5 * table["p_cls_conv"].to_numpy() + 0.5 * table["r5b_p_cls"].to_numpy()
    return 0.5 * stage2 + 0.5 * table["p_det"].to_numpy()


def confidence_arrays(prob, s_loc, quality, beta, dual):
    primary_cls = (prob >= 0.50).astype(int)
    primary_prob = np.where(primary_cls == 1, prob, 1.0 - prob)
    q_mult = quality
    primary = np.clip(s_loc * primary_prob ** beta * q_mult, 0.0, 1.0)
    if dual:
        secondary = np.clip(0.48 * s_loc * (1.0 - primary_prob) ** beta * q_mult, 0.0, SECONDARY_CAP)
        return np.column_stack((primary_cls, 1 - primary_cls)), np.column_stack((primary, secondary))
    return primary_cls[:, None], primary[:, None]


def prediction_map(table, gt, classifications, scores):
    predictions = {fn: [] for fn in gt}
    for index, (fn, box) in enumerate(zip(table["filename"], table["ref_bbox"])):
        for cls, conf in zip(classifications[index], scores[index]):
            if conf >= MIN_CONF:
                predictions[fn].append({"cls": int(cls), "bbox": box, "conf": float(conf)})
    return predictions


def score_ap(ap):
    return float(75.0 * ap.mean() + 15.0 * ap[:, 0].mean() + 10.0 * ap[1, 0])


class OfficialAP:
    """Reuse immutable box/GT overlaps for inner selection and AP threshold breakdowns."""

    def __init__(self, table, gt, ious):
        by_image = table.groupby("filename", sort=False).indices
        self.images = {
            fn: (np.asarray(by_image.get(fn, []), dtype=int), gt[fn]["gts"][0]["cls"])
            for fn in sorted(gt)
        }
        self.ious = ious

    def evaluate(self, cls, conf, images, with_curves=False):
        target = []
        cls_parts, score_parts, correct_parts = [], [], []
        for fn in images:
            idx, gt_cls = self.images[fn]
            target.append(gt_cls)
            scores = conf[idx].ravel()
            order = np.argsort(-scores, kind="stable")[:MAX_DET]
            order = order[scores[order] >= MIN_CONF]
            if not len(order):
                continue
            labels = cls[idx].ravel()[order]
            overlaps = np.where(labels == gt_cls, self.ious[idx[order // conf.shape[1]]], -1.0)
            correct = np.zeros((len(order), len(AP_IOU_THRS)), dtype=bool)
            best = int(np.argmax(overlaps))
            if overlaps[best] >= 0.50:
                if np.count_nonzero(overlaps == overlaps[best]) == 1:
                    correct[best] = overlaps[best] >= AP_IOU_THRS
                else:
                    # Native matching reverses NumPy's descending sort on eligible IoU ties.
                    for ti, threshold in enumerate(AP_IOU_THRS):
                        eligible = np.flatnonzero(overlaps >= threshold)
                        if len(eligible):
                            winner = eligible[overlaps[eligible].argsort()[-1]]
                            correct[winner, ti] = True
            cls_parts.append(labels)
            score_parts.append(scores[order])
            correct_parts.append(correct)

        results = ap_per_class(
            np.concatenate(correct_parts), np.concatenate(score_parts), np.concatenate(cls_parts),
            np.asarray(target), plot=False,
        )
        ap = results[5]
        assert np.array_equal(results[6], [0, 1])
        return results if with_curves else ap


def c_name(family, c):
    return f"{family}_C={c:g}"


def lr_family(width):
    return f"E1a_{3 if width == 3 else 4}_NestedLogitLR_{width}br"


def quality_name(family, alpha):
    return f"{family}_alpha={alpha:g}"


class FoldModels:
    """Fit all prespecified settings for one training/validation split."""

    def __init__(self, table, labels, ious, matched_top):
        self.folds = table["fold"].to_numpy()
        self.labels = labels
        self.ious = ious
        self.matched_top = matched_top
        self.branch_logits = logit(table[list(BRANCH_COLUMNS)].to_numpy().clip(1e-6, 1 - 1e-6))
        self.features = table
        self.quality_x = table[list(QUALITY_COLUMNS)].to_numpy()
        self.utility = (ious[:, None] >= AP_IOU_THRS).mean(axis=1)

    def predict(self, train_folds, holdout, meta_widths):
        assert holdout not in train_folds and len(set(train_folds)) == len(train_folds)
        train = np.isin(self.folds, train_folds)
        test = self.folds == holdout
        class_fit = train & self.matched_top
        quality_fit = train & (self.ious >= 0.50)
        assert not np.any(test & (class_fit | quality_fit))
        y_cls = self.labels[class_fit]

        calibrations = {}
        z = {}
        for index, name in enumerate(BRANCHES):
            column = self.branch_logits[:, [index]]
            model = LogisticRegression(penalty=None, max_iter=2000, tol=1e-10)
            model.fit(column[class_fit], y_cls)
            slope, intercept = float(model.coef_[0, 0]), float(model.intercept_[0])
            z[name] = slope * column[:, 0] + intercept
            calibrations[name] = {"slope": slope, "intercept": intercept}

        coefficients = {}
        logit3 = np.column_stack([z[b] for b in LOGIT_SETS[3]])
        weights = np.array([0.50, 0.25, 0.25])
        probs = {
            TEMP_NAMES[0]: expit(logit3[test]) @ weights,
            TEMP_NAMES[1]: expit(logit3[test] @ weights),
        }
        for width, branch_names in LOGIT_SETS.items():
            logit_x = np.column_stack([z[b] for b in branch_names])
            columns = [f"z_{b}" for b in branch_names]
            specs = [(lr_family(width), (), CS + ((3.0,) if width == 3 else ()))]
            if width in meta_widths:
                specs += [(f"{name}__{width}br", extra, CS) for name, extra in META_EXTRAS.items()]
            for family, extra, c_values in specs:
                extra_x = self.features[list(extra)].to_numpy()
                x = np.column_stack((logit_x, extra_x))
                x_names = columns + list(extra)
                preprocess = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                           StandardScaler())
                fit_x, test_x = preprocess.fit_transform(x[class_fit]), preprocess.transform(x[test])
                scale = preprocess[-1].scale_
                for c in c_values:
                    name = c_name(family, c)
                    lr = LogisticRegression(C=c, max_iter=2000, tol=1e-10)
                    lr.fit(fit_x, y_cls)
                    probs[name] = lr.predict_proba(test_x)[:, 1]
                    standardized = lr.coef_[0]
                    original_scale = standardized / scale
                    coefficients[name] = {
                        "intercept_standardized": float(lr.intercept_[0]),
                        "standardized": dict(zip(x_names, standardized.tolist())),
                        "per_feature_unit": dict(zip(x_names, original_scale.tolist())),
                        "effective_raw_branch_logit": {
                            b: float(original_scale[i] * calibrations[b]["slope"])
                            for i, b in enumerate(branch_names)
                        },
                    }

        q_predictions, q_coefficients = {}, {}
        transform = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
        q_fit_x = transform.fit_transform(self.quality_x[quality_fit])
        q_test_x = transform.transform(self.quality_x[test])
        train_ious = self.ious[quality_fit]
        for family, target in zip(RIDGE_NAMES, (train_ious, self.utility[quality_fit])):
            for alpha in ALPHAS:
                model = Ridge(alpha=alpha).fit(q_fit_x, target)
                key = quality_name(family, alpha)
                q_predictions[key] = model.predict(q_test_x)
                q_coefficients[key] = dict(zip(QUALITY_COLUMNS, model.coef_.tolist()))

        hgb = HistGradientBoostingRegressor(
            max_depth=2, min_samples_leaf=20, l2_regularization=10.0, max_iter=60,
            learning_rate=0.05, early_stopping=False, random_state=SEED,
        )
        q_predictions[HGBR] = hgb.fit(q_fit_x, train_ious).predict(q_test_x)
        record = {
            "train_folds": list(train_folds), "holdout_fold": holdout,
            "train_class_n": int(class_fit.sum()), "train_class_malignant_n": int(y_cls.sum()),
            "train_quality_n": int(quality_fit.sum()), "holdout_candidates": int(test.sum()),
        }
        return probs, q_predictions, calibrations, coefficients, q_coefficients, record


def merge_fold(destination, updates, mask):
    for name, values in updates.items():
        if name not in destination:
            destination[name] = np.full(len(mask), np.nan)
        destination[name][mask] = values


def meta_schema(mapping, width):
    """Expose the chosen E1b schema under the public variant names."""
    selected = {name: item for name, item in mapping.items() if "__" not in name}
    for family in META_EXTRAS:
        for c in CS:
            selected[c_name(family, c)] = mapping[c_name(f"{family}__{width}br", c)]
    return selected


def quality_multipliers(quality, key, gamma):
    values = quality[key]
    if key != BASE_QUALITY:
        values = values.clip(0.05 if key.startswith(RIDGE_NAMES[1]) else 0.10, 1.0)
    if gamma == 0.5:
        return np.array([value ** 0.5 for value in values.tolist()])
    return values ** gamma


# Every spec is (display name, classifier, quality predictor, gamma, beta).
def classifier_spec(name):
    return name, name, BASE_QUALITY, 0.5, 1.0


def rank_spec(family, gamma, alpha=None):
    key = BASE_QUALITY if family == "E1c_0_qMatched_Sweep" else family
    if alpha is not None:
        key = quality_name(family, alpha)
    prefix = family if key == BASE_QUALITY else key
    return f"{prefix}_gamma={gamma:g}", BASE, key, gamma, 1.0


def power_spec(beta):
    return f"E1c_4_DecoupledRankPower_beta={beta:g}", BASE, BASE_QUALITY, 0.5, beta


def classification_specs():
    return (
        [classifier_spec(name) for name in TEMP_NAMES]
        + [classifier_spec(c_name(lr_family(width), c))
           for width in LOGIT_SETS for c in CS + ((3.0,) if width == 3 else ())]
        + [classifier_spec(c_name(family, c)) for family in META_EXTRAS for c in CS]
    )


def ranking_specs():
    return (
        [rank_spec("E1c_0_qMatched_Sweep", gamma) for gamma in GAMMAS]
        + [rank_spec(family, gamma, alpha) for family in RIDGE_NAMES
           for alpha in ALPHAS for gamma in GAMMAS]
        + [rank_spec(HGBR, gamma) for gamma in GAMMAS]
        + [power_spec(beta) for beta in BETAS]
    )


def adjacent(items):
    return [tuple(items[i:i + 2]) for i in range(len(items) - 1)]


def classifier_neighborhoods():
    group = [tuple(classifier_spec(name) for name in TEMP_NAMES)]
    for width in LOGIT_SETS:
        cs = CS + ((3.0,) if width == 3 else ())
        group += adjacent([classifier_spec(c_name(lr_family(width), c)) for c in cs])
    for family in META_EXTRAS:
        group += adjacent([classifier_spec(c_name(family, c)) for c in CS])
    return group


def ranking_neighborhoods():
    group = adjacent([rank_spec("E1c_0_qMatched_Sweep", g) for g in GAMMAS])
    group += adjacent([rank_spec(HGBR, g) for g in GAMMAS])
    group += [
        tuple(rank_spec(family, gamma, alpha) for alpha in alphas for gamma in gammas)
        for family in RIDGE_NAMES for alphas in adjacent(ALPHAS) for gammas in adjacent(GAMMAS)
    ]
    return group


class InnerComparison:
    """Compare confidence rules on inner out-of-fold predictions only."""

    def __init__(self, scorer, images, prob, quality, s_loc):
        self.scorer = scorer
        self.images = images
        self.pooled = sorted(fn for names in images.values() for fn in names)
        self.prob = prob
        self.quality = quality
        self.s_loc = s_loc
        self.cache = {}
        self.fold_cache = {}
        self.baseline = (BASE, BASE_QUALITY, 0.5, 1.0)
        self.score(self.baseline)

    def score(self, config, by_fold=False):
        cache = self.fold_cache if by_fold else self.cache
        if config in cache:
            return cache[config]
        classifier, quality, gamma, beta = config
        mult = quality_multipliers(self.quality, quality, gamma)
        p = self.prob[classifier]
        values = []
        for dual in (True, False):
            cls, scores = confidence_arrays(p, self.s_loc, mult, beta, dual)
            if by_fold:
                values.append([score_ap(self.scorer.evaluate(cls, scores, f)) for f in self.images.values()])
            else:
                values.append(score_ap(self.scorer.evaluate(cls, scores, self.pooled)))
        cache[config] = np.asarray(values)
        return cache[config]

    def delta(self, config):
        return self.score(config) - self.score(self.baseline)

    def wins(self, config):
        diff = self.score(config, by_fold=True) - self.score(self.baseline, by_fold=True)
        return (diff > 1e-10).sum(axis=1)

    def plateau(self, neighborhoods):
        eligible = []
        for specs in neighborhoods:
            gains = np.array([self.delta(spec[1:]) for spec in specs])
            if (gains <= 1e-10).any() or (np.ptp(gains, axis=0) > PLATEAU_WIDTH).any():
                continue
            mean_gain = gains.mean(axis=0)
            for spec, gain in zip(specs, gains):
                eligible.append((float(mean_gain.min()), float(gain.min()), spec, specs, gains))
        for mean_min, _, spec, neighbors, gains in sorted(eligible, key=lambda item: item[:2], reverse=True):
            wins = self.wins(spec[1:])
            if (wins >= 3).all():
                return {
                    "spec": spec, "neighbors": [item[0] for item in neighbors],
                    "neighbor_gains_dual_then_1cls": gains.tolist(),
                    "inner_wins_dual_then_1cls": wins.tolist(), "min_mean_gain": mean_min,
                }
        return None


def select_inner(scorer, images, probabilities, quality, s_loc):
    undecided = InnerComparison(scorer, images, probabilities, quality, s_loc)
    schema_scores = {
        width: float(np.median([
            undecided.score(classifier_spec(c_name(lr_family(width), c))[1:]).mean() for c in CS
        ])) for width in LOGIT_SETS
    }
    width = max(schema_scores, key=schema_scores.get)
    selector = InnerComparison(scorer, images, meta_schema(probabilities, width), quality, s_loc)
    selections = {
        "classifier": selector.plateau(classifier_neighborhoods()),
        "quality": selector.plateau(ranking_neighborhoods()),
        "beta": selector.plateau(adjacent([power_spec(beta) for beta in BETAS])),
    }

    available = [name for name, result in selections.items() if result is not None]
    tested = []
    best = selector.baseline
    best_gain = 0.0
    for size in range(1, len(available) + 1):
        for components in combinations(available, size):
            chosen = {kind: selections[kind]["spec"] for kind in components}
            classifier = chosen["classifier"][1] if "classifier" in chosen else BASE
            rank = chosen["quality"] if "quality" in chosen else (None, None, BASE_QUALITY, 0.5, 1.0)
            beta = chosen["beta"][-1] if "beta" in chosen else 1.0
            config = (classifier, rank[2], rank[3], beta)
            gains = selector.delta(config)
            wins = selector.wins(config)
            tested.append({
                "components": components, "config": config, "gains_dual_then_1cls": gains.tolist(),
                "wins_dual_then_1cls": wins.tolist(),
            })
            if float(gains.min()) > best_gain + 1e-10 and (wins >= 3).all():
                best, best_gain = config, float(gains.min())
    return width, best, {
        "meta_schema_inner_median_balanced_scores": schema_scores, "meta_logit_width": width,
        "component_plateaus": selections, "tested_combinations": tested, "selected": best,
        "selected_inner_delta_dual_then_1cls": selector.delta(best).tolist(),
        "selected_inner_wins_dual_then_1cls": selector.wins(best).tolist(),
    }


def nested_predictions(table, scorer, labels, ious, top, fold_images):
    fit = FoldModels(table, labels, ious, top)
    s_loc = table["s_loc"].to_numpy()
    q_matched = table["q_matched"].to_numpy()
    baseline = baseline_probabilities(table)
    probs, quality = {BASE: baseline}, {BASE_QUALITY: q_matched}
    combined = {key: np.full(len(table), np.nan) for key in ("prob", "quality", "beta")}
    audit = {}
    for outer in FOLDS:
        train_folds = tuple(k for k in FOLDS if k != outer)
        inner_prob, inner_quality = {BASE: baseline}, {BASE_QUALITY: q_matched}
        inner_records = []
        for inner in train_folds:
            inner_train = tuple(k for k in train_folds if k != inner)
            p, q, _, _, _, record = fit.predict(inner_train, inner, meta_widths=LOGIT_SETS)
            mask = fit.folds == inner
            assert outer not in record["train_folds"] and outer != inner
            merge_fold(inner_prob, p, mask)
            merge_fold(inner_quality, q, mask)
            inner_records.append(record)
        width, config, selection = select_inner(
            scorer, {k: fold_images[k] for k in train_folds}, inner_prob, inner_quality, s_loc,
        )
        p, q, calibrations, weights, q_weights, record = fit.predict(train_folds, outer, meta_widths=(width,))
        p_selected = meta_schema(p, width)
        mask = fit.folds == outer
        merge_fold(probs, p_selected, mask)
        merge_fold(quality, q, mask)
        classifier, q_key, gamma, beta = config
        combined["prob"][mask] = baseline[mask] if classifier == BASE else p_selected[classifier]
        combined["quality"][mask] = quality_multipliers(
            {BASE_QUALITY: q_matched[mask], **q}, q_key, gamma,
        )
        combined["beta"][mask] = beta
        audit[outer] = {
            **record, "inner_splits": inner_records, "selection": selection,
            "branch_calibrators": calibrations, "classifier_coefficients": meta_schema(weights, width),
            "ridge_standardized_coefficients": q_weights,
        }
        print(f"Fold {outer} frozen inner selection ({width} logits) {config}", flush=True)
    assert all(np.isfinite(values).all() for values in (*probs.values(), *quality.values(), *combined.values()))
    return probs, quality, combined, audit


def bootstrap_weights(rows):
    unique_groups = sorted({row["group_id"] for row in rows})
    assert len(unique_groups) == 625
    group_index = {group: i for i, group in enumerate(unique_groups)}
    index_by_filename = {row["filename"]: group_index[row["group_id"]] for row in rows}
    strata = defaultdict(list)
    seen = {}
    for row in rows:
        group = row["group_id"]
        key = int(row["fold"]), int(row["cls"])
        if group not in seen:
            seen[group] = key
            strata[key].append(group_index[group])
        assert seen[group] == key
    arrays = [np.array(values, dtype=np.int32) for _, values in sorted(strata.items())]
    rng = np.random.default_rng(SEED)
    weights = np.zeros((B, len(unique_groups)), dtype=np.float64)
    for gw in weights:
        for array in arrays:
            picks = rng.choice(array, size=len(array), replace=True)
            np.add.at(gw, picks, 1.0)
    assert (weights.sum(axis=1) == len(unique_groups)).all()
    return index_by_filename, weights, {f"{f}/{c}": len(v) for (f, c), v in sorted(strata.items())}


def resample(precomp, weights):
    values = np.empty((len(weights), 2))
    for i, gw in enumerate(weights):
        b50, b5095 = fast_weighted_ap(*precomp[0], gw)
        m50, m5095 = fast_weighted_ap(*precomp[1], gw)
        map5095 = 0.5 * (b5095 + m5095)
        values[i] = 75.0 * map5095 + 15.0 * (0.5 * (b50 + m50)) + 10.0 * m50, map5095
    return values


def ap_summary(ap):
    return {
        "score_100": score_ap(ap), "mAP50_95": float(ap.mean()),
        "ben_AP50_95": float(ap[0].mean()), "mal_AP50_95": float(ap[1].mean()),
        "mAP50": float(ap[:, 0].mean()), "ben_AP50": float(ap[0, 0]), "mal_AP50": float(ap[1, 0]),
        "ap_by_iou": {
            f"{t:.2f}": {"overall": float(ap[:, i].mean()), "benign": float(ap[0, i]),
                         "malignant": float(ap[1, i])}
            for i, t in enumerate(AP_IOU_THRS)
        },
    }


def coco_grid(precomp):
    # Inputs use the same filename order, class-wise max_det and greedy matching as eval_det.
    ap = []
    for _, tp, fp, gt_per_group in precomp:
        tp_cumulative = np.cumsum(tp, axis=0)
        fp_cumulative = np.cumsum(fp, axis=0)
        recall = tp_cumulative / gt_per_group.sum()
        precision = tp_cumulative / np.maximum(tp_cumulative + fp_cumulative, 1e-12)
        ap.append([coco_ap_101(r, p) for r, p in zip(recall.T, precision.T)])
    return np.array(ap)


_EVAL_INPUTS = None


def initialize_workers(inputs):
    global _EVAL_INPUTS
    _EVAL_INPUTS = inputs


def evaluate_variant(data):
    table, gt, scorer, fold_images, gidx, group_weights = _EVAL_INPUTS
    cls, conf = data
    pm = prediction_map(table, gt, cls, conf)
    ult = eval_ultralytics_native(gt, pm, min_conf=MIN_CONF, max_det=MAX_DET)
    curves = scorer.evaluate(cls, conf, scorer.images, with_curves=True)
    detailed = ap_summary(curves[5])
    for metric in ("score_100", "mAP50_95", "mAP50", "ben_AP50", "mal_AP50"):
        np.testing.assert_allclose(detailed[metric], ult[metric], rtol=0, atol=1e-12)
    p, r, f1, x_conf = curves[2], curves[3], curves[9].mean(axis=0), curves[10]
    pr_conf = float(x_conf[smooth(f1, 0.1).argmax()])
    np.testing.assert_allclose(
        [ult["macro_P_bestF1"], ult["macro_R_bestF1"], ult["mal_P_bestF1"],
         ult["mal_R_bestF1"], ult["best_f1_conf"]],
        [p.mean(), r.mean(), p[1], r[1], x_conf[f1.argmax()]],
        rtol=0, atol=1e-12,
    )
    ult.update({k: v for k, v in detailed.items() if k not in ult})
    ult["best_f1_pr_conf_smoothed"] = pr_conf

    cm25 = run_ultralytics_cm(gt, pm, conf_thr=0.25, iou_thr=0.50)
    cmf1 = run_ultralytics_cm(gt, pm, conf_thr=ult["best_f1_conf"], iou_thr=0.50)
    secondary = conf[:, 1] if conf.shape[1] == 2 else np.empty(0)
    assert (secondary <= SECONDARY_CAP).all()
    counts = {
        "cm25": int((secondary > 0.25).sum()),
        "best_f1_cm": int((secondary > max(MIN_CONF, ult["best_f1_conf"])).sum()),
        "best_f1_pr": int((secondary >= max(MIN_CONF, pr_conf)).sum()),
    }

    f_scores = [score_ap(scorer.evaluate(cls, conf, fold_images[k])) for k in FOLDS]
    precomp = [
        precompute_class_detections(gt, pm, gidx, c, min_conf=MIN_CONF, max_det=MAX_DET)
        for c in (0, 1)
    ]
    coco = ap_summary(coco_grid(precomp))
    unit = resample(precomp, np.ones((1, group_weights.shape[1])))[0]
    np.testing.assert_allclose(unit, [coco["score_100"], coco["mAP50_95"]], rtol=0, atol=1e-11)
    boot = resample(precomp, group_weights)
    return {
        "ult": ult, "coco": coco, "cm25": cm25, "cm_best_f1": cmf1,
        "cm25_counts": {"MalTP": cm25[1][1], "MalFP": cm25[1][0] + cm25[1][2],
                        "BgFP": cm25[0][2] + cm25[1][2]},
        "secondary_predictions_at_operating_points_before_max_det": counts,
        "fold_ult_scores": f_scores,
    }, boot


def paired_stats(candidate, base, candidate_boot, base_boot):
    stats = {}
    for i, met in enumerate(("score_100", "mAP50_95")):
        diffs = candidate_boot[:, i] - base_boot[:, i]
        stats[met] = {
            "delta_coco": candidate["coco"][met] - base["coco"][met],
            "delta_official": candidate["ult"][met] - base["ult"][met],
            "ci95": np.percentile(diffs, [2.5, 97.5]).tolist(),
            "p_boot": float(min(1.0, 2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))),
        }
    fold_delta = np.asarray(candidate["fold_ult_scores"]) - base["fold_ult_scores"]
    stats["fold_win_count"] = int((fold_delta > 1e-10).sum())
    stats["fold_official_deltas"] = fold_delta.tolist()
    return stats


def evaluate_all(variants, evaluation_inputs, jobs):
    # Several controls have byte-identical emissions. Share their deterministic evaluation and bootstrap.
    unique, aliases, keys = {}, {}, {}
    for name, (data, _) in variants.items():
        digest = hashlib.sha256(data[0].tobytes() + data[1].tobytes()).digest()
        if digest not in keys:
            keys[digest] = name
            unique[name] = data
        aliases[name] = keys[digest]
    print(f"Evaluating {len(variants)} variants ({len(unique)} distinct emissions), {jobs} worker(s)",
          flush=True)
    if jobs == 1:
        initialize_workers(evaluation_inputs)
        computed = {}
        for name, data in unique.items():
            computed[name] = evaluate_variant(data)
            if len(computed) % 10 == 0:
                print(f"Evaluated {len(computed)}/{len(unique)} distinct emissions", flush=True)
    else:
        computed = {}
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("fork"),
                                 initializer=initialize_workers, initargs=(evaluation_inputs,)) as pool:
            for name, result in zip(unique, pool.map(evaluate_variant, unique.values())):
                computed[name] = result
                if len(computed) % 10 == 0:
                    print(f"Evaluated {len(computed)}/{len(unique)} distinct emissions", flush=True)

    base, base_boot = computed[aliases[BASE]]
    base_1cls, boot_1cls = computed[aliases[BASE_1CLS]]
    results = {}
    for name, (_, config) in variants.items():
        val, boot = computed[aliases[name]]
        paired = {BASE: paired_stats(val, base, boot, base_boot)}
        if config["mode"] == "1Cls":
            paired[BASE_1CLS] = paired_stats(val, base_1cls, boot, boot_1cls)
        results[name] = {**val, "config": config, "comparisons": paired,
                         "prediction_equivalent_to": aliases[name] if aliases[name] != name else None}
    return results


def lesion_metrics(prob, label):
    malignant = label == 1
    extreme = (prob < 0.01) | (prob > 0.99)
    return {
        "n": len(label), "n_malignant": int(malignant.sum()),
        "ROC_AUC": float(roc_auc_score(label, prob)),
        "PR_AUC_AP": float(average_precision_score(label, prob)),
        "LogLoss": float(log_loss(label, prob)),
        "MalRec50": float((prob[malignant] >= 0.50).mean()),
        "BenSpec50": float((prob[~malignant] < 0.50).mean()),
        "mal_correct": int((prob[malignant] >= 0.50).sum()),
        "ben_correct": int((prob[~malignant] < 0.50).sum()),
        "extreme_frac": float(extreme.mean()),
    }


def rank_correlation(ranking, ious, labels, mask):
    return {
        name: float(spearmanr(ranking[take], ious[take]).statistic)
        for name, take in (("overall", mask), ("benign", mask & (labels == 0)),
                           ("malignant", mask & (labels == 1)))
    }


def quality_diagnostics(quality, scores, labels, ious, top, combined):
    diagnostics = {}
    for subset, mask in (("all_matched_candidates", ious >= 0.50), ("top1_matched_lesions", top)):
        corr = lambda value: rank_correlation(value, ious, labels, mask)
        values = {
            "n": int(mask.sum()), "n_malignant": int(labels[mask].sum()),
            "s_loc": corr(scores),
            "baseline_rank": corr(scores * quality_multipliers(quality, BASE_QUALITY, 0.5)),
            "combined_rank": corr(scores * combined["quality"]),
            "models": {},
        }
        for name, raw in quality.items():
            if name == BASE_QUALITY:
                continue
            values["models"][name] = {
                "quality_raw": corr(raw),
                "quality_clipped": corr(quality_multipliers(quality, name, 1.0)),
                "s_loc_times_quality_power": {
                    f"{gamma:g}": corr(scores * quality_multipliers(quality, name, gamma))
                    for gamma in GAMMAS
                },
            }
        diagnostics[subset] = values
    return diagnostics


def coefficient_summary(audit, source, standardized=False):
    by_name = defaultdict(lambda: defaultdict(dict))
    for fold, stats in audit.items():
        for model, terms in stats[source].items():
            if standardized:
                terms = terms["standardized"]
            for feature, weight in terms.items():
                by_name[model][feature][str(fold)] = weight
    summary = {}
    for model, features in by_name.items():
        summary[model] = {}
        for feature, fold_values in features.items():
            values = np.array(list(fold_values.values()))
            summary[model][feature] = {
                "fold_values": fold_values, "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
                "n_positive": int((values > 0).sum()), "n_negative": int((values < 0).sum()),
            }
    return summary


def selected_weight_summary(audit):
    selected = {}
    calibrated = {}
    for fold, fit in audit.items():
        name, q_name, gamma, beta = fit["selection"]["selected"]
        weights = fit["classifier_coefficients"].get(name)
        selected[fold] = {
            "classifier": name, "quality_model": q_name, "gamma": gamma, "beta": beta,
            "classifier_coefficients": weights,
            "ridge_standardized_coefficients": fit["ridge_standardized_coefficients"].get(q_name),
        }
        calibrated[fold] = fit["branch_calibrators"]
    return {"combined_by_fold": selected, "calibrators_by_fold": calibrated,
            "classifier_standardized": coefficient_summary(audit, "classifier_coefficients", standardized=True),
            "ridge_standardized": coefficient_summary(audit, "ridge_standardized_coefficients")}


def subgroup_breakdown(rows, gt, scorer, variants, results):
    names = (BASE, "E1_Combined_cmSafeDual", BASE_1CLS, "E1_Combined_1Cls")
    resolution = defaultdict(list)
    for row in rows:
        resolution[row["res_bucket"]].append(row["filename"])
    areas = {fn: rec["gts"][0]["bbox"][2] * rec["gts"][0]["bbox"][3] for fn, rec in gt.items()}
    cuts = np.quantile(list(areas.values()), [0.25, 0.50, 0.75])
    quartile = defaultdict(list)
    for fn, area in areas.items():
        quartile[f"Q{np.searchsorted(cuts, area, side='left') + 1}"].append(fn)
    assert len(resolution) == 5 and len(quartile) == 4
    outcome = {"gt_normalized_area_cutpoints": cuts.tolist(), "class_ap_curves": {}}
    for dimension, buckets in (("resolution", resolution), ("size_quartile", quartile)):
        outcome[dimension] = {}
        for label, filenames in sorted(buckets.items()):
            subset = sorted(filenames)
            malignant = sum(gt[fn]["gts"][0]["cls"] for fn in subset)
            outcome[dimension][label] = {
                "n_images": len(subset), "n_malignant": malignant,
                "variants": {
                    name: ap_summary(scorer.evaluate(*variants[name][0], subset)) for name in names
                },
            }
    outcome["class_ap_curves"] = {name: results[name]["ult"]["ap_by_iou"] for name in names}
    return outcome


def markdown_table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
    ]


def report_text(result):
    variants = result["variants"]
    meta = result["meta"]
    base = variants[BASE]
    strict_base = variants[BASE_1CLS]
    dual_name, strict_name = "E1_Combined_cmSafeDual", "E1_Combined_1Cls"
    dual, strict = variants[dual_name], variants[strict_name]
    policies = result["fit_audit"]
    lines = [
        "# Round 6 E1 calibration and localization ranking", "",
        "## Material Passport", "",
        f"- Experiment date (UTC) — {meta['run_date']}",
        "- Origin — academic-research-suite experiment-agent run workflow",
        f"- Verification — native evaluator parity and unit-weight bootstrap parity across "
        f"{len(variants)} variants, plus a direct COCO evaluator check for the frozen baseline",
        "- Run command — `/home/stu1/research/isicdm/.venv/bin/python -B -u src/r6_e1_calibration_and_ranking.py`",
        f"- Inputs — Dataset A, {meta['n_images']} images, {meta['n_candidates']} candidates, "
        f"{meta['bootstrap']['groups']} split groups",
        "- Artifacts — `e1_features.pkl`, `e1_results.json`, `e1_report.md`", "",
        "## Main comparison", "",
    ]
    main_rows = []
    for name, record, reference in ((BASE, base, BASE), (dual_name, dual, BASE),
                                    (BASE_1CLS, strict_base, BASE_1CLS), (strict_name, strict, BASE_1CLS)):
        a, b = record["ult"], record["comparisons"][reference]
        d = b["score_100"]
        lo, hi = d["ci95"]
        main_rows.append((name, f"{a['score_100']:.3f}", f"{d['delta_official']:+.3f}",
                          f"{lo:+.3f} to {hi:+.3f}", f"{d['p_boot']:.4f}",
                          f"{b['fold_win_count']}/5", f"{a['mAP50_95']:.4f}"))
    lines += markdown_table(
        ["Configuration", "Official", "Official Δ", "COCO Δ 95% CI", "p_boot", "Fold wins", "mAP@50:95"],
        main_rows,
    )
    for name, record, reference in ((dual_name, dual, BASE), (strict_name, strict, BASE_1CLS)):
        comparison = record["comparisons"][reference]["score_100"]
        gain = comparison["delta_official"]
        lo, hi = comparison["ci95"]
        estimate = "improved" if gain > 1e-10 else "declined" if gain < -1e-10 else "tied"
        interval = "above zero" if lo > 0 else "below zero" if hi < 0 else "includes zero"
        if interval == "includes zero":
            interval_sentence = "Its paired COCO score interval includes zero."
        else:
            interval_sentence = f"Its paired COCO score interval is {interval}."
        lines.append(f"`{name}` {estimate} on pooled official scoring ({gain:+.3f} points). "
                     + interval_sentence)
    fixed = [(name, record) for name, record in variants.items() if name.startswith(("E1a_", "E1b_", "E1c_"))]
    peak_name, peak = max(fixed, key=lambda item: item[1]["ult"]["score_100"])
    peak_stats = peak["comparisons"][BASE]
    score_delta = peak_stats["score_100"]
    lo, hi = score_delta["ci95"]
    baseline_folds = sum(tuple(fit["selection"]["selected"]) == (BASE, BASE_QUALITY, 0.5, 1.0)
                         for fit in policies.values())
    lines += ["", f"The foldwise selector used the complete frozen rule in {baseline_folds}/5 folds. "
              f"The best pooled fixed ablation was `{peak_name}` at {peak['ult']['score_100']:.3f} "
              f"({score_delta['delta_official']:+.3f} official points, "
              f"paired COCO Δ 95% CI [{lo:+.3f}, {hi:+.3f}], "
              f"p_boot={score_delta['p_boot']:.4f}, {peak_stats['fold_win_count']}/5 fold wins). "
              "The interval is descriptive after the grid search."]
    lines += ["", "## Methods and isolation", "",
        "- Candidate boxes, detector caches and classifiers are the frozen Dataset A OOF outputs. "
        "Each E1 outer fit uses the other four folds, and every inner fit uses three of those four. "
        "Inner holdouts select the E1b logit set and the combined confidence rule. "
        "This is a nested evaluation of the E1 layer conditional on the frozen OOF inputs. "
        "Training-feature upstream models can have been trained with images from the current outer fold. "
        "End-to-end cross-fitting would require separate upstream fits for each nesting level.",
        "- Classification uses one candidate per GT, chosen by highest `s_loc` after filtering "
        "to refined-box IoU ≥ 0.50. Quality models use all candidates at IoU ≥ 0.50. "
        "Platt regression uses a free slope and intercept with input probabilities clipped to [1e-6, 1−1e-6]. "
        "Meta-LR and ranking preprocessing uses training-only median imputation and standardization. "
        "Lesion PR-AUC uses average precision.",
        "- Geometry uses the best IoU ≥ 0.55 match per view. RT-DETR deduplicated views use "
        "`det_conf ≥ 0.025`, and raw 640 class scores use the original Round 5a cluster-max rule. "
        "The 640 cross-detector IoU uses each model's score-squared weighted mean box across its matched flips. "
        "Missing per-detector agreement and edge dispersion enter the imputer as missing. "
        "Stage-2 disagreement uses the equal tight/BoxMask blend. The 12-view match count and frozen core "
        "640-view count are stored separately in the cache.",
        "- Texture uses grayscale pixels and the refined box. The FOV proxy is the central 90% of each axis. "
        "Posterior reference means pool available flank pixels at the same depth. The 1.35× box minus the "
        "refined box provides the peritumoral ring. The Sobel signal samples the normal component at each "
        "border and divides by the local 1.35× region intensity SD. These are image-derived proxies.",
        "- E1a and E1b keep the baseline rank multiplier. E1c keeps the frozen class probability. "
        "HGBR targets IoU. The standalone power sweep uses the frozen square-root quality multiplier. "
        "IoU/utility outputs are clipped to [0.10, 1] and [0.05, 1], respectively. All detections use the "
        "0.001 floor. The secondary class has scale 0.48 and a 0.249 cap.",
        "- Each of the five outer policies picked its E1b schema by median inner official score over the "
        "four common LR settings, averaging dual and strict modes. An eligible plateau required positive inner "
        "gain in both modes throughout adjacent settings, at most 0.30 points of spread per mode, and at "
        "least three of four inner-fold wins in both modes for its representative. Ridge used adjacent 2×2 "
        "alpha/gamma blocks. Temperature fusion treated the probability/logit pair as a neighborhood. "
        "Eligible classifier, quality and beta representatives were tested in subsets. The policy chose the "
        "largest smaller gain across the two modes, with baseline fallback.",
        "- The score formula is 75 × mAP@50:95 + 15 × mAP@50 + 10 × MalAP@50. Pooled and per-fold official "
        "scoring use Ultralytics. COCO uses the repository's 101-point greedy matcher. Paired intervals use "
        "the Round 5b COCO-bootstrap definitions on 625 groups, stratified by (fold, class), with identical "
        "shared resamples for every method (B=5,000, seed=2026). The two-sided sign-tail `p_boot` follows "
        "`stat_inference.py`, includes ties, and is unadjusted. A zero indicates zero observed opposite-tail "
        "draws. The bootstrap conditions on the OOF predictions, so it does not capture model refit "
        "uncertainty. Known duplicate groups stay intact. Patient identifiers are unavailable.",
        "- Ultralytics Best-F1 P/R uses the native smoothed F1 optimum. The inherited CM@Best-F1 uses "
        "the unsmoothed curve argmax. Both thresholds and secondary counts are recorded. "
        "CM@0.25 MalFP is predicted malignant on benign GT plus predicted malignant on background.",
        "", "The E1 design draws on boundary uncertainty, multi-view fusion, edge-based ROI selection, "
        "and localization-aware scoring. "
        "[Wang et al.](https://pubmed.ncbi.nlm.nih.gov/35261034/), "
        "[Qi Zhang et al.](https://journals.sagepub.com/doi/full/10.1177/15330338261447344), "
        "[Daoud et al.](https://doi.org/10.3390/s22186721), "
        "[Jiang et al.](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Borui_Jiang_Acquisition_of_Localization_ECCV_2018_paper.php), "
        "[Zhang et al.](https://openaccess.thecvf.com/content/CVPR2021/html/Zhang_VarifocalNet_An_IoU-Aware_Dense_Object_Detector_CVPR_2021_paper.html)",
        "", "## Inner-selected policy by outer fold", "",
    ]
    lines += markdown_table(
        ["Outer fold", "Train folds", "Cls n", "Quality n", "E1b logits", "Selected classifier",
         "Quality", "γ", "β", "Inner Δ dual / 1Cls"],
        [(fold, ", ".join(map(str, fit["train_folds"])), fit["train_class_n"], fit["train_quality_n"],
          fit["selection"]["meta_logit_width"], fit["selection"]["selected"][0],
          fit["selection"]["selected"][1], fit["selection"]["selected"][2], fit["selection"]["selected"][3],
          " / ".join(f"{x:+.3f}" for x in fit["selection"]["selected_inner_delta_dual_then_1cls"]))
         for fold, fit in policies.items()],
    )

    lesion = result["lesion_classification"]
    cal_prob = lesion[TEMP_NAMES[0]]
    e1b = [v for name, v in lesion.items() if name.startswith("E1b_")]
    lines += ["## E1a and E1b matched-lesion classification", "",
              f"Matched sample coverage is {meta['top_matched_n']}/{meta['n_images']} images. "
              f"Highest-confidence-first matching without replacement of a sub-0.50 top box yielded "
              f"{meta['unfiltered_top_matched_n']} qualifying lesions. Log loss uses scikit-learn's "
              "floating-point endpoint handling on the scored probabilities.", "",
              f"Equal-probability calibration changed malignant recall from {lesion[BASE]['MalRec50']:.1%} "
              f"to {cal_prob['MalRec50']:.1%} at {cal_prob['BenSpec50']:.1%} benign specificity. "
              f"Its LogLoss was {cal_prob['LogLoss']:.4f} versus {lesion[BASE]['LogLoss']:.4f} for R5ab. "
              f"The strongest E1b lesion PR-AUC was {max(v['PR_AUC_AP'] for v in e1b):.4f} "
              f"versus {lesion[BASE]['PR_AUC_AP']:.4f} for R5ab.", ""]
    lines += markdown_table(
        ["Variant", "N", "ROC-AUC", "PR-AUC", "LogLoss", "MalRec@0.5", "BenSpec@0.5", "Extreme p"],
        [(name, r["n"], f"{r['ROC_AUC']:.4f}", f"{r['PR_AUC_AP']:.4f}", f"{r['LogLoss']:.4f}",
          f"{r['MalRec50']:.3%}", f"{r['BenSpec50']:.3%}", f"{r['extreme_frac']:.1%}")
         for name, r in lesion.items()],
    )
    lines += ["## E1c held-out IoU prediction", "",
              "Each triplet gives Spearman ρ for overall / benign / malignant. "
              "The JSON includes top-1 matched lesions, all matched candidates, clipped predictor correlations "
              "and every correlation after multiplying by `s_loc` and applying γ.", ""]
    diag = result["quality_diagnostics"]
    rho = lambda values: " / ".join(f"{v:+.3f}" for v in values.values())
    rank_rows = [(name, rho(diag["all_matched_candidates"][key]), rho(diag["top1_matched_lesions"][key]))
                 for name, key in (("s_loc", "s_loc"), ("s_loc × √q_matched", "baseline_rank"),
                                   ("s_loc × selected quality", "combined_rank"))]
    rank_rows += [(name, rho(values["quality_raw"]), rho(diag["top1_matched_lesions"]["models"][name]["quality_raw"]))
                  for name, values in diag["all_matched_candidates"]["models"].items()]
    lines += markdown_table(["Predictor", f"All matched (n={diag['all_matched_candidates']['n']})",
                              f"Top-1 matched (n={diag['top1_matched_lesions']['n']})"], rank_rows)
    lines += ["## Score ranges across the full sweep", "",
              "Ranges show all evaluated settings within each family. Individual rows follow. "
              "The pooled maxima describe this dataset and did not select the combined fold policy.", ""]
    families = defaultdict(list)
    for name, record in variants.items():
        families[record["config"]["family"]].append((name, record))
    family_rows = []
    for family, group in families.items():
        if not family.startswith(("E1a", "E1b", "E1c")):
            continue
        champion, record = max(group, key=lambda item: item[1]["ult"]["score_100"])
        points = [x["ult"]["score_100"] for _, x in group]
        family_rows.append((family, len(group), f"{min(points):.3f} to {max(points):.3f}",
                            champion, f"{record['ult']['score_100'] - base['ult']['score_100']:+.3f}"))
    lines += markdown_table(["Family", "Settings", "Official range", "Pooled maximum", "Max Δ"], family_rows)

    lines += ["## All variants and both score conventions", "",
              "AP columns below use the official evaluator. JSON includes official and COCO AP at all "
              "ten thresholds by class.", ""]
    score_rows, op_rows, inference_rows = [], [], []
    for name, r in variants.items():
        a, cm = r["ult"], r["cm25_counts"]
        score_rows.append((name, f"{a['score_100']:.3f}", f"{r['coco']['score_100']:.3f}",
                           *(f"{a[metric]:.4f}" for metric in
                             ("mAP50_95", "ben_AP50_95", "mal_AP50_95", "mAP50", "mal_AP50")),
                           *(f"{a['ap_by_iou'][t]['overall']:.4f}" for t in ("0.75", "0.85", "0.90", "0.95"))))
        tail = r["secondary_predictions_at_operating_points_before_max_det"]
        op_rows.append((name, f"{a['macro_P_bestF1']:.4f} / {a['macro_R_bestF1']:.4f}",
                        f"{a['mal_P_bestF1']:.4f} / {a['mal_R_bestF1']:.4f}",
                        f"{a['best_f1_conf']:.3f} / {a['best_f1_pr_conf_smoothed']:.3f}",
                        cm["MalTP"], cm["MalFP"], cm["BgFP"], f"{tail['best_f1_cm']} / {tail['best_f1_pr']}"))
        for reference, comparison in r["comparisons"].items():
            ds, dm = comparison["score_100"], comparison["mAP50_95"]
            s_lo, s_hi = ds["ci95"]
            m_lo, m_hi = dm["ci95"]
            inference_rows.append((name, reference, " / ".join(f"{x:.3f}" for x in r["fold_ult_scores"]),
                                   f"{comparison['fold_win_count']}/5", f"{ds['delta_official']:+.3f}",
                                   f"{ds['delta_coco']:+.3f}", f"{s_lo:+.3f} to {s_hi:+.3f}",
                                   f"{ds['p_boot']:.4f}", f"{dm['delta_coco']:+.5f}",
                                   f"{m_lo:+.5f} to {m_hi:+.5f}", f"{dm['p_boot']:.4f}"))
    lines += markdown_table(
        ["Variant", "Official", "COCO", "mAP50:95", "Ben AP50:95", "Mal AP50:95", "mAP50",
         "Mal AP50", "AP75", "AP85", "AP90", "AP95"], score_rows,
    )
    lines += ["## Operating points", ""]
    lines += markdown_table(
        ["Variant", "Best-F1 macro P/R", "Best-F1 mal P/R", "F1 threshold raw/smooth", "MalTP@.25",
         "MalFP@.25", "BgFP@.25", "Secondary at F1 raw/smooth"], op_rows,
    )
    lines += ["## Per-fold official scores and paired group bootstrap", ""]
    lines += markdown_table(
        ["Variant", "Reference", "Official F0 / F1 / F2 / F3 / F4", "Wins", "Δ official",
         "Δ COCO", "Δ score 95% CI", "p_boot score", "Δ mAP50:95 COCO", "Δ mAP50:95 95% CI",
         "p_boot mAP"], inference_rows,
    )

    subs = result["subgroups"]
    q_cuts = ", ".join(f"{v:.5f}" for v in subs["gt_normalized_area_cutpoints"])
    lines += ["## Resolution, lesion size and class", "",
              f"Size uses GT normalized box area. The quartile cutpoints are {q_cuts}. "
              "Each subset keeps all predictions on its images.", ""]
    subgroup_rows = []
    for kind in ("resolution", "size_quartile"):
        for bucket, sub in subs[kind].items():
            for name, ref in ((dual_name, BASE), (strict_name, BASE_1CLS)):
                a, b = sub["variants"][name], sub["variants"][ref]
                subgroup_rows.append((bucket, sub["n_images"], sub["n_malignant"],
                                      variants[name]["config"]["mode"], f"{b['score_100']:.3f}",
                                      f"{a['score_100']:.3f}", f"{a['score_100'] - b['score_100']:+.3f}",
                                      f"{b['mAP50_95']:.4f} → {a['mAP50_95']:.4f}",
                                      f"{b['ben_AP50_95']:.4f} → {a['ben_AP50_95']:.4f}",
                                      f"{b['mal_AP50_95']:.4f} → {a['mal_AP50_95']:.4f}"))
    lines += markdown_table(
        ["Bucket", "N", "Mal N", "Mode", "Base score", "E1 score", "Score Δ",
         "mAP50:95", "Ben AP50:95", "Mal AP50:95"], subgroup_rows,
    )
    lines += markdown_table(
        ["Variant", "Class", *(f"AP@{t:.2f}" for t in AP_IOU_THRS)],
        [(name, label, *(f"{curve[f'{t:.2f}'][label]:.4f}" for t in AP_IOU_THRS))
         for name, curve in subs["class_ap_curves"].items() for label in ("benign", "malignant")],
    )

    lines += ["## Cross-fold coefficient stability", "",
              "Coefficient order is fold 0 to 4. A dash indicates the fold used a different logit schema. "
              "The JSON stores every LR and Ridge coefficient along with the selected models and branch "
              "weights on the original logit scale.", ""]
    coeff = result["weight_stability"]
    lines += markdown_table(
        ["Branch", "Platt slope by fold", "Platt intercept by fold"],
        [(b, " / ".join(f"{a[b]['slope']:+.3f}" for a in coeff["calibrators_by_fold"].values()),
          " / ".join(f"{a[b]['intercept']:+.3f}" for a in coeff["calibrators_by_fold"].values()))
         for b in BRANCHES],
    )
    lines += markdown_table(
        ["Combined outer fold", "Classifier", "Effective raw logit weights", "Quality model", "γ", "β"],
        [(fold, chosen["classifier"],
          ", ".join(f"{k} {v:+.3f}" for k, v in
                    chosen["classifier_coefficients"]["effective_raw_branch_logit"].items())
          if chosen["classifier_coefficients"] else "Fixed fusion",
          chosen["quality_model"], chosen["gamma"], chosen["beta"])
         for fold, chosen in coeff["combined_by_fold"].items()],
    )
    lines += markdown_table(
        ["E1b combined feature model", "Feature", "Standardized coefficient by fold", "Mean ± SD", "Sign +/−"],
        [(name, feature,
          " / ".join(f"{terms['fold_values'][str(k)]:+.3f}" if str(k) in terms["fold_values"] else "—"
                     for k in FOLDS),
          f"{terms['mean']:+.3f} ± {terms['sd']:.3f}" if terms["sd"] is not None else f"{terms['mean']:+.3f}",
          f"{terms['n_positive']}/{terms['n_negative']}")
         for name, features in coeff["classifier_standardized"].items() if name.startswith("E1b_3_")
         for feature, terms in features.items()],
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=min(8, len(os.sched_getaffinity(0))),
                        help="Parallel evaluation workers")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with SPLITS.open() as f:
        rows = list(csv.DictReader(f))
    gt = load_gt_from_splits(SPLITS, LABELS)
    assert list(gt) == sorted(gt), "COCO point estimates and bootstrap require identical tie order."
    assert all(gt[r["filename"]]["gts"][0]["cls"] == int(r["cls"]) for r in rows)
    table = feature_table(rows)
    labels, ious, top, unfiltered_top = label_candidates(table, gt)
    fold_images = {k: [fn for fn in gt if gt[fn]["fold"] == k] for k in FOLDS}
    scorer = OfficialAP(table, gt, ious)
    s_loc = table["s_loc"].to_numpy()
    base_prob = baseline_probabilities(table)
    baseline_quality = {BASE_QUALITY: table["q_matched"].to_numpy()}
    base_mult = quality_multipliers(baseline_quality, BASE_QUALITY, 0.5)
    base_emissions = confidence_arrays(base_prob, s_loc, base_mult, 1.0, True)
    base_pm = prediction_map(table, gt, *base_emissions)
    baseline = eval_ultralytics_native(gt, base_pm, min_conf=MIN_CONF, max_det=MAX_DET)
    assert abs(baseline["score_100"] - EXPECTED_BASE) < 0.01
    assert round(baseline["score_100"], 3) == EXPECTED_BASE
    assert [round(baseline[m], 4) for m in ("mAP50_95", "mAP50", "mal_AP50")] == [0.8024, 0.9637, 0.9408]
    np.testing.assert_allclose(score_ap(scorer.evaluate(*base_emissions, gt)),
                               baseline["score_100"], rtol=0, atol=1e-12)
    base_coco = evaluate_predictions(gt, base_pm, op_confs=(0.25,))["overall"]
    print(f"{BASE} native score = {baseline['score_100']:.9f}", flush=True)

    gidx, weights, strata = bootstrap_weights(rows)
    with threadpool_limits(limits=1):
        probs, quality, combined, audit = nested_predictions(table, scorer, labels, ious, top, fold_images)
        variants = {
            BASE: (base_emissions, {"mode": "cmSafeDual", "family": "baseline"}),
            BASE_1CLS: (confidence_arrays(base_prob, s_loc, base_mult, 1.0, False),
                        {"mode": "1Cls", "family": "baseline"}),
        }
        for name, classifier, q_key, gamma, beta in classification_specs() + ranking_specs():
            config = {"mode": "cmSafeDual", "family": name.split("_C=")[0].split("_alpha=")[0]
                      .split("_gamma=")[0].split("_beta=")[0],
                      "classifier": classifier, "quality": q_key, "gamma": gamma, "beta": beta}
            emissions = confidence_arrays(probs[classifier], s_loc,
                                          quality_multipliers(quality, q_key, gamma), beta, True)
            variants[name] = emissions, config
        for name, dual in (("E1_Combined_cmSafeDual", True), ("E1_Combined_1Cls", False)):
            emissions = confidence_arrays(combined["prob"], s_loc, combined["quality"], combined["beta"], dual)
            variants[name] = emissions, {"mode": "cmSafeDual" if dual else "1Cls", "family": "E1_Combined"}
        assert len(variants) == 90
        results = evaluate_all(variants, (table, gt, scorer, fold_images, gidx, weights), args.jobs)

    for m, n in (("mAP50", "mAP50"), ("mAP50_95", "mAP50_95"),
                 ("mal_AP50", "malignant_AP50"), ("ben_AP50_95", "benign_AP50_95"),
                 ("mal_AP50_95", "malignant_AP50_95")):
        np.testing.assert_allclose(results[BASE]["coco"][m], base_coco[n], rtol=0, atol=1e-12)
    assert round(results[BASE]["coco"]["score_100"], 3) == 83.814
    key_variants = (BASE, BASE_1CLS, "E1_Combined_cmSafeDual", "E1_Combined_1Cls")
    for name in key_variants:
        pm = prediction_map(table, gt, *variants[name][0])
        for fold, filenames in fold_images.items():
            native = eval_ultralytics_native({fn: gt[fn] for fn in filenames}, pm)
            np.testing.assert_allclose(native["score_100"], results[name]["fold_ult_scores"][fold],
                                       rtol=0, atol=1e-12)
    for name, row in results.items():
        tail = row["secondary_predictions_at_operating_points_before_max_det"]
        assert tail["cm25"] == 0
        if name.startswith("E1c_4_"):
            assert tail["best_f1_cm"] == tail["best_f1_pr"] == 0, (name, tail)

    lesion_prob = {
        BASE: base_prob, "raw_det": table["p_det"].to_numpy(),
        "raw_tight": table["p_cls_conv"].to_numpy(), "raw_mask": table["r5b_p_cls"].to_numpy(),
        **{name: probs[name] for name, *_ in classification_specs()},
        "E1_Combined": combined["prob"],
    }
    result = {
        "meta": {
            "run_date": datetime.now(timezone.utc).date().isoformat(), "elapsed_seconds": time.monotonic() - start,
            "n_images": len(gt), "n_candidates": len(table), "top_matched_n": int(top.sum()),
            "unfiltered_top_matched_n": int((unfiltered_top & (ious >= 0.50)).sum()),
            "quality_train_eligible_n": int((ious >= 0.50).sum()),
            "candidate_counts_by_fold": table["fold"].value_counts().sort_index().to_dict(),
            "feature_missing_counts": {k: int(v) for k, v in table.isna().sum().items() if v > 0},
            "inputs": {"enriched_candidates": str(CANDIDATES.relative_to(ROOT)),
                       "views": [str(p.relative_to(ROOT)) for p in VIEWS.values()],
                       "images": str(IMAGES.relative_to(ROOT)), "labels": str(LABELS.relative_to(ROOT)),
                       "splits": str(SPLITS.relative_to(ROOT))},
            "bootstrap": {"B": B, "seed": SEED, "groups": weights.shape[1], "strata": strata,
                          "weight_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
                          "estimand": "paired COCO 101-pt score and mAP50:95"},
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                         "sklearn": sklearn.__version__, "ultralytics": ultralytics.__version__},
        },
        "variants": results, "fit_audit": audit, "weight_stability": selected_weight_summary(audit),
        "lesion_classification": {name: lesion_metrics(p[top], labels[top]) for name, p in lesion_prob.items()},
        "quality_diagnostics": quality_diagnostics(quality, s_loc, labels, ious, top, combined),
        "subgroups": subgroup_breakdown(rows, gt, scorer, variants, results),
    }
    atomic_write(OUT / "e1_results.json", (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    report = report_text(result)
    atomic_write(OUT / "e1_report.md", report.encode())
    for name in key_variants:
        row = results[name]
        print(f"{name:24s} Official={row['ult']['score_100']:.3f} COCO={row['coco']['score_100']:.3f}")
    print("Subgroup official scores by mode (baseline → E1)")
    for category in ("resolution", "size_quartile"):
        for name, sub in result["subgroups"][category].items():
            values = sub["variants"]
            print(f"  {name:10s} N={sub['n_images']:3d} dual "
                  f"{values[BASE]['score_100']:.3f} → {values['E1_Combined_cmSafeDual']['score_100']:.3f}  "
                  f"1Cls {values[BASE_1CLS]['score_100']:.3f} → {values['E1_Combined_1Cls']['score_100']:.3f}")
    for label in ("benign", "malignant"):
        for mode in ("cmSafeDual", "1Cls"):
            ref = BASE if mode == "cmSafeDual" else BASE_1CLS
            ap_base = results[ref]["ult"]["ap_by_iou"]
            ap = results[f"E1_Combined_{mode}"]["ult"]["ap_by_iou"]
            print(f"  {label:9s} {mode:10s} AP@.50–.95 "
                  + " / ".join(f"{ap_base[t][label]:.3f}→{ap[t][label]:.3f}" for t in ap))
    print("Cross-fold Platt coefficients (folds 0–4)")
    calibrators = result["weight_stability"]["calibrators_by_fold"]
    for branch in BRANCHES:
        slopes = " / ".join(f"{entry[branch]['slope']:+.3f}" for entry in calibrators.values())
        intercepts = " / ".join(f"{entry[branch]['intercept']:+.3f}" for entry in calibrators.values())
        print(f"  {branch:12s} slopes {slopes} | intercepts {intercepts}")
    print(f"Saved feature cache, results and report under {OUT}", flush=True)


if __name__ == "__main__":
    main()
