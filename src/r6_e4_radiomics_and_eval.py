"""Dataset A radiomics, exact frozen replays, and controlled E4 evaluation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations
import json
import multiprocessing as mp

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from r6_e4_run import FOLDS, GEOMETRIES, OUT, ROOT, dump_pickle, load_pickle, sha256, split_data, write_json
from r6_e4_us_physics import geometry, pixel_box
from eval_det import compute_iou_matrix, xywh_norm_to_xyxy_px
from eval_fliplr_tta import cluster_max_2cls
from eval_official import eval_ultralytics_native
from r6_e1_calibration_and_ranking import (
    BASE, B, SEED, OfficialAP, baseline_probabilities, bootstrap_weights, confidence_arrays,
    evaluate_variant, initialize_workers, label_candidates, paired_stats, prediction_map,
)

MODES = {"cmSafeDual_beta1.0": (1., True), "cmSafeDual_beta0.75": (.75, True), "1Cls": (1., False)}
FEATURES = ("log_hw", "log_area_frac", "yc_depth", "bw_norm", "bh_norm",
            "intra_mean_rel", "intra_median_rel", "intra_q10_rel", "intra_std_rel", "intra_skew",
            "posterior_mean_vs_lateral", "posterior_q25_vs_lateral", "posterior_dark_fraction",
            "halo_mean_rel", "edge_anterior_posterior_ratio", "edge_contrast_mean", "edge_contrast_sd",
            "glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity", "glcm_energy", "glcm_correlation")
BRANCHES = ("p_det_r5ab", "p_det_tri", "p_tight_old", "p_mask_old", "p_e4a_fullimg", "p_e4b_eva02", "p_rad")
META = BRANCHES[1:]
NESTED = ("E4_NestedPlatt_LogitEqual_All4S2_TriPdet", "E4_NestedLogitLR_AllBranches")
CS = (.01, .03, .1, .3, 1., 3., 10.)
REPLAY = {(BASE, "cmSafeDual_beta1.0"): 84.044, (BASE, "1Cls"): 78.933,
          (GEOMETRIES[1], "cmSafeDual_beta0.75"): 85.043, (GEOMETRIES[1], "1Cls"): 79.079,
          (GEOMETRIES[0], "cmSafeDual_beta0.75"): 85.433, (GEOMETRIES[0], "1Cls"): 79.692}
E3 = ROOT/"outputs/r6_e3"


def key(item):
    return item["filename"], tuple(item["ref_bbox"])


def frozen_tables(rows):
    saved = json.loads((ROOT/"outputs/round5b_roi_refiner/oof_enriched_round5b.json").read_text())
    baseline = [{**item, "fold": fold} for fold in FOLDS for item in saved[str(fold)]]
    variants = load_pickle(E3/"geometry_e3.pkl")["variants"]
    scores = load_pickle(E3/"s2_cache_e3.pkl")["scores"]
    tables = {BASE: pd.DataFrame(baseline)}
    for name in GEOMETRIES:
        items = variants[name]
        for item in items:
            seed = baseline[item["id"]]
            assert all(item[field] == seed[field] for field in ("filename", "fold", "s_loc", "p_det"))
        table = pd.DataFrame(items)
        table["p_tight_old"], table["p_mask_old"] = np.asarray([scores[key(item)] for item in items]).T
        tables[name] = table
    expected = {row["filename"]: int(row["fold"]) for row in rows}
    assert len(baseline) == 1928
    for table in tables.values():
        assert set(table.filename) == set(expected)
        assert (table.filename.map(expected) == table.fold).all()
    return tables


def emissions(table, probs, mode, frozen=False):
    quality = table["q_matched" if frozen else "q_matched_18v"].to_numpy()
    return confidence_arrays(np.asarray(probs), table["s_loc"].to_numpy(), np.sqrt(quality), *MODES[mode])


def reference_probs(name, table):
    if name == BASE:
        return baseline_probabilities(table)
    return .5*(table.p_det + .5*(table.p_tight_old+table.p_mask_old))


def replay(tables, gt):
    values = {}
    for name, table in tables.items():
        probs = reference_probs(name, table)
        for mode in MODES:
            score = eval_ultralytics_native(gt, prediction_map(
                table, gt, *emissions(table, probs, mode, frozen=name == BASE)))["score_100"]
            expected = REPLAY.get((name, mode))
            if expected is not None:
                assert round(score, 3) == expected, (name, mode, score, expected)
            values.setdefault(name, {})[mode] = {"score": score, "expected_rounded": expected,
                                                 "asserted": expected is not None}
            print(f"{name} / {mode}: {score:.9f}", flush=True)
    write_json(OUT/"frozen_replay.json", values)
    return values


def triparadigm(table, gt, raw):
    pdet = table.p_det.to_numpy()
    combined = pdet.copy()
    matched = np.zeros(len(table), dtype=int)
    for i, item in enumerate(table.itertuples(index=False)):
        fn = item.filename
        record = gt[fn]
        box = xywh_norm_to_xyxy_px(item.ref_bbox, record["w"], record["h"])
        views = raw[fn]
        assert len(views) == 2
        valid = []
        for boxes, scores in views:
            if len(boxes) and (compute_iou_matrix(box[None, :], boxes)[0] >= .55).any():
                p0, p1 = cluster_max_2cls(box, boxes, scores, iou_thr=.55)
                if max(p0, p1) >= .025:
                    valid.append(p1/(p0+p1+1e-8))
        if valid:
            combined[i] = (2*pdet[i]+np.mean(valid))/3
            matched[i] = len(valid)
    return combined, {str(n): int((matched == n).sum()) for n in range(3)}


def texture(intra):
    quantized = np.minimum(31, (intra*32).astype(np.int32))
    gray = np.arange(32, dtype=float)
    distances = np.abs(gray[:, None]-gray)
    output = []
    for d in (1, 2):
        for dx, dy in ((d, 0), (d, d), (0, d), (-d, d)):
            height, width = quantized.shape
            if abs(dx) >= width or dy >= height:
                continue
            a = quantized[:height-dy, max(0, -dx):min(width, width-dx)]
            b = quantized[dy:, max(0, dx):min(width, width+dx)]
            counts = np.bincount((32*a+b).ravel(), minlength=1024).reshape(32, 32)
            matrix = counts+counts.T
            prob = matrix/matrix.sum()
            marginal = prob.sum(axis=0)
            mu = marginal @ gray
            variance = marginal @ (gray-mu)**2
            covariance = np.sum(prob*(gray[:, None]-mu)*(gray-mu))
            output.append([np.sum(prob*distances**2), np.sum(prob*distances),
                           np.sum(prob/(1+distances**2)), np.sqrt(np.sum(prob**2)),
                           covariance/variance if variance > 1e-12 else 1.])
    return np.mean(output, axis=0) if output else np.array([0., 0., 1., 1., 1.])


def pixel_bounds(box, width, height):
    x1, y1 = np.floor(box[:2]).astype(int)
    x2, y2 = np.ceil(box[2:]).astype(int)
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def edge_contrast(gray, box, iqr):
    x1, y1, x2, y2 = box-.5
    x = np.linspace(x1+.15*(x2-x1), x2-.15*(x2-x1), max(2, int(x2-x1)))
    y = np.linspace(y1+.15*(y2-y1), y2-.15*(y2-y1), max(2, int(y2-y1)))
    offsets = np.arange(1., 4.)[:, None]
    h, w = gray.shape
    result = []
    for axis, edge, tangent, extent in ((0, y1, x, h), (0, y2, x, h), (1, x1, y, w), (1, x2, y, w)):
        minus, plus = edge-offsets, edge+offsets
        valid = ((minus >= 0) & (plus <= extent-1))[:, 0]
        if not valid.any():
            result.append(np.nan)
            continue
        grid = np.broadcast_to(tangent, (int(valid.sum()), len(tangent)))
        a, b = np.broadcast_to(minus[valid], grid.shape), np.broadcast_to(plus[valid], grid.shape)
        coords_a, coords_b = ((a, grid), (b, grid)) if axis == 0 else ((grid, a), (grid, b))
        result.append(float(np.mean(np.abs(map_coordinates(gray, coords_a, order=1) -
                                           map_coordinates(gray, coords_b, order=1)))/iqr))
    anterior, posterior, *_ = result
    available = np.asarray(result)[np.isfinite(result)]
    ratio = anterior/max(posterior, .05) if np.isfinite(anterior+posterior) else 1.
    return ratio, (available.mean() if len(available) else 0.), (available.std() if len(available) else 0.)


def radiomics(gray, box):
    h, w = gray.shape
    bw, bh = box[2:]-box[:2]
    x1, y1, x2, y2 = pixel_bounds(box, w, h)
    hx1, hy1, hx2, hy2 = pixel_bounds(box + [-.35*bw, -.35*bh, .35*bw, .35*bh], w, h)
    post_end = min(h, int(np.ceil(box[3]+max(1.2*bh, .25*h))))
    left = max(0, int(x1-bw))
    right = min(w, int(np.ceil(x2+bw)))
    intra = gray[y1:y2, x1:x2]
    post = gray[y2:post_end, x1:x2].ravel()
    lateral = np.concatenate([gray[y2:post_end, left:x1].ravel(), gray[y2:post_end, x2:right].ravel()])
    halo = np.concatenate([gray[hy1:y1, hx1:hx2].ravel(), gray[y2:hy2, hx1:hx2].ravel(),
                           gray[y1:y2, hx1:x1].ravel(), gray[y1:y2, x2:hx2].ravel()])
    outside = np.ones_like(gray, dtype=bool)
    outside[hy1:hy2, hx1:hx2] = False
    outside[y2:post_end, x1:x2] = False
    ref = gray[outside & (gray > 0)]
    if not ref.size:
        ref = gray[outside] if outside.any() else gray.ravel()
    q1, med, q3 = np.quantile(ref, [.25, .50, .75])
    iqr = max(q3-q1, 1/255)
    intra_mean, intra_sd = intra.mean(dtype=np.float64), intra.std(dtype=np.float64)
    skew = np.mean(((intra-intra_mean)/max(intra_sd, 1/255))**3)
    acoustic = [0., 0., .25]
    if post.size and lateral.size:
        lateral_q25 = np.quantile(lateral, .25)
        acoustic = [(post.mean()-lateral.mean())/iqr, (np.quantile(post, .25)-lateral_q25)/iqr,
                    (post < lateral_q25).mean()]
    return np.asarray([*geometry(box, w, h), bw/w, bh/h, (intra_mean-med)/iqr,
                       (np.median(intra)-med)/iqr, (np.quantile(intra, .10)-med)/iqr, intra_sd/iqr, skew,
                       *acoustic, (halo.mean()-med)/iqr if halo.size else 0.,
                       *edge_contrast(gray, box, iqr), *texture(intra)])


def collect_features(tables, gt):
    by_image = {fn: {tuple(rec["gts"][0]["bbox"])} for fn, rec in gt.items()}
    for name in GEOMETRIES:
        for item in tables[name].itertuples(index=False):
            by_image[item.filename].add(tuple(item.ref_bbox))

    def per_image(item):
        fn, boxes = item
        image = cv2.imread(str(ROOT/"datasetA_train/images"/fn), cv2.IMREAD_GRAYSCALE)
        record = gt[fn]
        w, h = record["w"], record["h"]
        assert image is not None and image.shape == (h, w)
        gray = image.astype(np.float32)/255
        return {(fn, bbox): radiomics(gray, pixel_box(bbox, w, h)) for bbox in sorted(boxes)}

    features = {}
    with ThreadPoolExecutor(6) as pool:
        for subset in pool.map(per_image, by_image.items()):
            features.update(subset)
    assert all(v.shape == (22,) and np.isfinite(v).all() for v in features.values())
    return features


def logistic(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))


def radiomics_models(rows, gt, features):
    names = [row["filename"] for row in rows]
    x = np.stack([features[fn, gt[fn]["gts"][0]["bbox"]] for fn in names])
    y = np.array([int(row["cls"]) for row in rows])
    folds = np.array([int(row["fold"]) for row in rows])
    out = {}
    for outer in FOLDS:
        train = folds != outer
        losses = {}
        for c in CS:
            val_loss = []
            for inner in sorted(set(FOLDS)-{outer}):
                test = folds == inner
                subtrain = train & ~test
                model = logistic(c).fit(x[subtrain], y[subtrain])
                val_loss.append(log_loss(y[test], model.predict_proba(x[test])[:, 1]))
            losses[c] = float(np.mean(val_loss))
        best = min(losses, key=losses.get)
        linear = logistic(best).fit(x[train], y[train])
        boosted = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7, min_samples_leaf=25,
                                                  l2_regularization=2, early_stopping=False,
                                                  random_state=SEED).fit(x[train], y[train])
        out[outer] = linear, boosted, {"C": best, "inner_cv_logloss": losses,
                                      "training_folds": sorted(set(FOLDS)-{outer}),
                                      "n_gt_training_boxes": int(train.sum())}
    return out


def branch_metrics(y, p, wide):
    pred = p >= .5
    pos = y == 1
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "mal_rec": float(pred[pos].mean()), "ben_spec": float((~pred[~pos]).mean()),
            "errors": int((pred != y).sum()), "mal_rec_768x576": float(pred[wide & pos].mean()),
            "mal_768x576_n": int((wide & pos).sum())}


def lesion_evaluation(table, y, top, gt, names):
    y = y[top]
    wide = np.array([(gt[fn]["w"], gt[fn]["h"]) == (768, 576) for fn in table.filename[top]])
    probabilities = {branch: table[branch].to_numpy()[top] for branch in names}
    assert all(np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all() for p in probabilities.values())
    metrics = {branch: branch_metrics(y, p, wide) for branch, p in probabilities.items()}
    mistakes = {branch: (p >= .5) != y for branch, p in probabilities.items()}
    overlap = {}
    for a, b in combinations(BRANCHES, 2):
        ma, mb = mistakes[a], mistakes[b]
        union = int((ma | mb).sum())
        overlap[f"{a} / {b}"] = {"both": int((ma & mb).sum()), "a_only": int((ma & ~mb).sum()),
                                  "b_only": int((mb & ~ma).sum()), "jaccard": float((ma & mb).sum()/max(union, 1))}
    return {"lesions": len(y), "malignant": int(y.sum()), "metrics": metrics, "error_overlap": overlap}


def add_rad(table, models, features, y, top):
    matrix = np.stack([features[item.filename, tuple(item.ref_bbox)] for item in table.itertuples(index=False)])
    p_lr, p_hist = np.empty(len(table)), np.empty(len(table))
    reports = {}
    for fold, (linear, hist, meta) in models.items():
        valid = table.fold.to_numpy() == fold
        p_lr[valid] = linear.predict_proba(matrix[valid])[:, 1]
        p_hist[valid] = hist.predict_proba(matrix[valid])[:, 1]
        matched = valid & top
        importance = permutation_importance(hist, matrix[matched], y[matched], scoring="neg_log_loss",
                                             n_repeats=10, random_state=SEED)
        reports[fold] = {**meta, "standardized_logistic_coefficients": dict(zip(FEATURES, linear[-1].coef_[0])),
                         "hist_permutation_importance": dict(zip(FEATURES, importance.importances_mean))}
    table["p_rad_lr"], table["p_rad_hist"] = p_lr, p_hist
    table["p_rad"] = .5*(p_lr+p_hist)
    top_features = {}
    for method, field in (("logistic", "standardized_logistic_coefficients"),
                          ("hist", "hist_permutation_importance")):
        values = np.asarray([[fold[field][name] for name in FEATURES] for fold in reports.values()])
        ranks = np.argsort(-np.abs(values).mean(axis=0))[:10]
        top_features[method] = [{"feature": FEATURES[i], "mean": float(values[:, i].mean()),
                                 "mean_abs": float(np.abs(values[:, i]).mean()),
                                 "positive_folds": int((values[:, i] > 0).sum()),
                                 "negative_folds": int((values[:, i] < 0).sum())} for i in ranks]
    return {"folds": reports, "top10": top_features, "ensemble": "equal mean of LR and histogram boosting"}


def fixed_fusions(table):
    det, tri, tight, mask, full, eva, rad = (table[col].to_numpy() for col in BRANCHES)
    old_s2 = .5*(tight+mask)
    all_s2 = .25*(tight+mask+full+eva)
    all_tri = .5*(tri+all_s2)
    return {
        "E4_pdetTri_FrozenS2": .5*(tri+old_s2),
        "E4a_FullImg_ReplaceS2": .5*(det+full),
        "E4b_EVA02_ReplaceS2": .5*(det+eva),
        "E4ab_NewS2_ReplaceOld": .5*(det+.5*(full+eva)),
        "E4ab_All4S2_Equal": .5*(det+all_s2),
        "E4ab_All4S2_TriPdet": all_tri,
        "E4ab_NoMask_3S2_TriPdet": .5*(tri+(tight+full+eva)/3),
        "E4abc_All4S2_TriPdet_PlusRad10": .9*all_tri+.1*rad,
    }


def feature_logits(matrix):
    return logit(np.clip(matrix, 1e-6, 1-1e-6))


def nonnegative_logistic(x, y, c):
    # Equivalent to summed log loss plus lambda/2 * ||w||² with lambda=1/C.
    def objective(values):
        weights, intercept = values[:-1], values[-1]
        z = x @ weights + intercept
        residual = expit(z)-y
        loss = (np.logaddexp(0, z)-z*y).sum()+np.dot(weights, weights)/(2*c)
        grad = np.r_[x.T @ residual+weights/c, residual.sum()]
        return loss, grad
    fit = minimize(objective, np.zeros(x.shape[1]+1), jac=True, method="L-BFGS-B",
                   bounds=[(0., None)]*x.shape[1]+[(None, None)], options={"ftol": 1e-12, "maxiter": 1000})
    if not fit.success:
        raise RuntimeError(f"Non-negative logistic regression failed: {fit.message}")
    return fit.x[:-1], float(fit.x[-1])


def nested_fold_records(records, gt, fold_by_name, excludes, validation_fold=None):
    """Require fold provenance for candidate geometry and every upstream prediction."""
    matrices, labels, seen = [], [], set()
    for record in records:
        name = record["filename"]
        fold = fold_by_name[name]
        assert name not in seen and fold not in excludes
        assert validation_fold is None or fold == validation_fold
        seen.add(name)
        fit_folds = record["fit_folds"]
        assert fit_folds.keys() == set(META) | {"geometry"}
        for trained in fit_folds.values():
            assert set(trained) <= set(FOLDS)-set(excludes)-{fold}
        g = gt[name]
        anchor = xywh_norm_to_xyxy_px(g["gts"][0]["bbox"], g["w"], g["h"])
        candidate = xywh_norm_to_xyxy_px(record["bbox"], g["w"], g["h"])
        assert compute_iou_matrix(anchor[None], candidate[None])[0, 0] >= .5
        matrices.append([record[branch] for branch in META])
        labels.append(g["gts"][0]["cls"])
    p = np.asarray(matrices)
    assert p.shape == (len(labels), len(META)) and np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all() and set(labels) == {0, 1}
    return feature_logits(p), np.asarray(labels)


def calibrated_fusions(table, name, rows, gt):
    """Fit only when true second-level OOF upstream predictions are available."""
    path = OUT/"nested_oof_inputs.pkl"
    if not path.is_file():
        blocker = ("The frozen detector, legacy Stage-2 and E3 geometry caches contain one prediction per "
                   "image from upstream fits that include the other folds. Outer-safe inner OOF predictions "
                   "for the frozen branches and geometry are absent. Using those caches to train the "
                   "calibrators would expose outer-fold groups through their training features.")
        return {}, {variant: {"status": "blocked", "reason": blocker} for variant in NESTED}
    data = load_pickle(path)
    assert data["splits_sha256"] == sha256(ROOT/"splits/splits_5fold.csv")
    fold_by_name = {row["filename"]: int(row["fold"]) for row in rows}
    probs = {name: np.empty(len(table)) for name in NESTED}
    audit = {}
    for outer in FOLDS:
        inputs = data["geometries"][name][outer]
        x, y = nested_fold_records(inputs["oof"], gt, fold_by_name, {outer})
        # Hyperparameter validation also excludes the inner validation fold from
        # feature generation for the meta-training rows.
        splits = []
        for inner in sorted(set(FOLDS)-{outer}):
            part = inputs["inner_tuning"][inner]
            inner_x, inner_y = nested_fold_records(part["train"], gt, fold_by_name, {outer, inner})
            valid_x, valid_y = nested_fold_records(part["validation"], gt, fold_by_name, {outer}, inner)
            splits.append((inner_x, inner_y, valid_x, valid_y))
        losses = {}
        for c in CS:
            fold_losses = []
            for train_x, train_y, valid_x, valid_y in splits:
                w, b = nonnegative_logistic(train_x, train_y, c)
                fold_losses.append(log_loss(valid_y, expit(valid_x @ w+b)))
            losses[c] = float(np.mean(fold_losses))
        c = min(losses, key=losses.get)
        w, b = nonnegative_logistic(x, y, c)
        mask = table.fold.to_numpy() == outer
        holdout = feature_logits(table.loc[mask, list(META)].to_numpy())
        probs[NESTED[1]][mask] = expit(holdout @ w+b)
        platt = [nonnegative_logistic(x[:, i:i+1], y, 10.) for i in range(len(META)-1)]
        calibrated = np.column_stack([expit(holdout[:, i]*weight[0]+bias)
                                      for i, (weight, bias) in enumerate(platt)])
        probs[NESTED[0]][mask] = .5*(calibrated[:, 0]+calibrated[:, 1:].mean(axis=1))
        audit[outer] = {"training_lesions": len(y), "C": c, "inner_cv_logloss": losses,
                        "weights": dict(zip(META, w)), "intercept": b,
                        "platt": {name: {"a": float(weight[0]), "b": bias}
                                  for name, (weight, bias) in zip(META, platt)}}
    return probs, {"status": "computed", "folds": audit}


_WORKER_DATA = None


def initialize_metrics(worker_inputs):
    global _WORKER_DATA
    _WORKER_DATA = worker_inputs


def evaluate_metric(task):
    key_name, table, scores = task
    gt, fold_images, group_index, weights = _WORKER_DATA
    _, overlap, *_ = label_candidates(table, gt)
    scorer = OfficialAP(table, gt, overlap)
    initialize_workers((table, gt, scorer, fold_images, group_index, weights))
    result, boots = evaluate_variant(scores)
    print(f"{key_name}: {result['ult']['score_100']:.5f}", flush=True)
    return key_name, result, boots


def evaluate(rows, gt, tables, replayed, jobs):
    raw = load_pickle(ROOT/"outputs/r6_e2/cache_views_dfinel.pkl")["raw"]
    e4a = load_pickle(OUT/"s2_e4a_fullimg.pkl")["scores"]
    e4b = load_pickle(OUT/"s2_e4b_eva02.pkl")["scores"]
    features = collect_features(tables, gt)
    models = radiomics_models(rows, gt, features)
    tasks = []
    lesion, rad, tri, nesting = {}, {}, {}, {}
    for name, table in tables.items():
        frozen = name == BASE
        probabilities = {"reference": reference_probs(name, table)}
        if not frozen:
            table["p_det_r5ab"] = table.p_det.to_numpy()
            table["p_det_tri"], tri[name] = triparadigm(table, gt, raw)
            keys = list(zip(table.filename, map(tuple, table.ref_bbox)))
            table["p_e4a_fullimg"] = [e4a[value]["prob"] for value in keys]
            table["p_e4b_eva02"] = [e4b[value]["prob"] for value in keys]
            y, _, top, _ = label_candidates(table, gt)
            rad[name] = add_rad(table, models, features, y, top)
            lesion[name] = lesion_evaluation(table, y, top, gt, (*BRANCHES, "p_rad_lr", "p_rad_hist"))
            probabilities.update(fixed_fusions(table))
            cal, nesting[name] = calibrated_fusions(table, name, rows, gt)
            probabilities.update(cal)
        for variant, p in probabilities.items():
            for mode in MODES:
                tasks.append(((name, variant, mode), table, emissions(table, p, mode, frozen=frozen)))
    group_index, weights, strata = bootstrap_weights(rows)
    assert weights.shape == (5000, 625) and B == 5000 and SEED == 2026
    fold_images = {fold: [row["filename"] for row in rows if int(row["fold"]) == fold] for fold in FOLDS}
    inputs = gt, fold_images, group_index, weights
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("fork"),
                             initializer=initialize_metrics, initargs=(inputs,)) as pool:
        measured = {key: (result, boot) for key, result, boot in pool.map(evaluate_metric, tasks)}
    refs, results = {}, {}
    for (name, variant, mode), (value, boots) in measured.items():
        if variant == "reference":
            refs.setdefault(name, {})[mode] = value
            assert abs(value["ult"]["score_100"]-replayed[name][mode]["score"]) < 1e-12
            continue
        comparisons = {}
        references = [(BASE, "reference", "1Cls" if mode == "1Cls" else "cmSafeDual_beta1.0"),
                      (GEOMETRIES[0], "reference", mode)]
        if mode == "cmSafeDual_beta0.75":
            references.append((BASE, "reference", mode))
        if name == GEOMETRIES[1]:
            references.append((name, "reference", mode))
        for ref_name, ref_variant, ref_mode in references:
            reference, reference_boot = measured[ref_name, ref_variant, ref_mode]
            comparisons[f"{ref_name}/{ref_mode}"] = paired_stats(value, reference, boots, reference_boot)
        results.setdefault(name, {}).setdefault(variant, {})[mode] = {**value, "comparisons": comparisons}
    result = {"references": refs, "replay": replayed, "detection": results,
              "classification": lesion, "radiomics": rad, "dfinel_matches_by_view_count": tri,
              "nested_calibration": nesting, "bootstrap": {"resamples": B, "groups": 625, "seed": SEED,
                                                             "strata": strata},
              "n_images": len(rows), "features": FEATURES,
              "classification_cohort": "Highest-s_loc candidate among boxes with GT IoU >= 0.50 per image",
              "radiomics_fit": "GT boxes only. C tuned on the other four predefined folds. No detector boxes in fit."}
    dump_pickle(OUT/"paired_bootstrap.pkl", {key: boot for key, (_, boot) in measured.items()})
    write_json(OUT/"e4_results.json", result)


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
