"""Symmetric per-edge voting, crop requests, and label-based geometry diagnostics."""

from collections import defaultdict
from dataclasses import dataclass

from r6_e3_common import EDGES, FAMILIES, dfine, np, pixel_scale, pixel_variance
from eval_det import compute_iou_matrix, xywh_norm_to_xyxy_px

SYM = "E3a_SymEpistemic_VV"
SHARED = "E3a_SharedAleatoric_VV"
EQUAL = "E3a_EqualFamily_FDRwithin"
E2_CHAMP = "E2_Decoupled_VarVoting_R5abSeed_Tri18v_q18"
ZOOM_POOLED = "E3b_Zoom_Pooled24v_SymEpistemic"
ZOOM_STREAM = "E3b_Zoom_6Stream_SharedAleatoric"
ZOOM_REPLACE = "E3b_Zoom_Replace_Q1only"
SCOPES = {"all_Z125": (0.208, True), "Q1Q2": (0.165, False), "Q1only": (0.120, False)}


@dataclass
class Stream:
    mean: np.ndarray
    tau2: np.ndarray
    strength: float
    n: int


def edge_samples(views):
    edges = dfine.box_to_xyxy(np.asarray([view["bbox"] for view in views], dtype=float))
    confidence = np.square([view["s_loc"] for view in views])
    native = np.square([view.get("fdr_edge_std_image", [0.0] * 4) for view in views])
    return edges, confidence, native


def describe_streams(matches, w, h):
    floor = pixel_variance(w, h)
    streams = {}
    aleatoric_samples = []
    for family, views in matches.items():
        if not views:
            continue
        edges, confidence, native = edge_samples(views)
        is_dfine = family.split(":")[-1] == "dfinel"
        weights = confidence[:, None]
        if is_dfine:
            weights = weights / (native + floor)
            aleatoric_samples.extend(zip(confidence, native))
        total = weights.sum(axis=0)
        mean = (weights * edges).sum(axis=0) / total
        tau2 = (weights * (edges - mean) ** 2).sum(axis=0) / total
        streams[family] = Stream(mean, tau2, float(confidence.sum()), len(views))
    replicated = [info.tau2 for info in streams.values() if info.n > 1]
    borrowed = np.mean(replicated, axis=0) if replicated else np.zeros(4)
    for info in streams.values():
        if info.n == 1:
            info.tau2 = borrowed
    shared = np.zeros(4)
    if aleatoric_samples:
        weights, values = zip(*aleatoric_samples)
        shared = np.average(values, axis=0, weights=weights)
    return streams, shared


def box_from_edges(edges, fallback):
    bounded = np.clip(edges, 0, 1)
    if np.all(bounded[2:] - bounded[:2] > 1e-4):
        return dfine.xyxy_to_box(bounded).tolist()
    return fallback


def vote(ref, streams, w, h, *, shared=0.0, equal=False, modifiers=None, mse=None):
    if not streams:
        return ref, {}
    means = np.array([stream.mean for stream in streams.values()])
    if equal:
        weights = np.ones_like(means)
    elif mse is not None:
        weights = 1.0 / np.maximum([mse[family] for family in streams], np.finfo(float).tiny)
    else:
        floor = pixel_variance(w, h)
        weights = np.array([stream.strength / (stream.tau2 + shared + floor)
                            for stream in streams.values()])
    if modifiers is not None:
        weights *= modifiers
    weights /= weights.sum(axis=0)
    return box_from_edges((means * weights).sum(axis=0), ref), dict(zip(streams, weights))


def e2_shares(matches, w, h):
    samples = {family: edge_samples(views) for family, views in matches.items() if views}
    if sum(len(edges) for edges, _, _ in samples.values()) < 2:
        return {}
    variances = {}
    for family, (edges, confidence, _) in samples.items():
        mean = np.average(edges, weights=confidence, axis=0)
        variances[family] = np.average((edges - mean) ** 2, weights=confidence, axis=0)
    replicated = [variances[family] for family in samples if len(samples[family][0]) > 1]
    borrowed = np.mean(replicated, axis=0) if replicated else np.zeros(4)
    floor = pixel_variance(w, h)
    weights = {
        family: (confidence[:, None] / (native + floor + (
            variances[family] if len(edges) > 1 else borrowed))).sum(axis=0)
        for family, (edges, confidence, native) in samples.items()
    }
    return {family: weight / sum(weights.values()) for family, weight in weights.items()}


def summarize_shares(items):
    votes = [item["shares"] for item in items if item["shares"]]
    result = {"candidates": len(items), "candidates_with_votes": len(votes), "families": {}}
    for family in FAMILIES:
        present = [weights[family] for weights in votes if family in weights]
        mean = np.mean(present, axis=0) if present else np.zeros(4)
        result["families"][family] = {
            "candidates_matched": len(present),
            "conditional_fraction": dict(zip(EDGES, mean.tolist())),
            "overall_fraction": dict(zip(EDGES, (mean * len(present) / max(len(votes), 1)).tolist())),
        }
    return result


def prepare_quality(views, w, h):
    edges = []
    offsets = []
    for family_views in views.values():
        for view in family_views:
            if view:
                offsets.append(len(edges))
                edges.extend(xywh_norm_to_xyxy_px(item["bbox"], w, h) for item in view)
    dual_count = sum(bool(view) for family in FAMILIES[:2] for view in views[family])
    return np.asarray(edges), offsets, dual_count


def quality_scores(box, packed, w, h):
    edges, offsets, dual_count = packed
    ious = compute_iou_matrix(xywh_norm_to_xyxy_px(box, w, h)[None], edges)[0]
    per_view = np.maximum.reduceat(ious, offsets) if offsets else np.empty(0)
    scores = []
    for view_ious in (per_view[:dual_count], per_view):
        valid = view_ious[view_ious >= 0.55]
        scores.append(float(valid.mean()) if len(valid) else 0.50)
    return scores


def update_box(item, box, quality, w, h):
    q12, q18 = quality_scores(box, quality, w, h)
    return {**item, "ref_bbox": box, "q_matched": q12, "q_matched_12v": q12, "q_matched_18v": q18}


def crop_request(item, w, h):
    xc, yc, bw, bh = item["ref_bbox"]
    span = float(np.sqrt(bw * bh))
    if item["s_loc"] < 0.05 or span > 0.208 or span <= 0:
        return None
    zoom = float(np.clip(0.26 / span, 1.0, 2.5))
    assert zoom >= 1.25
    crop_w = min(w, max(32, round(w / zoom)))
    crop_h = min(h, max(32, round(h / zoom)))
    ix0 = int(np.clip(round(xc * w - crop_w / 2), 0, w - crop_w))
    iy0 = int(np.clip(round(yc * h - crop_h / 2), 0, h - crop_h))
    return {
        "id": item["id"], "filename": item["filename"], "fold": item["fold"],
        "anchor": item["ref_bbox"], "s_loc": item["s_loc"], "w": w, "h": h, "span": span, "zoom": zoom,
        "pixels": [ix0, iy0, ix0 + crop_w, iy0 + crop_h],
        "window": [ix0 / w, iy0 / h, crop_w / w, crop_h / h],
    }


def zoom_variant_specs():
    for scope, (cutoff, inclusive) in SCOPES.items():
        for variant in (ZOOM_POOLED, ZOOM_STREAM):
            name = variant if inclusive else f"{variant}_{scope}"
            yield name, variant, cutoff, inclusive
    yield ZOOM_REPLACE, ZOOM_REPLACE, 0.120, False


def box_iou(box, target, w=1, h=1):
    left = xywh_norm_to_xyxy_px(box, w, h)
    right = xywh_norm_to_xyxy_px(target, w, h)
    return float(compute_iou_matrix(left[None], right[None])[0, 0])


def top_items(items):
    result = {}
    for item in items:
        name = item["filename"]
        if name not in result or item["s_loc"] > result[name]["s_loc"]:
            result[name] = item
    return result


def edge_residual(item, record):
    scale = pixel_scale(record["w"], record["h"])
    truth = record["gts"][0]["bbox"]
    return (dfine.box_to_xyxy(np.asarray(truth)) -
            dfine.box_to_xyxy(np.asarray(item["ref_bbox"]))) * scale


def geometry_metrics(items, gt, quartiles, devices):
    top = top_items(items)
    ious = {name: box_iou(item["ref_bbox"], gt[name]["gts"][0]["bbox"])
            for name, item in top.items()}
    buckets = {"overall": list(gt), **quartiles, **devices}
    result = {}
    for key, names in buckets.items():
        values = np.array([ious.get(name, 0) for name in names])
        residuals = [edge_residual(top[name], gt[name]) for name in names if ious.get(name, 0) >= 0.5]
        result[key] = {
            "n_images": len(names), "n_top1": sum(name in top for name in names),
            "mean_iou": float(values.mean()), "median_iou": float(np.median(values)),
            "n_matched_at_0.50": len(residuals),
            "edge_mae_px": np.mean(np.abs(residuals), axis=0).tolist() if residuals else None,
            "iou_thresholds": {
                f"{threshold:.2f}": {"count": int((values >= threshold).sum()),
                                     "fraction": float((values >= threshold).mean())}
                for threshold in (0.85, 0.90, 0.95)
            },
        }
    return result
