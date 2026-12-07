"""Deterministic ultrasound augmentation, image geometry, and token pooling."""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

HALO = 0.35


def clip_box(box, width, height):
    box = np.clip(np.asarray(box, dtype=np.float64), 0, [width, height, width, height])
    if not ((box[2:] - box[:2]) > 0).all():
        raise ValueError(f"Degenerate box: {box}")
    return box


def pixel_box(bbox, width, height):
    x, y, w, h = bbox
    return clip_box([(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height],
                    width, height)


def flip_box(box, width):
    return np.array([width-box[2], box[1], width-box[0], box[3]])


def geometry(box, width, height):
    w, h = box[2:] - box[:2]
    return np.array([np.log(h/w), np.log(w*h/(width*height)), (box[1]+box[3])/(2*height)],
                    dtype=np.float32)


def jitter_box(box, width, height, rng):
    w, h = box[2:] - box[:2]
    magnitude = rng.choice([0.03, 0.09, 0.18], p=[0.15, 0.70, 0.15])
    return clip_box(box + rng.uniform(-magnitude, magnitude, 4)*[w, h, w, h], width, height)


def transform_box(box, matrix):
    x1, y1, x2, y2 = box
    corners = np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]])
    transformed = corners @ matrix[:, :2].T + matrix[:, 2]
    return np.concatenate([transformed.min(axis=0), transformed.max(axis=0)])


def warp(image, matrix, size, border=cv2.BORDER_CONSTANT):
    # OpenCV pixel centers are integers. Anatomical coordinates use pixel edges.
    pixel_matrix = matrix.copy()
    pixel_matrix[:, 2] += matrix[:, :2] @ np.array([0.5, 0.5]) - 0.5
    return cv2.warpAffine(image, pixel_matrix, size, flags=cv2.INTER_LINEAR, borderMode=border)


def augment(image, box, rng):
    height, width = image.shape[:2]
    image = image.astype(np.float32) / 255
    box = jitter_box(box, width, height, rng)
    if rng.random() < 0.5:
        image, box = image[:, ::-1], flip_box(box, width)
    matrix = cv2.getRotationMatrix2D((width/2, height/2), rng.uniform(-8, 8), rng.uniform(.90, 1.10))
    matrix[:, 2] += rng.uniform(-.04, .04, 2) * [width, height]
    shifted = transform_box(box, matrix)
    if (np.minimum(shifted[2:], [width, height]) > np.maximum(shifted[:2], 0)).all():
        image = warp(image, matrix, (width, height), cv2.BORDER_REFLECT_101)
        box = clip_box(shifted, width, height)
    if rng.random() < .50:
        depth = np.linspace(0, 1, height, dtype=np.float32)
        image *= np.exp(-rng.uniform(-.25, .35)*depth)[:, None, None]
    if rng.random() < .35:
        y, x = np.ogrid[:height, :width]
        cx, cy = rng.uniform(.1, .9, 2)*[width, height]
        sx, sy = rng.uniform(.05, .16)*width, rng.uniform(.20, .45)*height
        lobe = np.exp(-.5*(((x-cx)/sx)**2 + ((y-cy)/sy)**2))
        image += rng.uniform(-.18, .18)*lobe[..., None]
    if rng.random() < .35:
        image *= 1 + rng.standard_normal((height, width, 1), dtype=np.float32)*rng.uniform(.02, .07)
    if rng.random() < .50:
        image = np.clip(image, 0, 1)**rng.uniform(.82, 1.22)
    if rng.random() < .50:
        image = (image-.5)*rng.uniform(.82, 1.18)+.5+rng.uniform(-.18, .18)
    if rng.random() < .50:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        image = np.repeat(gray[..., None], 3, axis=2)
    return np.clip(image, 0, 1), box


def prepare(image, box, branch, size, mean, std):
    height, width = image.shape[:2]
    if branch == "fullimg":
        scale = size/max(width, height)
        left, top = (width-size/scale)/2, (height-size/scale)/2
    else:
        bw, bh = box[2:] - box[:2]
        left, top = box[:2] - [.45*bw, .40*bh]
        right, bottom = box[2:] + [.45*bw, max(.85*bh, .50*bw)]
        span = max(right-left, bottom-top)
        left, top = (left+right-span)/2, (top+bottom-span)/2
        scale = size/span
    matrix = scale*np.array([[1, 0, -left], [0, 1, -top]])
    valid = clip_box(transform_box([0, 0, width, height], matrix), size, size)
    out_box = clip_box(transform_box(box, matrix), size, size)
    coords = np.arange(size)+.5
    xs, ys = coords[None, :], coords[:, None]
    in_view = (xs >= valid[0]) & (xs < valid[2]) & (ys >= valid[1]) & (ys < valid[3])
    if image.dtype == np.uint8:
        resized = warp(image, matrix, (size, size)).astype(np.float32) / 255
    else:
        resized = warp(image, matrix, (size, size))
    resized = (resized-mean)/std
    resized[~in_view] = 0
    if branch == "fullimg":
        mask = (xs >= out_box[0]) & (xs < out_box[2]) & (ys >= out_box[1]) & (ys < out_box[3])
        resized = np.concatenate((resized, (mask & in_view)[..., None]), axis=2)
    return (np.ascontiguousarray(resized.transpose(2, 0, 1)), out_box.astype(np.float32)/size,
            valid.astype(np.float32)/size, geometry(box, width, height))


def intersect(a, b):
    lo = torch.maximum(a[:, :2], b[:, :2])
    return torch.cat([lo, torch.maximum(lo, torch.minimum(a[:, 2:], b[:, 2:]))], dim=1)


def fractional_area(rect, rows, cols):
    """Cell coverage for a rectangle in normalized edge coordinates."""
    spans = []
    for axis, n in ((0, cols), (1, rows)):
        edges = torch.arange(n, device=rect.device, dtype=rect.dtype)
        low = torch.maximum(edges, rect[:, axis:axis+1]*n)
        high = torch.minimum(edges+1, rect[:, axis+2:axis+3]*n)
        spans.append((high-low).clamp_min(0))
    x, y = spans
    return y[:, :, None]*x[:, None, :]


def pool_zones(feature, box, valid, include_reference):
    rows, cols = feature.shape[-2:]
    box, valid = box.float(), valid.float()
    wh = box[:, 2:] - box[:, :2]
    halo = intersect(torch.cat([box[:, :2]-HALO*wh, box[:, 2:]+HALO*wh], dim=1), valid)
    posterior_bottom = valid[:, 3]
    if include_reference:
        length = torch.maximum(1.2*wh[:, 1], .25*(valid[:, 3]-valid[:, 1]))
        posterior_bottom = torch.minimum(posterior_bottom, box[:, 3]+length)
    posterior = intersect(torch.stack([box[:, 0], box[:, 3], box[:, 2], posterior_bottom], dim=1), valid)
    m_intra = fractional_area(box, rows, cols)
    m_halo = fractional_area(halo, rows, cols)
    m_post = fractional_area(posterior, rows, cols)
    masks = [m_intra, (m_halo-m_intra).clamp_min(0), m_post]
    rectangles = [box, halo, posterior]
    if include_reference:
        both = fractional_area(intersect(halo, posterior), rows, cols)
        masks.append((fractional_area(valid, rows, cols)-m_halo-m_post+both).clamp_min(0))
        rectangles.append(valid)
    weights = torch.stack(masks, dim=1)
    normalizer = weights.sum(dim=(2, 3))
    values = torch.bmm(weights.flatten(2), feature.float().flatten(2).transpose(1, 2))
    values = values.float()/normalizer.clamp_min(1e-4)[..., None]
    centers = torch.stack([(rect[:, :2]+rect[:, 2:])-1 for rect in rectangles], dim=1)
    fallback = F.grid_sample(feature.float(), centers[:, :, None], padding_mode="border",
                             align_corners=False)[:, :, :, 0].transpose(1, 2)
    return torch.where((normalizer >= 1e-4)[..., None], values, fallback).unbind(dim=1)
