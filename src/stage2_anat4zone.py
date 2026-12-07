"""Standalone E4-v2 full-image four-zone anatomical classification."""

import cv2
import numpy as np
import timm
import torch
from torch import nn
from torch.nn import functional as F

from dfine_infer import cast_state_dict_float32, inference_tf32

BACKBONES = {
    "cnx": ("convnext_small.fb_in22k_ft_in1k_384", 512),
    "swin": ("swin_base_patch4_window12_384.ms_in22k_ft_in1k", 384),
}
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


def pool_zones(feature, box, valid, include_reference=True):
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


def expand_rgb(stem):
    conv = nn.Conv2d(4, stem.out_channels, stem.kernel_size, stride=stem.stride,
                     padding=stem.padding, bias=stem.bias is not None)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[:, :3].copy_(stem.weight)
        if stem.bias is not None:
            conv.bias.copy_(stem.bias)
    assert torch.equal(conv.weight[:, :3], stem.weight)
    assert torch.count_nonzero(conv.weight[:, 3]) == 0
    return conv


def as_nchw(x, channels, side):
    if x.shape[1:] == (side, side, channels):
        x = x.permute(0, 3, 1, 2)
    assert x.shape[1:] == (channels, side, side), x.shape
    return x


class AnatomicalClassifier(nn.Module):
    def __init__(self, branch, pretrained=False):
        super().__init__()
        self.branch = branch
        model_name, self.size = BACKBONES[branch]
        if pretrained:
            raise ValueError("Load a local anatomical EMA checkpoint.")
        self.backbone = timm.create_model(model_name, pretrained=False, drop_path_rate=.30)
        self.backbone.head = nn.Identity()
        self.geometry_stats = None
        if branch == "cnx":
            self.backbone.stem[0] = expand_rgb(self.backbone.stem[0])
            self.map_shapes = ((384, 32, 32), (768, 16, 16))
        else:
            self.backbone.patch_embed.proj = expand_rgb(self.backbone.patch_embed.proj)
            self.map_shapes = ((512, 24, 24), (1024, 12, 12))
        self.project_fine = nn.Conv2d(self.map_shapes[0][0], 256, 1)
        self.project_coarse = nn.Conv2d(self.map_shapes[1][0], 256, 1)
        self.fusion = nn.Sequential(nn.Conv2d(512, 256, 1), nn.GroupNorm(32, 256), nn.GELU())
        self.head = nn.Sequential(nn.LayerNorm(1283), nn.Dropout(.35), nn.Linear(1283, 1))

    def maps(self, image):
        assert image.shape[1:] == (4, self.size, self.size), image.shape
        if self.branch == "cnx":
            fine = self.backbone.stem(image)
            for i in range(3):
                fine = self.backbone.stages[i](fine)
            coarse = self.backbone.stages[3](fine)
        else:
            fine = self.backbone.patch_embed(image)
            for i in range(3):
                fine = self.backbone.layers[i](fine)
            coarse = self.backbone.layers[3](fine)
            coarse = as_nchw(coarse, 1024, 12).permute(0, 2, 3, 1)
            coarse = self.backbone.norm(coarse)
            fine, coarse = as_nchw(fine, 512, 24), as_nchw(coarse, 1024, 12)
        assert (fine.shape[1:], coarse.shape[1:]) == self.map_shapes
        return fine, coarse

    def forward(self, image, box, valid, geo):
        fine, coarse = self.maps(image)
        fine = self.project_fine(fine)
        coarse = F.interpolate(self.project_coarse(coarse), size=fine.shape[-2:],
                               mode="bilinear", align_corners=False)
        feature = fine + self.fusion(torch.cat((fine, coarse), dim=1))
        assert feature.shape[1:] == (256, *self.map_shapes[0][1:])
        intra, peri, post, ref = pool_zones(feature, box, valid, include_reference=True)
        z = torch.cat((intra, peri, post, intra - ref, post - ref, geo), dim=1)
        assert z.shape == (len(image), 1283)
        return self.head(z).squeeze(1)


def prepare_full_image(image, box, size, mean, std):
    height, width = image.shape[:2]
    scale = size/max(width, height)
    left, top = (width-size/scale)/2, (height-size/scale)/2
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
    mask = (xs >= out_box[0]) & (xs < out_box[2]) & (ys >= out_box[1]) & (ys < out_box[3])
    resized = np.concatenate((resized, (mask & in_view)[..., None]), axis=2)
    return (np.ascontiguousarray(resized.transpose(2, 0, 1)), out_box.astype(np.float32)/size,
            valid.astype(np.float32)/size, geometry(box, width, height))


def load_anatomical_classifier(checkpoint_path, branch, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["branch"] != branch:
        raise ValueError(f"Expected a {branch} checkpoint, found {checkpoint['branch']}")
    model = AnatomicalClassifier(branch, pretrained=False)
    model.load_state_dict(cast_state_dict_float32(checkpoint["ema"], checkpoint.get("fp16_overflow")), strict=True)
    model.geometry_stats = tuple(np.asarray(checkpoint[f"geometry_{field}"], np.float32)
                                 for field in ("mean", "std"))
    return model.to(device).eval()


@torch.inference_mode()
def predict_anat4zone(model, branch, box_items, img_cache, img_meta, device, hflip_tta=True):
    if not box_items:
        return np.empty(0, dtype=np.float32)
    if model.branch != branch or model.geometry_stats is None:
        raise ValueError("Load the requested anatomical branch and its fold-specific geometry statistics.")
    device = torch.device(device)
    config = timm.get_pretrained_cfg(BACKBONES[branch][0])
    mean, std = np.asarray(config.mean, np.float32), np.asarray(config.std, np.float32)
    geo_mean, geo_std = model.geometry_stats
    model.eval()
    outputs = []
    for flipped in (False, True) if hflip_tta else (False,):
        logits = []
        for start in range(0, len(box_items), 12):
            records = []
            for item in box_items[start:start + 12]:
                fn = item["filename"]
                image = img_cache[fn]
                w, h = img_meta[fn]["w"], img_meta[fn]["h"]
                box = pixel_box(item["ref_bbox"], w, h)
                if flipped:
                    image, box = image[:, ::-1], flip_box(box, w)
                x, box, valid, geo = prepare_full_image(image, box, model.size, mean, std)
                records.append((x, box, valid, (geo-geo_mean)/geo_std))
            args = [torch.from_numpy(np.stack(values)).to(device) for values in zip(*records)]
            # E5-A scores both anatomical branches with CUDA BF16 autocast.
            with inference_tf32(device), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits.append(model(*args).float().cpu())
        outputs.append(torch.cat(logits))
    average = (outputs[0] + outputs[1]) / 2 if hflip_tta else outputs[0]
    return average.sigmoid().numpy()
