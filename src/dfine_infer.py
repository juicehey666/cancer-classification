"""Standalone D-FINE-L checkpoint loading, raw queries, and six-view FDR inference."""

from contextlib import contextmanager
import importlib.util
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

VENDOR = Path(__file__).resolve().parents[1] / "third_party" / "D-FINE"
SIZE = 640
VIEWS = ((640, False), (640, True), (576, False), (576, True), (704, False), (704, True))
QUERY_FLOORS = (0.015, 0.020, 0.025, 0.030)
DFINE_FLOOR = 0.025


@contextmanager
def inference_tf32(device):
    """Match the original EMA scoring arithmetic and restore the caller's settings."""
    if torch.device(device).type != "cuda":
        yield
        return
    old_cudnn = torch.backends.cudnn.allow_tf32
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = old_cudnn
        torch.backends.cuda.matmul.allow_tf32 = old_matmul


def cast_state_dict_float32(state_dict, overflow=None):
    state = {name: tensor.float() if tensor.is_floating_point() else tensor
             for name, tensor in state_dict.items()}
    for name, entry in (overflow or {}).items():
        flat = state[name].flatten().clone()
        flat[entry["indices"]] = flat.new_tensor(entry["values"])
        state[name] = flat.reshape_as(state[name])
    return state


def architecture():
    # Give the vendored src package its own namespace without changing sys.path.
    package = "_submission_dfine"
    if package not in sys.modules:
        source = VENDOR / "src"
        spec = importlib.util.spec_from_file_location(
            package, source / "__init__.py", submodule_search_locations=[str(source)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[package] = module
        spec.loader.exec_module(module)

    from _submission_dfine import nn, zoo  # Registers the architecture components.
    from _submission_dfine.core import create, load_config, merge_config
    from _submission_dfine.zoo.dfine.dfine_utils import weighting_function

    config = load_config(str(VENDOR / "configs/dfine/objects365/dfine_hgnetv2_l_obj2coco.yml"), {})
    config.update(num_classes=2, remap_mscoco_category=False)
    config["HGNetv2"]["pretrained"] = False
    model = create(config["model"], merge_config(config))
    decoder = model.decoder
    assert decoder.eval_spatial_size == [SIZE, SIZE]
    assert (decoder.num_classes, decoder.num_queries, decoder.reg_max, float(decoder.reg_scale)) == (2, 300, 32, 4.0)
    return model, weighting_function


def load_dfine(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model, weighting = architecture()
    model.load_state_dict(cast_state_dict_float32(checkpoint["ema"]["module"], checkpoint.get("fp16_overflow")),
                          strict=True)
    return model.to(device=device, memory_format=torch.channels_last).eval(), weighting


def read_rgb(path, size):
    with Image.open(path) as image:
        return np.array(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR))


def xyxy_to_box(xyxy):
    top_left, bottom_right = xyxy[..., :2], xyxy[..., 2:]
    return np.concatenate(((top_left + bottom_right) * 0.5, bottom_right - top_left), axis=-1)


def box_to_xyxy(box):
    center, half = box[..., :2], box[..., 2:] * 0.5
    return np.concatenate((center - half, center + half), axis=-1)


@contextmanager
def eval_fdr(model, size):
    """Capture native FDR outputs and use dynamic decoder geometry off the 640 grid."""
    modules = (model.encoder, model.decoder)
    old_sizes = [module.eval_spatial_size for module in modules]
    captured = {}

    def retain_edges(_module, _inputs, outputs):
        _, _, corners, refs, *_ = outputs
        captured.update(pred_corners=corners[-1], ref_points=refs[-1])

    handle = model.decoder.decoder.register_forward_hook(retain_edges)
    try:
        if size != SIZE:
            for module in modules:
                module.eval_spatial_size = None
        yield captured
    finally:
        handle.remove()
        for module, original in zip(modules, old_sizes):
            module.eval_spatial_size = original


def edge_statistics(corners, refs, project, reg_scale, flipped=False):
    assert corners.shape[-2:] == (300, 132) and refs.shape[-2:] == (300, 4)
    logits = corners.float().unflatten(-1, (4, project.numel()))
    log_p = logits.log_softmax(dim=-1)
    probability = log_p.exp()
    means = (probability * project).sum(dim=-1, keepdim=True)
    fraction_std = (probability * (project - means).square()).sum(-1).sqrt() / abs(reg_scale)
    entropy = (-(probability * log_p).sum(-1) / math.log(project.numel())).clamp(0, 1)
    # The distance parameterization uses reference width for L/R and height for T/B.
    image_std = fraction_std * refs.float()[..., [2, 3, 2, 3]]
    if flipped:
        fraction_std, entropy, image_std = [v[..., [2, 1, 0, 3]] for v in (fraction_std, entropy, image_std)]
    return fraction_std, entropy, image_std


def infer_view(model, image_paths, device, weighting, size=SIZE, flipped=False, batch_size=12):
    """Yield a filename and all 300 raw boxes, score pairs, and native edge statistics."""
    model.eval()
    decoder = model.decoder
    with torch.inference_mode():
        project = weighting(decoder.reg_max, decoder.up, decoder.reg_scale).float()
        scale = float(decoder.reg_scale)
        assert project.shape == (33,) and bool(torch.all(project[1:] > project[:-1]))
    for start in range(0, len(image_paths), batch_size):
        paths = image_paths[start:start + batch_size]
        with torch.inference_mode(), inference_tf32(device), eval_fdr(model, size) as captured:
            images = torch.stack([torch.from_numpy(read_rgb(path, size)).permute(2, 0, 1) for path in paths])
            x = images.to(device).float().div_(255)
            raw = model(x.flip(-1) if flipped else x)
            b = raw["pred_boxes"].float()
            p = raw["pred_logits"].float().sigmoid()
            assert b.shape == (len(paths), 300, 4) and p.shape == (len(paths), 300, 2)
            edges = edge_statistics(captured["pred_corners"], captured["ref_points"], project, scale, flipped)
            if flipped:
                b[..., 0] = 1 - b[..., 0]
            arrays = [v.cpu().numpy() for v in (b, p, *edges)]
        if not all(np.isfinite(array).all() for array in arrays):
            raise ValueError(f"Non-finite D-FINE output at size={size}, flipped={flipped}")
        for path, boxes, probs, std, ent, image_std in zip(paths, *arrays):
            yield Path(path).name, box_to_xyxy(boxes), probs, std, ent, image_std


def deduplicate(edges, scores, std, ent, image_std, w, h):
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    from train_stage2_cls import deduplicate_stage1_boxes

    bounds = edges.clip(0, 1)
    valid = np.all(bounds[:, 2:] - bounds[:, :2] > 1e-4, axis=1)
    cxcywh = xyxy_to_box(bounds)
    indices, classes = np.nonzero((scores >= min(QUERY_FLOORS)) & valid[:, None])
    provenance, preds = {}, []
    for index, cls in zip(indices, classes):
        box = cxcywh[index].tolist()
        score = float(scores[index, cls])
        key = tuple(box), int(cls), score
        provenance.setdefault(key, int(index))
        preds.append({"bbox": box, "conf": score, "cls": int(cls)})
    dedup = deduplicate_stage1_boxes(preds, w, h, iou_thr=0.55)
    for box in dedup:
        index = provenance[tuple(box["bbox"]), box["det_cls"], box["det_conf"]]
        box.update(fdr_edge_std=std[index].tolist(), fdr_edge_ent=ent[index].tolist(),
                   fdr_edge_std_image=image_std[index].tolist(), query_index=index)
    return dedup


def extract_dfine_views(checkpoint_path, image_paths, img_meta, device):
    """Preserve all raw 640 queries and apply the detector floor after per-view dedup."""
    model, weighting = load_dfine(checkpoint_path, device)
    views = {Path(path).name: [] for path in image_paths}
    raw = {fn: [] for fn in views}
    for size, flipped in VIEWS:
        for fn, edges, scores, std, ent, image_std in infer_view(
            model, image_paths, device, weighting, size=size, flipped=flipped,
        ):
            w, h = img_meta[fn]["w"], img_meta[fn]["h"]
            if size == SIZE:
                raw[fn].append((edges * np.array([w, h, w, h], dtype=np.float32), scores))
            view = deduplicate(edges, scores, std, ent, image_std, w, h)
            views[fn].append([box for box in view if box["det_conf"] >= DFINE_FLOOR])
    return views, raw
