#!/usr/bin/env python3
"""Fixed-epoch Dataset A D-FINE-L training and native FDR inference."""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import pickle
import random
import re
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/r6_e2"
REPO = (OUT / "D-FINE") if (OUT / "D-FINE").is_dir() else (ROOT / "third_party/D-FINE")
SPLITS = ROOT / "splits/splits_5fold.csv"
IMAGES = ROOT / "datasetA_train/images"
LABELS = ROOT / "datasetA_train/labels"
PRETRAINED = OUT / "pretrained/dfine_l_obj2coco_e25.pth"
ASSET_URL = "https://github.com/Peterande/storage/releases/download/dfinev1.0/" + PRETRAINED.name
CONFIG = REPO / "configs/dfine/objects365/dfine_hgnetv2_l_obj2coco.yml"
FOLDS = range(5)
EPOCHS = 80
SIZE = 640
BATCH_SIZE = 12
SEED = 2026

for variable, relative in (
    ("XDG_CACHE_HOME", "cache"), ("YOLO_CONFIG_DIR", "ultralytics"),
    ("MPLCONFIGDIR", "cache/matplotlib"), ("TMPDIR", "tmp"),
    ("CUDA_CACHE_PATH", "cache/cuda"), ("TORCH_HOME", "cache/torch"),
):
    os.environ[variable] = str(OUT / relative)
    (OUT / relative).mkdir(parents=True, exist_ok=True)
sys.path.append(str(OUT / "deps"))

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from eval_det import load_gt_from_splits


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def dump_pickle(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def save_checkpoint(path, state):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def split_data():
    with SPLITS.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    membership = {}
    for row in rows:
        fold = int(row["fold"])
        assert fold in FOLDS and int(row["cls"]) in (0, 1)
        assert Path(row["filename"]).name == row["filename"]
        assert membership.setdefault(row["group_id"], (fold, row["cls"])) == (fold, row["cls"])
    assert len(rows) == len({row["filename"] for row in rows}) == 637
    assert len(membership) == 625
    assert set(int(row["fold"]) for row in rows) == set(FOLDS)
    gt = load_gt_from_splits(SPLITS, LABELS)
    for row in rows:
        records = gt[row["filename"]]["gts"]
        assert len(records) == 1 and records[0]["cls"] == int(row["cls"]), row["filename"]
    return rows, gt


def cuda_device():
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"0", "1", "2"}:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one allowed physical GPU (0, 1, or 2)")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one CUDA device")
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    cv2.setNumThreads(0)
    return torch.device("cuda:0")


def architecture():
    # The experiment and upstream both have a src/ package. Keep their imports distinct.
    package = "_r6_e2_dfine_upstream"
    if package not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            package, REPO / "src/__init__.py", submodule_search_locations=[str(REPO / "src")]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[package] = module
        spec.loader.exec_module(module)
    from _r6_e2_dfine_upstream import nn as _dfine_nn, zoo as _dfine_zoo  # noqa: F401
    from _r6_e2_dfine_upstream.core import YAMLConfig
    from _r6_e2_dfine_upstream.optim import ModelEMA
    from _r6_e2_dfine_upstream.zoo.dfine.dfine_utils import weighting_function
    cfg = YAMLConfig(str(CONFIG), num_classes=2, remap_mscoco_category=False,
                     HGNetv2={"pretrained": False})
    model = cfg.model
    assert model.decoder.eval_spatial_size == [SIZE, SIZE]
    assert model.decoder.reg_max == 32 and float(model.decoder.reg_scale) == 4.0
    assert model.decoder.num_queries == 300 and model.decoder.num_classes == 2
    return model, cfg.criterion, ModelEMA, weighting_function


def load_pretrained(model):
    archive = torch.load(PRETRAINED, map_location="cpu", weights_only=False)
    source = "ema.module" if "module" in archive.get("ema", {}) else "model"
    state = archive["ema"]["module"] if source == "ema.module" else archive["model"]
    target = model.state_dict()
    assert state.keys() == target.keys(), {
        "extra": sorted(state.keys() - target.keys()),
        "missing": sorted(target.keys() - state.keys()),
    }
    unmatched = re.compile(
        r"decoder\.(?:enc_score_head\.(?:weight|bias)|"
        r"dec_score_head\.\d+\.(?:weight|bias)|denoising_class_embed\.weight)"
    )
    loaded, skipped = {}, {}
    for name, value in state.items():
        if value.shape == target[name].shape:
            loaded[name] = value
            continue
        assert unmatched.fullmatch(name) and value.shape[1:] == target[name].shape[1:], name
        assert (value.shape[0], target[name].shape[0]) == (
            (81, 3) if name.endswith("class_embed.weight") else (80, 2)
        ), name
        skipped[name] = {"checkpoint_shape": list(value.shape), "model_shape": list(target[name].shape)}
    incompatible = model.load_state_dict(loaded, strict=False)
    assert set(incompatible.missing_keys) == set(skipped) and not incompatible.unexpected_keys
    # Count model and source parameter elements separately from non-parameter buffers.
    params = {name: tensor.numel() for name, tensor in model.named_parameters()}
    fraction = sum(params[k] for k in loaded.keys() & params.keys()) / sum(params.values())
    source_fraction = (sum(state[k].numel() for k in loaded.keys() & params.keys())
                       / sum(state[k].numel() for k in params))
    assert min(fraction, source_fraction) > 0.98 and len(skipped) == 15
    print(f"Loaded {len(loaded)} tensors from {source}; target parameter coverage {fraction:.6%}, "
          f"source coverage {source_fraction:.6%}. Skipped {list(skipped)}", flush=True)
    return {"source": source, "target_parameter_fraction": fraction, "source_parameter_fraction": source_fraction,
            "loaded_keys": sorted(loaded), "skipped": skipped}


def read_rgb(filename, size):
    with Image.open(IMAGES / filename) as image:
        return np.array(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR))


def xyxy_to_box(xyxy):
    top_left, bottom_right = xyxy[..., :2], xyxy[..., 2:]
    return np.concatenate(((top_left + bottom_right) * 0.5, bottom_right - top_left), axis=-1)


def box_to_xyxy(box):
    center, half = box[..., :2], box[..., 2:] * 0.5
    return np.concatenate((center - half, center + half), axis=-1)


def affine_image(image, box, rng):
    angle = rng.uniform(-8, 8)
    scale = rng.uniform(0.75, 1.25)
    matrix = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), angle, scale)
    matrix[:, 2] += rng.uniform(-0.08, 0.08, size=2) * SIZE
    x1, y1, x2, y2 = box_to_xyxy(box) * SIZE
    corners = np.array([[x1, y1, 1], [x1, y2, 1], [x2, y1, 1], [x2, y2, 1]]) @ matrix.T
    bounds = np.concatenate((corners.min(axis=0), corners.max(axis=0))).clip(0, SIZE) / SIZE
    transformed = xyxy_to_box(bounds).astype(np.float32)
    if min(transformed[2:]) < 1 / SIZE:
        return image, box
    return cv2.warpAffine(image, matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR), transformed


def augment(image, box, rng, epoch):
    if epoch <= 68:
        image, box = affine_image(image, box, rng)
    if rng.random() < 0.5:
        image = cv2.flip(image, 1)
        box[0] = 1 - box[0]
    if rng.random() < 0.15:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    if rng.random() < 0.6:
        brightness, contrast = rng.uniform(0.85, 1.15, size=2)
        gamma = rng.uniform(0.85, 1.15)
        x = np.linspace(0, 1, 256, dtype=np.float32)
        lut = (255 * np.clip(((x - 0.5) * contrast + 0.5) * brightness, 0, 1) ** gamma).round()
        image = cv2.LUT(image, lut.astype(np.uint8))
    return image, box


class DatasetA(Dataset):
    def __init__(self, filenames, gt, size=SIZE, train=False, seed=SEED):
        self.filenames = filenames
        self.gt = gt
        self.size = size
        self.train = train
        self.seed = seed
        self.epoch = 0
        self.resized = [read_rgb(fn, size) for fn in filenames] if train else None

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        filename = self.filenames[index]
        if not self.train:
            return torch.from_numpy(read_rgb(filename, self.size)).permute(2, 0, 1), filename
        truth = self.gt[filename]["gts"][0]
        box = np.array(truth["bbox"], dtype=np.float32)
        rng = np.random.default_rng([self.seed, self.epoch, index])
        image, box = augment(self.resized[index], box, rng, self.epoch)
        target = {"boxes": torch.from_numpy(box[None]), "labels": torch.tensor([truth["cls"]])}
        return torch.from_numpy(image).permute(2, 0, 1), target


def collate_train(batch):
    images, targets = zip(*batch)
    return torch.stack(images), targets


def optimizer_groups(model):
    grouped = {}
    norm_params = {
        id(param) for module in model.modules()
        if isinstance(module, (nn.LayerNorm, nn.modules.batchnorm._BatchNorm, nn.GroupNorm))
        for param in module.parameters(recurse=False)
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr = 2.5e-5 if name.startswith("backbone.") else 2e-4
        weight_decay = 0.0 if name.endswith(".bias") or id(param) in norm_params else 1e-4
        grouped.setdefault((lr, weight_decay), []).append(param)
    return [{"params": params, "lr": lr, "peak_lr": lr, "weight_decay": decay}
            for (lr, decay), params in grouped.items()]


def set_lr(optimizer, step, steps_per_epoch):
    warmup = 5 * steps_per_epoch
    total = EPOCHS * steps_per_epoch
    for group in optimizer.param_groups:
        peak = group["peak_lr"]
        if step <= warmup:
            group["lr"] = peak * step / warmup
        else:
            phase = (step - warmup) / (total - warmup)
            group["lr"] = 1e-6 + (peak - 1e-6) * 0.5 * (1.0 + math.cos(math.pi * phase))


def as_float32(value):
    if isinstance(value, torch.Tensor) and value.is_floating_point():
        return value.float()
    if isinstance(value, dict):
        return {key: as_float32(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(as_float32(item) for item in value)
    return value


@contextmanager
def eval_fdr(model, size):
    """Capture native decoder returns and use dynamic geometry off the 640 grid."""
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
    """Return conditional edge SD in reference-box fractions and normalized entropy."""
    assert corners.shape[-2:] == (300, 132) and refs.shape[-2:] == (300, 4)
    logits = corners.float().unflatten(-1, (4, project.numel()))
    log_p = logits.log_softmax(dim=-1)
    probability = log_p.exp()
    means = (probability * project).sum(dim=-1, keepdim=True)
    fraction_std = (probability * (project - means).square()).sum(-1).sqrt() / abs(reg_scale)
    entropy = (-(probability * log_p).sum(-1) / math.log(project.numel())).clamp(0, 1)
    # distance2bbox uses ref width for L/R and ref height for T/B.
    image_std = fraction_std * refs.float()[..., [2, 3, 2, 3]]
    if flipped:
        fraction_std, entropy, image_std = [v[..., [2, 1, 0, 3]] for v in (fraction_std, entropy, image_std)]
    return fraction_std, entropy, image_std


@torch.inference_mode()
def infer_view(model, filenames, gt, device, weighting, size=SIZE, flipped=False,
               batch_size=BATCH_SIZE, workers=4):
    model.eval()
    decoder = model.decoder
    project = weighting(decoder.reg_max, decoder.up, decoder.reg_scale).float()
    scale = float(decoder.reg_scale)
    assert project.shape == (33,) and bool(torch.all(project[1:] > project[:-1]))
    loader = DataLoader(DatasetA(filenames, gt, size=size), batch_size=batch_size,
                        num_workers=workers, pin_memory=True)
    with eval_fdr(model, size) as captured:
        for images, names in loader:
            x = images.to(device, non_blocking=True).float().div_(255)
            raw = model(x.flip(-1) if flipped else x)
            b = raw["pred_boxes"].float()
            p = raw["pred_logits"].float().sigmoid()
            assert b.shape == (len(names), 300, 4) and p.shape == (len(names), 300, 2)
            edges = edge_statistics(captured["pred_corners"], captured["ref_points"], project, scale, flipped)
            if flipped:
                b[..., 0] = 1 - b[..., 0]
            arrays = [v.cpu().numpy() for v in (b, p, *edges)]
            for array in arrays:
                assert np.isfinite(array).all(), (size, flipped)
            for fn, boxes, probs, std, ent, image_std in zip(names, *arrays):
                yield fn, box_to_xyxy(boxes), probs, std, ent, image_std


def valid_boxes(edges):
    bounds = edges.clip(0, 1)
    valid = np.all(bounds[:, 2:] - bounds[:, :2] > 1e-4, axis=1)
    return bounds, valid


def validate(model, names, gt, device, weighting, workers, smoke):
    from eval_official import eval_ultralytics_native

    preds = {}
    sizes = (SIZE, 576, 704) if smoke else (SIZE,)
    for size in sizes:
        sample = names if size == SIZE else names[:2]
        for fn, edges, probs, std, ent, image_std in infer_view(
            model, sample, gt, device, weighting, size=size, flipped=(size == 704), workers=workers
        ):
            bounds, valid = valid_boxes(edges)
            assert valid.any() and (std >= 0).all() and (image_std >= 0).all()
            assert ((ent >= 0) & (ent <= 1)).all()
            if size == SIZE:
                # Native focal postprocessor selects top 300 query/class pairs.
                order = np.argsort(-probs.ravel(), kind="stable")[:300]
                order = order[valid[order // 2]]
                boxes = xyxy_to_box(bounds)
                preds[fn] = [{"bbox": boxes[i // 2].tolist(), "cls": int(i % 2),
                              "conf": float(probs.flat[i])} for i in order]
    return eval_ultralytics_native({fn: gt[fn] for fn in names}, preds, min_conf=0.001, max_det=100)


def train(fold, smoke, workers):
    device = cuda_device()
    torch.cuda.reset_peak_memory_stats(device)
    seed = SEED + fold
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rows, gt = split_data()
    training = [r["filename"] for r in rows if int(r["fold"]) != fold]
    held_out = [r["filename"] for r in rows if int(r["fold"]) == fold]
    assert not set(training).intersection(held_out)
    run_dir = OUT / "smoke" if smoke else OUT
    run_dir.mkdir(exist_ok=True)
    final = run_dir / f"fold_{fold}_{'smoke_ema' if smoke else 'last_ema'}.pth"
    resume = run_dir / f"fold_{fold}_resume.pth"
    metrics_path = run_dir / f"fold_{fold}_run_meta.json"
    audit = json.loads((OUT / "compliance_audit.json").read_text())
    pretrained_sha = sha256(PRETRAINED)
    assert pretrained_sha == audit["pretrained"]["sha256"]
    epochs = 2 if smoke else EPOCHS
    model, criterion, ema_class, weighting = architecture()
    load = load_pretrained(model)
    model = model.to(device=device, memory_format=torch.channels_last)
    criterion = criterion.to(device)
    ema = ema_class(model, decay=0.996, warmups=200)
    optimizer = torch.optim.AdamW(optimizer_groups(model), fused=True)
    dataset = DatasetA(training, gt, train=True, seed=seed)

    # Inspect native criterion terms before its Objects365 NaN sanitization.
    raw_terms = []
    native_loss = criterion.get_loss

    def checked_loss(*args, **kwargs):
        values = native_loss(*args, **kwargs)
        raw_terms.extend(values.values())
        return values

    criterion.get_loss = checked_loss
    history = []
    elapsed = 0.0
    peak_memory = 0
    if resume.exists() and not smoke:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        assert state["fold"] == fold and state["split_sha256"] == audit["split_sha256"]
        assert state["pretrained_sha256"] == pretrained_sha
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        elapsed, peak_memory = state["elapsed_seconds"], state["peak_vram_bytes"]
        del state
        print(f"Resuming fold {fold} after epoch {len(history)}", flush=True)

    started = time.monotonic()
    for epoch in range(len(history) + 1, epochs + 1):
        epoch_start = time.monotonic()
        dataset.epoch = epoch
        torch.manual_seed(seed * 1000 + epoch)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=workers,
                            collate_fn=collate_train, pin_memory=True,
                            generator=torch.Generator().manual_seed(seed * 1000 + epoch))
        model.train()
        total = torch.zeros((), device=device)
        for i, (images, labels) in enumerate(loader, 1):
            step = (epoch - 1) * len(loader) + i
            set_lr(optimizer, step, len(loader))
            optimizer.zero_grad(set_to_none=True)
            images = images.to(device=device, non_blocking=True, memory_format=torch.channels_last)
            images = images.float().div_(255)
            targets = [{k: v.to(device, non_blocking=True) for k, v in row.items()} for row in labels]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                output = model(images, targets)
            assert output["pred_corners"].shape == (len(targets), 300, 132)
            raw_terms.clear()
            terms = criterion(as_float32(output), targets)
            loss = sum(terms.values())
            if not bool(torch.isfinite(torch.stack([loss, *raw_terms]).detach()).all()):
                raise FloatingPointError(f"Non-finite native loss in fold {fold} epoch {epoch} step {i}")
            raw_terms.clear()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.1, error_if_nonfinite=True)
            optimizer.step()
            ema.update(model)
            total += loss.detach()
            if i == 1:
                print(f"fold={fold} epoch={epoch:02} step={i:02}/{len(loader)} "
                      f"first_loss={loss.item():.5f}", flush=True)
        mean_loss = (total / len(loader)).item()
        record = {"epoch": epoch, "loss": mean_loss, "train_seconds": time.monotonic() - epoch_start,
                  "updates": ema.updates, "affine": epoch <= 68}
        if smoke or epoch % 10 == 0:
            record["validation_diagnostic"] = validate(ema.module, held_out, gt, device, weighting, workers, smoke)
        history.append(record)
        peak_memory = max(peak_memory, torch.cuda.max_memory_allocated(device))
        wall_seconds = elapsed + time.monotonic() - started
        print(json.dumps({"fold": fold, **record, "peak_gib": peak_memory / 2**30}), flush=True)
        meta = {
            "fold": fold, "smoke": smoke, "fixed_epochs": EPOCHS, "completed_epochs": epoch,
            "train_count": len(training), "val_count": len(held_out), "batch_size": BATCH_SIZE,
            "precision": "bfloat16 autocast model, float32 loss", "train_size": SIZE,
            "wall_seconds": wall_seconds, "peak_vram_bytes": peak_memory,
            "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(device),
            "gpu": torch.cuda.get_device_name(device), "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "pretrained_sha256": pretrained_sha, "split_sha256": audit["split_sha256"],
            "pretrained_load": load, "history": history,
        }
        if not smoke and epoch % 10 == 0 and epoch < EPOCHS:
            save_checkpoint(resume, {
                "model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                "history": history, "elapsed_seconds": wall_seconds, "peak_vram_bytes": peak_memory,
                "fold": fold, "split_sha256": audit["split_sha256"], "pretrained_sha256": pretrained_sha,
            })
        write_json(metrics_path, meta)
    if smoke:
        assert history[-1]["loss"] < history[0]["loss"], "Smoke training loss failed to decrease"
        assert history[-1]["validation_diagnostic"]["mAP50_95"] > 0, "Smoke validation AP is zero"
    save_checkpoint(final, {
        "epoch": epochs, "fold": fold, "smoke": smoke, "ema": ema.state_dict(),
        "split_sha256": audit["split_sha256"], "pretrained_sha256": pretrained_sha,
    })
    meta["final_ema_sha256"] = sha256(final)
    write_json(metrics_path, meta)
    if resume.exists():
        resume.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, type=int, choices=FOLDS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    train(args.fold, args.smoke, args.workers)


if __name__ == "__main__":
    main()
