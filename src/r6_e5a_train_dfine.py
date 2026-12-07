#!/usr/bin/env python3
"""Independent fixed-epoch Seed-20270 D-FINE-L training on Dataset A."""
import argparse
import hashlib
import json
import os
import random
import time
from copy import deepcopy

from r6_e5a_isolation import OUT, sha256, write_json
from r6_e5a_upstream import cuda_device
from r6_e2_train_dfine import (
    BATCH_SIZE, DatasetA, EPOCHS, FOLDS, PRETRAINED, SIZE, SPLITS, architecture,
    as_float32, collate_train, infer_view, load_pretrained, optimizer_groups, read_rgb,
    save_checkpoint, set_lr, split_data, valid_boxes, xyxy_to_box,
)

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

SEED_E5A = 20270


def head_digests(model, names):
    return {name: hashlib.sha256(tensor.detach().numpy().tobytes()).hexdigest()
            for name, tensor in model.state_dict().items() if name in names}


def final_signature(fold, smoke=False):
    folder = OUT / "smoke" if smoke else OUT
    path = folder / f"fold_{fold}_{'smoke_ema' if smoke else 'last_ema'}.pth"
    meta_path = folder / f"fold_{fold}_run_meta.json"
    if not path.is_file() or not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text())
    expected = {
        "fold": fold, "smoke": smoke, "seed": SEED_E5A + fold,
        "completed_epochs": 2 if smoke else EPOCHS, "split_sha256": sha256(SPLITS),
        "pretrained_sha256": sha256(PRETRAINED),
    }
    if any(meta.get(key) != value for key, value in expected.items()):
        return None
    if smoke and not meta.get("fixed_train_probe", {}).get("passed"):
        return None
    return meta if meta.get("final_ema_sha256") == sha256(path) else None


@torch.no_grad()
def probe_loss(model, criterion, names, gt, device):
    """Use identical training images, labels and denoising draws at both endpoints."""
    probe_model, probe_criterion = deepcopy(model).train(), deepcopy(criterion)
    values = []
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(SEED_E5A)
        for offset in range(0, len(names), BATCH_SIZE):
            filenames = names[offset:offset + BATCH_SIZE]
            arrays = np.stack([read_rgb(fn, SIZE) for fn in filenames])
            images = torch.from_numpy(arrays).permute(0, 3, 1, 2).to(device).float().div_(255)
            targets = [{"boxes": torch.tensor([gt[fn]["gts"][0]["bbox"]], device=device, dtype=torch.float32),
                        "labels": torch.tensor([gt[fn]["gts"][0]["cls"]], device=device)} for fn in filenames]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                output = probe_model(images, targets)
            loss = sum(probe_criterion(as_float32(output), targets).values())
            assert bool(torch.isfinite(loss))
            values.append(loss.item())
    return float(np.mean(values))


def validate(model, names, gt, device, weighting, workers, smoke):
    from eval_official import eval_ultralytics_native
    from train_stage2_cls import deduplicate_stage1_boxes

    preds = {}
    checked = {}
    for size in ((576, 640, 704) if smoke else (640,)):
        sample = names if size == SIZE else names[:2]
        checked[str(size)] = 0
        for fn, edges, probs, std, ent, image_std in infer_view(
            model, sample, gt, device, weighting, size=size, flipped=size == 704, workers=workers
        ):
            bounds, valid = valid_boxes(edges)
            assert valid.any() and (std >= 0).all() and (image_std >= 0).all()
            assert ((ent >= 0) & (ent <= 1)).all()
            checked[str(size)] += 1
            if size == SIZE:
                boxes = xyxy_to_box(bounds)
                i, c = np.nonzero((probs >= 0.015) & valid[:, None])
                queries = [{"bbox": boxes[j].tolist(), "cls": int(k), "conf": float(probs[j, k])}
                           for j, k in zip(i, c)]
                record = gt[fn]
                unique = deduplicate_stage1_boxes(queries, record["w"], record["h"], iou_thr=0.55)
                preds[fn] = [{"bbox": d["bbox"], "cls": d["det_cls"], "conf": d["det_conf"]}
                             for d in unique]
    result = eval_ultralytics_native({fn: gt[fn] for fn in names}, preds, min_conf=0.001, max_det=100)
    return {**result, "fdr_images_checked_by_size": checked}


def train(fold, smoke, workers):
    if final_signature(fold, smoke):
        print(f"Fold {fold} completed checkpoint verified", flush=True)
        return
    assert (OUT / "isolation_before.json").is_file(), "The pre-run isolation snapshot is required"
    assert not smoke or fold == 0
    device = cuda_device()
    torch.cuda.reset_peak_memory_stats(device)
    seed = SEED_E5A + fold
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
    split_sha = sha256(SPLITS)
    assert pretrained_sha == audit["pretrained"]["sha256"] and split_sha == audit["split_sha256"]
    epochs = 2 if smoke else EPOCHS
    model, criterion, ema_class, weighting = architecture()
    load = load_pretrained(model)
    initial_heads = head_digests(model, load["skipped"])
    assert len(initial_heads) == 15
    model = model.to(device=device, memory_format=torch.channels_last)
    criterion = criterion.to(device)
    ema = ema_class(model, decay=0.996, warmups=200)
    optimizer = torch.optim.AdamW(optimizer_groups(model), fused=True)
    dataset = DatasetA(training, gt, train=True, seed=seed)
    probe_names = [training[index] for index in np.linspace(0, len(training) - 1, 4 * BATCH_SIZE, dtype=int)]
    probe_before = probe_loss(model, criterion, probe_names, gt, device) if smoke else None

    # Check native criterion terms before its Objects365 NaN sanitization.
    raw_terms = []
    probe_criterion = deepcopy(criterion) if smoke else None
    native_loss = criterion.get_loss

    def checked_loss(*args, **kwargs):
        values = native_loss(*args, **kwargs)
        raw_terms.extend(values.values())
        return values

    criterion.get_loss = checked_loss
    provenance = {"fold": fold, "seed": seed, "split_sha256": split_sha,
                  "pretrained_sha256": pretrained_sha, "initial_head_sha256": initial_heads}
    meta = {**provenance, "smoke": smoke, "fixed_epochs": EPOCHS, "completed_epochs": 0,
            "train_count": len(training), "val_count": len(held_out), "batch_size": BATCH_SIZE,
            "precision": "bfloat16 autocast model, float32 loss", "train_size": SIZE,
            "wall_seconds": 0.0, "peak_vram_bytes": 0, "peak_reserved_vram_bytes": 0,
            "gpu": torch.cuda.get_device_name(device), "physical_gpu": int(os.environ["E5A_PHYSICAL_GPU"]),
            "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "pretrained_load": load, "history": []}
    if resume.exists() and not smoke:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        assert all(state["meta"][key] == val for key, val in provenance.items())
        boundary = state["meta"]["completed_epochs"]
        assert boundary % 10 == 0 and 10 <= boundary <= EPOCHS and len(state["meta"]["history"]) == boundary
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        for key in ("wall_seconds", "peak_vram_bytes", "peak_reserved_vram_bytes", "history", "completed_epochs"):
            meta[key] = state["meta"][key]
        del state
        print(f"Resuming fold {fold} after epoch {boundary}", flush=True)

    history = meta["history"]
    elapsed = meta["wall_seconds"]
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
                raise FloatingPointError(f"Non-finite loss in fold {fold}, epoch {epoch}, step {i}")
            raw_terms.clear()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.1, error_if_nonfinite=True)
            optimizer.step()
            ema.update(model)
            total += loss.detach()
            if i == 1:
                print(f"fold={fold} epoch={epoch:02} step={i:02}/{len(loader)} "
                      f"first_loss={loss.item():.5f}", flush=True)
        record = {"epoch": epoch, "loss": (total / len(loader)).item(),
                  "train_seconds": time.monotonic() - epoch_start,
                  "updates": ema.updates, "affine": epoch <= 68}
        if smoke or epoch in (20, 40, 60, 80):
            record["validation_diagnostic"] = validate(ema.module, held_out, gt, device, weighting, workers, smoke)
        history.append(record)
        meta.update(
            completed_epochs=epoch, wall_seconds=elapsed + time.monotonic() - started,
            peak_vram_bytes=max(meta["peak_vram_bytes"], torch.cuda.max_memory_allocated(device)),
            peak_reserved_vram_bytes=max(meta["peak_reserved_vram_bytes"], torch.cuda.max_memory_reserved(device)),
        )
        print(json.dumps({"fold": fold, **record, "peak_gib": meta["peak_vram_bytes"] / 2**30}), flush=True)
        if not smoke and epoch % 10 == 0:
            save_checkpoint(resume, {"model": model.state_dict(), "ema": ema.state_dict(),
                                     "optimizer": optimizer.state_dict(), "meta": meta})
        write_json(metrics_path, meta)
    if smoke:
        probe_after = probe_loss(model, probe_criterion, probe_names, gt, device)
        meta["fixed_train_probe"] = {"images": len(probe_names), "before": probe_before, "after": probe_after,
                                     "passed": probe_after < probe_before}
        write_json(metrics_path, meta)
        assert np.isfinite([row["loss"] for row in history]).all() and probe_after < probe_before
        assert meta["peak_reserved_vram_bytes"] < 20 * 2**30
        assert all(set(row["validation_diagnostic"]["fdr_images_checked_by_size"]) == {"576", "640", "704"}
                   for row in history)
    save_checkpoint(final, {**provenance, "epoch": epochs, "smoke": smoke, "ema": ema.state_dict()})
    meta["final_ema_sha256"] = sha256(final)
    write_json(metrics_path, meta)
    if resume.exists():
        resume.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, type=int, choices=FOLDS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    train(args.fold, args.smoke, args.workers)
