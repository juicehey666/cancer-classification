"""GT-only fixed-epoch training and fold-matched exact-box EMA inference."""

import argparse
from copy import deepcopy
import json
import math
import os
import time

import cv2
import numpy as np
import timm
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from r6_e4_run import FOLDS, GEOMETRIES, ROOT, dump_pickle, load_pickle, split_data, write_json
from r6_e4_train_fullimg import batch_device, image_record
from r6_e4_us_physics import augment, flip_box, geometry, pixel_box, prepare
from r6_e4v2_audit import BACKBONES, OUT, sha256
from r6_e4v2_models import AnatomicalClassifier

BATCH = 12
EPOCHS = 16
SEED = 2026
GEOMETRY_CACHE = ROOT / "outputs/r6_e3/geometry_e3.pkl"


class FullImages(Dataset):
    def __init__(self, records, branch, stats, seed, epoch=None, flipped=False):
        self.records, self.stats, self.seed, self.epoch = records, stats, seed, epoch
        self.size = BACKBONES[branch]["size"]
        config = timm.get_pretrained_cfg(BACKBONES[branch]["model"])
        self.mean = np.asarray(config.mean, np.float32)
        self.std = np.asarray(config.std, np.float32)
        self.flipped = flipped

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        filename, width, height, bbox, target = self.records[index]
        assert os.path.basename(filename) == filename
        image = cv2.imread(str(ROOT / "datasetA_train/images" / filename), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (height, width):
            raise ValueError(f"Invalid Dataset A image {filename}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        box = pixel_box(bbox, width, height)
        if self.epoch is not None:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
            image, box = augment(image, box, rng)
        if self.flipped:
            image, box = image[:, ::-1], flip_box(box, width)
        model_image, box, valid, geo = prepare(image, box, "fullimg", self.size, self.mean, self.std)
        mean, std = self.stats
        return model_image, box, valid, (geo - mean) / std, np.float32(target)


def loader(dataset, workers, shuffle=False):
    return DataLoader(dataset, batch_size=BATCH, shuffle=shuffle, num_workers=workers, pin_memory=True,
                      generator=torch.Generator().manual_seed(dataset.seed + (dataset.epoch or 0)))


def signature(branch):
    paths = ("src/r6_e4v2_models.py", "src/r6_e4v2_train.py", "src/r6_e4_us_physics.py",
             "src/r6_e4_run.py", "src/r6_e4_train_fullimg.py", "splits/splits_5fold.csv")
    return {"files": {path: sha256(ROOT / path) for path in paths},
            "weights": BACKBONES[branch]["sha256"], "torch": str(torch.__version__),
            "timm": timm.__version__}


def checkpoint_path(branch, fold, smoke=False):
    return OUT / f"{branch}_{'smoke' if smoke else 'final'}_fold_{fold}.pt"


def completed(branch, fold, smoke=False):
    path = checkpoint_path(branch, fold, smoke)
    meta_path = path.with_suffix(".json")
    if not path.is_file() or not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text())
    valid = (meta["branch"] == branch and meta["fold"] == fold and
             meta["epochs"] == (2 if smoke else EPOCHS) and meta["signature"] == signature(branch) and
             meta["checkpoint_sha256"] == sha256(path) and meta["peak_reserved_gib"] < 20)
    if smoke:
        valid = (valid and meta["forward_checkpoint_parity"] and meta["history"][1] < meta["history"][0]
                 and meta["clean_weighted_probe_bce"][1] < meta["clean_weighted_probe_bce"][0])
    return meta if valid else None


def logits_for(model, args, permutation=None, lam=1.0):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(*args, permutation=permutation, lam=lam)
    assert logits.shape == args[0].shape[:1]
    return logits.float()


@torch.no_grad()
def update_ema(ema, model, step):
    decay = min(.975, (1 + step) / (10 + step))
    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - decay)


def lr_schedule(optimizer, steps):
    warmup = 2 * steps
    linear = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1 / warmup, total_iters=warmup)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=(EPOCHS - 2) * steps, eta_min=1e-6)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [linear, cosine], milestones=[warmup])


def calibrated_targets(y, pos_w):
    return y * .92 + .04, torch.where(y > .5, pos_w, 1.0)


def restore(path, branch, fold, smoke, device):
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert (state["branch"], state["fold"], state["epochs"]) == (branch, fold, 2 if smoke else EPOCHS)
    assert state["signature"] == signature(branch)
    model = AnatomicalClassifier(branch)
    model.load_state_dict(state["ema"], strict=True)
    model.to(device).eval()
    stats = tuple(np.asarray(state[f"geometry_{field}"], np.float32) for field in ("mean", "std"))
    return model, stats


@torch.inference_mode()
def views(model, records, branch, stats, workers, device, parity=None):
    outputs = []
    for flipped in (False, True):
        ds = FullImages(records, branch, stats, SEED, flipped=flipped)
        values = []
        for batch in loader(ds, workers):
            *args, _ = batch_device(batch, device)
            logits = logits_for(model, args)
            if parity is not None:
                torch.testing.assert_close(logits, logits_for(parity, args), rtol=0, atol=0)
            values.append(logits.cpu())
        outputs.append(torch.cat(values))
    assert all(torch.isfinite(logits).all() for logits in outputs)
    return outputs


@torch.inference_mode()
def clean_probe(model, records, branch, stats, workers, device, pos_w):
    losses = []
    for batch in loader(FullImages(records, branch, stats, SEED), workers):
        *args, y = batch_device(batch, device)
        targets, weights = calibrated_targets(y, pos_w)
        loss = F.binary_cross_entropy_with_logits(logits_for(model, args), targets, weight=weights,
                                                  reduction="sum")
        losses.append(float(loss))
    return sum(losses) / len(records)


def train(branch, fold, rows, gt, workers, smoke, device):
    seed = SEED + fold
    torch.manual_seed(seed)
    train_rows = [row for row in rows if int(row["fold"]) != fold]
    train_groups = {row["group_id"] for row in train_rows}
    assert train_groups.isdisjoint(row["group_id"] for row in rows if int(row["fold"]) == fold)
    records = [image_record(fn, gt[fn]["gts"][0]["bbox"], gt) for fn in
               (row["filename"] for row in train_rows)]
    n_mal = sum(record[-1] for record in records)
    n_ben = len(records) - n_mal
    pos_w = math.sqrt(n_ben / n_mal)
    geom = np.stack([geometry(pixel_box(box, w, h), w, h) for _, w, h, box, _ in records])
    stats = geom.mean(axis=0), geom.std(axis=0).clip(1e-6)
    rng = np.random.default_rng(seed)
    if smoke:
        # Fixed, roughly prevalence-preserving subset of the outer training fold.
        indexes = [rng.choice([i for i, r in enumerate(records) if r[-1] == cls],
                              count, replace=False) for cls, count in ((0, 75), (1, 21))]
        records = [records[i] for i in rng.permutation(np.concatenate(indexes))]
    steps = math.ceil(len(records) / BATCH)
    epochs = 2 if smoke else EPOCHS
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model = AnatomicalClassifier(branch, pretrained=True).to(device)
    ema = deepcopy(model).requires_grad_(False).eval()
    if branch == "swin":
        model.backbone.set_grad_checkpointing(True)
    optimizer = torch.optim.AdamW(model.layer_rates(), weight_decay=.05, fused=True)
    scheduler = lr_schedule(optimizer, steps)
    history, probe_history, step, mixup_steps = [], [], 0, 0
    for epoch in range(epochs):
        dataset = FullImages(records, branch, stats, seed, epoch=epoch)
        model.train()
        running = torch.zeros((), device=device)
        for batch in loader(dataset, workers, shuffle=True):
            *args, y = batch_device(batch, device)
            targets, weights = calibrated_targets(y, pos_w)
            perm, lam = None, 1.0
            if rng.random() < .35:
                lam = float(rng.beta(.2, .2))
                lam = max(lam, 1 - lam)
                perm = torch.randperm(len(y), device=device)
                targets = lam * targets + (1 - lam) * targets[perm]
                weights = lam * weights + (1 - lam) * weights[perm]
                mixup_steps += 1
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(logits_for(model, args, perm, lam),
                                                      targets, weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            step += 1
            update_ema(ema, model, step)
            scheduler.step()
            running += loss.detach() * len(y)
        loss_value = float(running / len(records))
        assert math.isfinite(loss_value)
        history.append(loss_value)
        if smoke:
            probe_history.append(clean_probe(ema, records, branch, stats, workers, device, pos_w))
        print(f"{branch} fold={fold} epoch={epoch + 1}/{epochs} loss={loss_value:.6f} "
              f"peak_reserved={torch.cuda.max_memory_reserved() / 2**30:.2f} GiB "
              f"elapsed={time.monotonic() - start:.1f}s", flush=True)
    assert step == steps * epochs and mixup_steps > 0
    if not smoke:
        np.testing.assert_allclose(scheduler.get_last_lr(), 1e-6, rtol=0, atol=1e-12)
    peak_reserved = torch.cuda.max_memory_reserved() / 2**30
    peak_allocated = torch.cuda.max_memory_allocated() / 2**30
    assert peak_reserved < 20, peak_reserved
    if smoke:
        assert history[1] < history[0] and probe_history[1] < probe_history[0], (history, probe_history)
    path = checkpoint_path(branch, fold, smoke)
    temp = path.with_suffix(".pt.tmp")
    protocol = signature(branch)
    torch.save({"ema": {k: v.cpu() for k, v in ema.state_dict().items()}, "epochs": epochs,
                "geometry_mean": stats[0].tolist(), "geometry_std": stats[1].tolist(),
                "signature": protocol, "fold": fold, "branch": branch}, temp)
    temp.replace(path)
    meta = {"branch": branch, "fold": fold, "epochs": epochs, "history": history, "seed": seed,
            "signature": protocol, "training_records": len(records), "train_groups": len(train_groups),
            "training_folds": [k for k in FOLDS if k != fold], "n_ben_outer_train": n_ben,
            "n_mal_outer_train": n_mal, "pos_w": pos_w, "training_dataset": "datasetA_train",
            "training_boxes": "GT with synthetic jitter", "outer_validation_epoch_selection": False,
            "optimizer_steps": step, "mixup_steps": mixup_steps, "peak_reserved_gib": peak_reserved,
            "peak_allocated_gib": peak_allocated, "physical_gpu": int(os.environ["E4V2_PHYSICAL_GPU"]),
            "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "checkpoint_sha256": sha256(path),
            "clean_weighted_probe_bce": probe_history, "final_lrs": scheduler.get_last_lr()}
    del optimizer, scheduler, model
    if smoke:
        restored, loaded_stats = restore(path, branch, fold, True, device)
        view_logits = views(restored, records[:BATCH], branch, loaded_stats, workers, device, parity=ema)
        meta.update({"forward_checkpoint_parity": True, "logit_shape": list(view_logits[0].shape),
                     "input_shape": [BATCH, 4, ema.size, ema.size],
                     "feature_map_shapes": ema.map_shapes, "pooled_feature_dim": 1283})
        print(f"{branch} smoke checkpoint and both TTA forwards match exactly", flush=True)
    write_json(path.with_suffix(".json"), meta)
    return meta


def exact_keys(fold, fold_by_filename):
    variants = load_pickle(GEOMETRY_CACHE)["variants"]
    items = [item for name in GEOMETRIES for item in variants[name]]
    assert all(item["fold"] == fold_by_filename[item["filename"]] for item in items)
    return list(dict.fromkeys((item["filename"], tuple(item["ref_bbox"])) for item in items
                              if item["fold"] == fold))


def infer(branch, fold, rows, gt, workers, device, checkpoint):
    keys = exact_keys(fold, {row["filename"]: int(row["fold"]) for row in rows})
    fingerprint = sha256(GEOMETRY_CACHE)
    cache = OUT / f"{branch}_scores_fold_{fold}.pkl"
    identity = {"fold": fold, "branch": branch, "checkpoint_sha256": checkpoint["checkpoint_sha256"],
                "geometry_sha256": fingerprint, "epochs": EPOCHS, "hflip_tta": True}
    if cache.exists():
        prior = load_pickle(cache)
        if all(prior.get(key) == value for key, value in identity.items()) and set(keys) == prior["scores"].keys():
            print(f"{branch} fold={fold} exact-box cache already complete", flush=True)
            return
    model, stats = restore(checkpoint_path(branch, fold), branch, fold, False, device)
    records = [image_record(filename, box, gt) for filename, box in keys]
    original, flipped = views(model, records, branch, stats, workers, device)
    averaged = (original + flipped) / 2
    scores = {key: {"logit": logit, "prob": prob, "orig_logit": orig, "hflip_logit": flip}
              for key, logit, prob, orig, flip in zip(keys, averaged.tolist(), averaged.sigmoid().tolist(),
                                                      original.tolist(), flipped.tolist())}
    assert len(scores) == len(keys)
    dump_pickle(cache, {**identity, "scores": scores})
    print(f"{branch} fold={fold} inferred {len(scores)} exact boxes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "fold"))
    parser.add_argument("branch", choices=BACKBONES)
    parser.add_argument("--fold", type=int, required=True, choices=FOLDS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    smoke = args.phase == "smoke"
    assert not smoke or args.fold == 0
    gpu_id = os.environ["E4V2_PHYSICAL_GPU"]
    inventory = json.loads((OUT / "compliance_audit.json").read_text())["gpu_inventory"]
    assert gpu_id in {"0", "1", "2"} and os.environ["CUDA_VISIBLE_DEVICES"] == inventory[gpu_id]["uuid"]
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    rows, gt = split_data()
    device = torch.device("cuda:0")
    checkpoint = completed(args.branch, args.fold, smoke)
    if checkpoint is None:
        checkpoint = train(args.branch, args.fold, rows, gt, args.workers, smoke, device)
    else:
        print(f"{args.branch} fold={args.fold} verified completed checkpoint", flush=True)
    if not smoke:
        torch.cuda.empty_cache()
        infer(args.branch, args.fold, rows, gt, args.workers, device, checkpoint)


if __name__ == "__main__":
    main()
