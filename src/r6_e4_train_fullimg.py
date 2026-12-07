"""Full-image ConvNeXt and fixed-epoch, GT-only training shared by E4-A and E4-B."""

import argparse
from copy import deepcopy
import hashlib
import os
import time

import cv2
import numpy as np
from safetensors.torch import load_file
import timm
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from r6_e4_run import (BACKBONES, FOLDS, GEOMETRIES, OUT, ROOT, dump_pickle, load_pickle,
                       sha256, split_data, write_json)
from r6_e4_us_physics import augment, flip_box, geometry, pixel_box, pool_zones, prepare

BATCH_SIZE = 12
SEED = 2026
EMA = .985


def backbone_config(branch):
    return timm.get_pretrained_cfg(BACKBONES[branch]["model"])


def load_backbone(branch, pretrained, **kwargs):
    config = BACKBONES[branch]
    overlay = None
    if pretrained:
        weight_file = OUT / "pretrained" / (config["model"]+".safetensors")
        assert sha256(weight_file) == config["sha256"]
        overlay = {"state_dict": load_file(str(weight_file))}
    return timm.create_model(config["model"], pretrained=pretrained, pretrained_cfg_overlay=overlay,
                             num_classes=0, **kwargs)


class FullImage(nn.Module):
    size = 512
    epochs = 30
    weight_decay = .02

    def __init__(self, pretrained):
        super().__init__()
        self.backbone = load_backbone("fullimg", pretrained)
        stem = self.backbone.stem[0]
        expanded = nn.Conv2d(4, stem.out_channels, stem.kernel_size, stride=stem.stride)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, :3].copy_(stem.weight)
            expanded.bias.copy_(stem.bias)
        self.backbone.stem[0] = expanded
        self.backbone.head = nn.Identity()
        self.project3 = nn.Conv2d(384, 256, 1)
        self.project4 = nn.Conv2d(768, 256, 1)
        self.fusion = nn.Sequential(nn.Conv2d(512, 256, 1), nn.GroupNorm(32, 256), nn.GELU())
        self.head = nn.Sequential(nn.LayerNorm(1283), nn.Dropout(.30), nn.Linear(1283, 1))

    def forward(self, image, box, valid, geo):
        x = self.backbone.stem(image)
        for stage in self.backbone.stages[:3]:
            x = stage(x)
        assert x.shape[1:] == (384, 32, 32)
        y = self.backbone.stages[3](x)
        assert y.shape[1:] == (768, 16, 16)
        x = self.project3(x)
        y = F.interpolate(self.project4(y), size=x.shape[-2:], mode="bilinear", align_corners=False)
        feature = x + self.fusion(torch.cat([x, y], dim=1))
        intra, peri, post, ref = pool_zones(feature, box, valid, include_reference=True)
        return self.head(torch.cat([intra, peri, post, intra-ref, post-ref, geo], dim=1)).squeeze(1)

    def layer_rates(self):
        return [{"params": list(self.backbone.parameters()), "lr": 4e-5},
                {"params": [p for name, p in self.named_parameters() if not name.startswith("backbone.")],
                 "lr": 4e-4}]


class BoxDataset(Dataset):
    def __init__(self, records, branch, size, stats, seed, training=False, flipped=False):
        self.records = records
        self.branch, self.size, self.stats = branch, size, stats
        self.seed, self.training, self.flipped = seed, training, flipped
        self.epoch = 0
        config = backbone_config(branch)
        self.mean = np.asarray(config.mean, np.float32)
        self.std = np.asarray(config.std, np.float32)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        filename, width, height, bbox, target = self.records[index]
        path = ROOT / "datasetA_train/images" / filename
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (height, width):
            raise ValueError(f"Invalid Dataset A image: {filename}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        box = pixel_box(bbox, width, height)
        if self.training:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
            image, box = augment(image, box, rng)
        if self.flipped:
            image, box = image[:, ::-1], flip_box(box, width)
        model_image, box, valid, geo = prepare(image, box, self.branch, self.size, self.mean, self.std)
        mean, std = self.stats
        return model_image, box, valid, (geo-mean)/std, np.float32(target)


def image_record(filename, bbox, gt):
    row = gt[filename]
    return filename, row["w"], row["h"], bbox, row["gts"][0]["cls"]


def loader(dataset, workers, shuffle=False):
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, generator=torch.Generator().manual_seed(dataset.seed+dataset.epoch))


def batch_device(batch, device):
    return tuple(value.to(device, non_blocking=True) for value in batch)


def logits_for(model, args):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(*args)
    assert output.shape == args[0].shape[:1]
    return output.float()


@torch.no_grad()
def ema_step(target, source):
    torch._foreach_lerp_(list(target.parameters()), list(source.parameters()), 1-EMA)
    for avg, current in zip(target.buffers(), source.buffers()):
        avg.copy_(current)


def schedule(optimizer, steps, epochs, smoke):
    warmup = steps * (1 if smoke else 3)
    linear = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1/warmup, total_iters=warmup)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps*epochs-warmup)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [linear, cosine], milestones=[warmup])


def checkpoint_path(branch, fold, smoke):
    return OUT / f"{branch}_{'smoke' if smoke else 'final'}_fold_{fold}.pt"


def protocol_signature(branch):
    paths = ["src/r6_e4_train_fullimg.py", "src/r6_e4_us_physics.py", "splits/splits_5fold.csv"]
    if branch == "eva02":
        paths.append("src/r6_e4_train_eva02.py")
    return {path: sha256(ROOT/path) for path in paths}


def train(factory, branch, fold, gt, rows, device, workers, smoke):
    seed = SEED+fold
    torch.manual_seed(seed)
    names = [row["filename"] for row in rows if int(row["fold"]) != fold]
    assert not (set(names) & {row["filename"] for row in rows if int(row["fold"]) == fold})
    records = [image_record(fn, gt[fn]["gts"][0]["bbox"], gt) for fn in names]
    raw_geometry = np.stack([geometry(pixel_box(box, w, h), w, h) for _, w, h, box, _ in records])
    stats = (raw_geometry.mean(axis=0), raw_geometry.std(axis=0).clip(1e-6))
    if smoke:
        # Fixed, balanced training subset. The clean probe uses those same training images.
        rng = np.random.default_rng(seed)
        subset = [rng.choice([i for i, row in enumerate(records) if row[-1] == cls], 48, replace=False)
                  for cls in (0, 1)]
        records = [records[i] for i in rng.permutation(np.concatenate(subset))]
    epochs = 2 if smoke else factory.epochs
    dataset = BoxDataset(records, branch, factory.size, stats, seed, training=True)
    model = factory(pretrained=True).to(device)
    shadow = deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(model.layer_rates(), weight_decay=factory.weight_decay, fused=True)
    scheduler = schedule(optimizer, len(loader(dataset, 0)), epochs, smoke)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    history = []
    smoke_probes = []
    for epoch in range(epochs):
        dataset.epoch = epoch
        model.train()
        running_loss = torch.zeros((), device=device)
        for batch in loader(dataset, workers, shuffle=True):
            image, box, valid, geo, y = batch_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = logits_for(model, (image, box, valid, geo))
            loss = F.binary_cross_entropy_with_logits(logits, y*.97+.015)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            ema_step(shadow, model)
            scheduler.step()
            running_loss += loss.detach()*len(y)
        mean_loss = float(running_loss/len(dataset))
        if not np.isfinite(mean_loss):
            raise RuntimeError(f"non-finite training loss at epoch {epoch+1}")
        history.append(mean_loss)
        if smoke:
            probe = BoxDataset(records[:24], branch, factory.size, stats, seed)
            with torch.inference_mode():
                losses = []
                for batch in loader(probe, workers):
                    *args, labels = batch_device(batch, device)
                    losses.append(float(F.binary_cross_entropy_with_logits(logits_for(shadow, args), labels)))
                smoke_probes.append(float(np.mean(losses)))
        print(f"fold={fold} {branch} epoch={epoch+1}/{epochs} loss={mean_loss:.6f} "
              f"elapsed_seconds={time.monotonic()-start:.1f}", flush=True)
    peak_reserved = torch.cuda.max_memory_reserved()/2**30
    peak_allocated = torch.cuda.max_memory_allocated()/2**30
    assert peak_reserved < 20, peak_reserved
    if smoke:
        assert smoke_probes[-1] < smoke_probes[0], smoke_probes
    path = checkpoint_path(branch, fold, smoke)
    temp = path.with_suffix(".tmp")
    torch.save({"ema": {k: v.cpu() for k, v in shadow.state_dict().items()}, "epochs": epochs,
                "geometry_mean": stats[0].tolist(), "geometry_std": stats[1].tolist(),
                "signature": protocol_signature(branch), "fold": fold, "branch": branch}, temp)
    temp.replace(path)
    meta = {"fold": fold, "branch": branch, "epochs": epochs, "history": history, "seed": seed,
            "training_records": len(dataset), "training_folds": [f for f in FOLDS if f != fold],
            "training_dataset": "datasetA_train", "training_boxes": "GT with synthetic jitter",
            "train_groups": len({row["group_id"] for row in rows if int(row["fold"]) != fold}),
            "peak_reserved_gib": peak_reserved, "peak_allocated_gib": peak_allocated,
            "physical_gpu": int(os.environ["E4_PHYSICAL_GPU"]),
            "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "clean_training_probe_bce": smoke_probes,
            "checkpoint_sha256": sha256(path)}
    write_json(path.with_suffix(".json"), meta)
    return records, shadow


@torch.inference_mode()
def infer(factory, branch, fold, gt, device, workers, smoke, smoke_records=None, shadow=None):
    path = checkpoint_path(branch, fold, smoke)
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert state["epochs"] == (2 if smoke else factory.epochs)
    assert state["fold"] == fold and state["branch"] == branch and state["signature"] == protocol_signature(branch)
    model = factory(pretrained=False)
    model.load_state_dict(state["ema"], strict=True)
    model.to(device).eval()
    del state["ema"]
    stats = tuple(np.asarray(state["geometry_"+part], np.float32) for part in ("mean", "std"))
    if smoke:
        records = smoke_records[:BATCH_SIZE]
        keys = []
    else:
        variants = load_pickle(ROOT/"outputs/r6_e3/geometry_e3.pkl")["variants"]
        keys = list(dict.fromkeys((item["filename"], tuple(item["ref_bbox"])) for geometry_name in GEOMETRIES
                                  for item in variants[geometry_name] if item["fold"] == fold))
        records = [image_record(filename, box, gt) for filename, box in keys]
    per_view = []
    for flipped in (False, True):
        dataset = BoxDataset(records, branch, factory.size, stats, SEED, flipped=flipped)
        values = []
        for batch in loader(dataset, workers):
            *args, _ = batch_device(batch, device)
            outputs = logits_for(model, args)
            if smoke:
                torch.testing.assert_close(outputs, logits_for(shadow, args), rtol=0, atol=0)
            values.append(outputs.cpu())
        per_view.append(torch.cat(values))
    ensemble = .5*(per_view[0]+per_view[1])
    probs = ensemble.sigmoid()
    assert torch.isfinite(ensemble).all()
    if smoke:
        meta = __import__("json").loads(path.with_suffix(".json").read_text())
        meta.update({"forward_checkpoint_parity": True, "logit_shape": list(ensemble.shape),
                     "input_shape": list(args[0].shape), "tta": "mean logits then sigmoid"})
        write_json(path.with_suffix(".json"), meta)
    else:
        scores = {key: {"logit": float(value), "prob": float(prob), "orig_logit": float(orig),
                        "hflip_logit": float(flip)} for key, value, prob, orig, flip in
                  zip(keys, ensemble, probs, *per_view)}
        assert len(scores) == len(records)
        dump_pickle(OUT/f"{branch}_scores_fold_{fold}.pkl",
                    {"fold": fold, "checkpoint_sha256": sha256(path), "scores": scores})
    print(f"{branch} fold {fold}: verified {len(records)} inference records", flush=True)


def main(factory=FullImage, branch="fullimg"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "train", "infer"))
    parser.add_argument("--fold", type=int, choices=FOLDS, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    assert os.environ.get("E4_PHYSICAL_GPU") in {"0", "1", "2"}
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    assert args.phase != "smoke" or args.fold == 0
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    rows, gt = split_data()
    device = torch.device("cuda:0")
    if args.phase in ("train", "smoke"):
        records, shadow = train(factory, branch, args.fold, gt, rows, device, args.workers,
                                smoke=args.phase == "smoke")
    if args.phase == "smoke":
        infer(factory, branch, args.fold, gt, device, args.workers, True, records, shadow)
    elif args.phase == "infer":
        infer(factory, branch, args.fold, gt, device, args.workers, False)


if __name__ == "__main__":
    main()
