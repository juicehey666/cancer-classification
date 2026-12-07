#!/usr/bin/env python3
"""Export and verify the 40 standalone R6 inference checkpoints."""

import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ("yolov8m", "rtdetr_l", "s2_convnext_tight", "s2_convnext_boxmask")
DFINE = {"dfinel_s2026": ("r6_e2", 2026), "dfinel_s20270": ("r6_e5a", 20270)}
ANATOMICAL = {"s2_e4v2a_cnx": "cnx", "s2_e4v2b_swin": "swin"}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fp16_state_dict(state_dict):
    compressed, overflow = {}, {}
    for name, tensor in state_dict.items():
        if not tensor.is_floating_point():
            compressed[name] = tensor
            continue
        half = tensor.half()
        compressed[name] = half
        # Preserve finite values outside binary16's range (e.g. BatchNorm
        # running variances) while keeping the stored EMA tensors in FP16.
        flat = tensor.flatten()
        indices = torch.nonzero(half.flatten().isinf() & flat.isfinite(), as_tuple=True)[0]
        if indices.numel():
            overflow[name] = {"indices": indices.tolist(), "values": flat[indices].tolist()}
    return compressed, overflow


def export_weights():
    outputs = ROOT / "outputs"
    destination = outputs / "submission_weights_r6"
    if any(path.is_symlink() for path in (
        destination, *(destination / folder for folder in (*FROZEN, *DFINE, *ANATOMICAL))
    )):
        raise ValueError("The export root and model directories must be local directories.")
    files = []
    with TemporaryDirectory(prefix=".submission_weights_r6-", dir=outputs) as temporary:
        staging = Path(temporary)

        def record(folder, filename, source, checkpoint=None):
            relative = Path(folder) / filename
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if checkpoint is None:
                copyfile(source, target)
            else:
                # A file object keeps the archive's internal names independent of the staging path.
                with target.open("wb") as handle:
                    torch.save(checkpoint, handle)
            digest = sha256_file(target)
            if checkpoint is None and digest != sha256_file(source):
                raise ValueError(f"Frozen copy failed verification for {relative}")
            files.append({"path": relative.as_posix(), "bytes": target.stat().st_size,
                          "sha256": digest, "source_path": source.relative_to(ROOT).as_posix(),
                          "precision": "native" if checkpoint is None else "fp16"})
            if checkpoint is not None and "fp16_overflow" in checkpoint:
                files[-1]["restored_overflow_values"] = sum(len(entry["indices"])
                                                          for entry in checkpoint["fp16_overflow"].values())
            print(f"Verified {relative} ({files[-1]['bytes']:,} bytes)", flush=True)

        for fold in range(5):
            ema_name = f"fold_{fold}_ema.pt"
            for folder in FROZEN:
                filename = ema_name if folder.startswith("s2_") else f"fold_{fold}.pt"
                record(folder, filename, outputs / "submission_weights" / folder / filename)
            for folder, (experiment, seed_base) in DFINE.items():
                source = outputs / experiment / f"fold_{fold}_last_ema.pth"
                ckpt = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
                seed = seed_base + fold
                if (ckpt["epoch"], ckpt["fold"], ckpt["smoke"], ckpt.get("seed", seed)) != (80, fold, False, seed):
                    raise ValueError(f"Unexpected D-FINE metadata in {source.name}")
                ckpt["seed"] = seed
                ckpt["ema"]["module"], overflow = fp16_state_dict(ckpt["ema"]["module"])
                if overflow:
                    ckpt["fp16_overflow"] = overflow
                record(folder, ema_name, source, ckpt)
            for folder, branch in ANATOMICAL.items():
                source = outputs / "r6_e4v2" / f"{branch}_final_fold_{fold}.pt"
                ckpt = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
                if (ckpt["branch"], ckpt["fold"], ckpt["epochs"]) != (branch, fold, 16):
                    raise ValueError(f"Unexpected anatomical metadata in {source.name}")
                ckpt["ema"], overflow = fp16_state_dict(ckpt["ema"])
                if overflow:
                    ckpt["fp16_overflow"] = overflow
                record(folder, ema_name, source, ckpt)

        files.sort(key=lambda entry: entry["path"])
        total = sum(entry["bytes"] for entry in files)
        manifest = {"count": len(files), "total_bytes": total, "files": files}
        (staging / "weights_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        destination.mkdir(exist_ok=True)
        for entry in files:
            relative = Path(entry["path"])
            target = destination / relative
            target.parent.mkdir(exist_ok=True)
            (staging / relative).replace(target)
        (staging / "weights_manifest.json").replace(destination / "weights_manifest.json")

    verify_manifest(destination)
    print(f"Verified {len(files)} checkpoints, {total:,} bytes ({total / 2**30:.3f} GiB).")


def verify_manifest(root):
    manifest = json.loads((root / "weights_manifest.json").read_text())
    files = manifest["files"]
    paths = {entry["path"] for entry in files}
    disk_paths = {path.relative_to(root).as_posix() for path in root.rglob("*.pt")}
    if not len(files) == manifest["count"] == len(paths) == 40 or paths != disk_paths:
        raise ValueError("Manifest and checkpoint inventory differ.")
    if sum(entry["bytes"] for entry in files) != manifest["total_bytes"]:
        raise ValueError("Manifest total size differs from its checkpoint entries.")
    for entry in files:
        path = root / entry["path"]
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Manifest verification failed for {entry['path']}")
    return manifest


if __name__ == "__main__":
    torch.set_num_threads(2)
    export_weights()
