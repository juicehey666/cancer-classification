#!/usr/bin/env python3
"""Orchestrate the E3 Dataset A experiment and verify the frozen workspace."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import stat
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/r6_e3"
PYTHON = ROOT / ".venv/bin/python"
WAVES = (((0, 0), (1, 1), (2, 2)), ((3, 0), (4, 1)))
CACHE_ENV = {
    "XDG_CACHE_HOME": "cache", "YOLO_CONFIG_DIR": "cache/ultralytics",
    "MPLCONFIGDIR": "cache/matplotlib", "TMPDIR": "cache/tmp",
    "CUDA_CACHE_PATH": "cache/cuda", "TORCH_HOME": "cache/torch",
    "NUMBA_CACHE_DIR": "cache/numba", "PYTHONPYCACHEPREFIX": "cache/pyc",
    "TRITON_CACHE_DIR": "cache/triton", "HF_HOME": "cache/hf",
}


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT,
                                   env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})


def snapshot():
    tracked = set(os.fsdecode(name) for name in git("ls-files", "-z").split(b"\0") if name)
    status = git("-c", "core.quotePath=false", "status", "--porcelain=v1",
                 "--untracked-files=all").decode().splitlines()
    status = [line for line in status if not re.fullmatch(r"\?\? src/r6_e3_[^/]+\.py", line)]
    # Dataset B is intentionally absent from all filesystem walks.
    roots = ("src", "docs", "splits", "configs", "weights", "outputs", "datasetA_train")
    paths = set(tracked)
    for root in roots:
        for directory, dirs, files in os.walk(ROOT / root):
            path = Path(directory)
            dirs[:] = [name for name in dirs if path / name != OUT]
            paths.update(str((path / name).relative_to(ROOT)) for name in files)
            paths.update(str((path / name).relative_to(ROOT)) for name in dirs
                         if (path / name).is_symlink())
            if path == ROOT / "src/__pycache__":
                paths.add("src/__pycache__")
    inventory = {}
    hashed_content = {}
    for name in sorted(paths):
        if name not in tracked and re.fullmatch(r"src/r6_e3_[^/]+\.py", name):
            continue
        path = ROOT / name
        try:
            info = path.lstat()
        except FileNotFoundError:
            inventory[name] = {"missing": True}
            continue
        entry = {"size": info.st_size, "mtime_ns": info.st_mtime_ns, "mode": info.st_mode}
        deep_check = name in tracked or name.startswith((
            "src/", "outputs/r6_e1/", "outputs/r6_e2/", "outputs/sprint_b_ensemble/"))
        if stat.S_ISLNK(info.st_mode):
            entry["target"] = os.readlink(path)
        elif deep_check and stat.S_ISREG(info.st_mode):
            inode = (info.st_dev, info.st_ino)
            if inode not in hashed_content:
                hashed_content[inode] = sha256(path)
            entry["sha256"] = hashed_content[inode]
        inventory[name] = entry
    return {"git_status": status, "tracked": sorted(tracked), "inventory": inventory}


def verify_isolation():
    before = json.loads((OUT / "isolation_before.json").read_text())
    after = snapshot()
    write_json(OUT / "isolation_after.json", after)
    old, new = before["inventory"], after["inventory"]
    changed = sorted(name for name in old.keys() & new.keys() if old[name] != new[name])
    added = sorted(new.keys() - old.keys())
    removed = sorted(old.keys() - new.keys())
    match_status = before["git_status"] == after["git_status"]
    match_tracked = before["tracked"] == after["tracked"]
    result = {
        "passed": match_status and match_tracked and not (changed or added or removed),
        "git_status_matches_initial": match_status,
        "tracked_paths_match_initial": match_tracked,
        "frozen_inventory_matches_initial": not (changed or added or removed),
        "paths_inventoried": len(old),
        "sha256_paths": sum("sha256" in record for record in old.values()),
        "changed": changed, "added": added, "removed": removed,
    }
    for key, prefixes in {
        "src_pycache": ("src/__pycache__",),
        "e1_e2": ("src/r6_e1_", "src/r6_e2_", "outputs/r6_e1/", "outputs/r6_e2/"),
    }.items():
        result[f"{key}_matches_initial"] = not any(
            name.startswith(prefixes) for name in changed + added + removed)
    write_json(OUT / "isolation_verification.json", result)
    if not result["passed"]:
        raise RuntimeError(f"Isolation verification failed: {result}")
    return result


def launch(script, args, name, gpu=None):
    assert gpu is None or gpu in (0, 1, 2)
    env = {
        **os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu),
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "NO_ALBUMENTATIONS_UPDATE": "1",
        "ALBUMENTATIONS_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "YOLO_OFFLINE": "true",
        "YOLO_AUTOINSTALL": "false",
        **{name: str(OUT / path) for name, path in CACHE_ENV.items()},
    }
    with (OUT / f"{name}.log").open("w") as log:
        child = subprocess.Popen(
            [str(PYTHON), "-B", "-u", str(ROOT / "src" / f"r6_e3_{script}.py"), *map(str, args)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        )
    return name, child


def wait_for(children):
    try:
        failed = [(name, code) for name, child in children if (code := child.wait())]
    finally:
        for _, child in children:
            if child.poll() is None:
                child.terminate()
                child.wait()
    if failed:
        raise RuntimeError(f"Child failures {failed}. See logs in {OUT}")


def run(jobs, prepare_only=False):
    status = OUT / "pipeline_status.json"
    started = time.monotonic()
    phase = "pre_isolation"

    def set_phase(name, **extra):
        nonlocal phase
        phase = name
        write_json(status, {"phase": name, "pid": os.getpid(),
                            "wall_seconds": time.monotonic() - started, **extra})
        print(name, flush=True)

    set_phase(phase)
    if not (OUT / "isolation_before.json").is_file():
        write_json(OUT / "isolation_before.json", snapshot())
    for relative in CACHE_ENV.values():
        (OUT / relative).mkdir(parents=True, exist_ok=True)
    try:
        set_phase("full_image_fusion_and_replay")
        wait_for([launch("eval", ("prepare",), "prepare")])
        for index, wave in enumerate(WAVES, 1):
            set_phase(f"zoom_wave_{index}")
            wait_for([launch("zoom_cache", ("--fold", fold), f"zoom_fold_{fold}", gpu)
                      for fold, gpu in wave])
        set_phase("zoom_cache_and_geometry")
        wait_for([launch("zoom_cache", ("--combine",), "zoom_combine")])
        if prepare_only:
            set_phase("zoom_ready")
            return
        wait_for([launch("eval", ("geometry",), "geometry")])
        for index, wave in enumerate(WAVES, 1):
            set_phase(f"stage2_wave_{index}")
            wait_for([launch("eval", ("stage2", "--fold", fold), f"stage2_fold_{fold}", gpu)
                      for fold, gpu in wave])
        set_phase("evaluate_and_bootstrap")
        wait_for([launch("eval", ("metrics", "--jobs", jobs), "metrics")])
        set_phase("report")
        wait_for([launch("report", (), "report")])
        set_phase("verify_isolation")
        verify_isolation()
        for name in ("cache_zoom_views.pkl", "s2_cache_e3.pkl", "e3_results.json", "e3_report.md"):
            assert (OUT / name).stat().st_size > 0
        set_phase("complete", status="passed")
    except BaseException as error:
        set_phase(phase, status="failed", error=str(error))
        verify_isolation()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--check-isolation", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.check_isolation:
            print(json.dumps(verify_isolation(), indent=2))
        else:
            run(args.jobs, args.prepare_only)


if __name__ == "__main__":
    main()
