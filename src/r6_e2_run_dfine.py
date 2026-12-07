#!/usr/bin/env python3
"""Run the gated D-FINE experiment on physical GPUs 0, 1 and 2."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
from r6_e2_train_dfine import EPOCHS, FOLDS, OUT, ROOT, sha256, write_json

PYTHON = ROOT / ".venv/bin/python"
WAVES = (((0, 0), (1, 1), (2, 2)), ((3, 0), (4, 1)))


def launch(script, arguments, log_name, gpu=None):
    env = {
        **os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu),
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1", "NO_ALBUMENTATIONS_UPDATE": "1",
    }
    with (OUT / log_name).open("a") as log:
        process = subprocess.Popen(
            [str(PYTHON), "-B", "-u", str(ROOT / "src" / script), *map(str, arguments)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        )
    return process, log_name


def wait_all(processes):
    failures = [(name, code) for process, name in processes if (code := process.wait())]
    if failures:
        raise RuntimeError(f"Child processes failed: {failures}. Logs are under {OUT}")


def complete_training(fold):
    meta_path = OUT / f"fold_{fold}_run_meta.json"
    checkpoint = OUT / f"fold_{fold}_last_ema.pth"
    if not meta_path.is_file() or not checkpoint.is_file():
        return False
    meta = json.loads(meta_path.read_text())
    return (meta["fold"] == fold and meta["completed_epochs"] == EPOCHS and not meta["smoke"]
            and meta.get("final_ema_sha256") == sha256(checkpoint))


def verify_smoke():
    path = OUT / "smoke/fold_0_run_meta.json"
    if not path.is_file() or not json.loads(path.read_text()).get("final_ema_sha256"):
        wait_all([launch("r6_e2_train_dfine.py", ("--fold", 0, "--smoke"), "smoke_fold_0.log", gpu=0)])
    meta = json.loads(path.read_text())
    assert meta["smoke"] and meta["physical_gpu"] == "0" and meta["completed_epochs"] == 2
    assert meta["history"][1]["loss"] < meta["history"][0]["loss"]
    assert meta["history"][1]["validation_diagnostic"]["mAP50_95"] > 0
    assert sha256(OUT / "smoke/fold_0_smoke_ema.pth") == meta["final_ema_sha256"]
    return meta


def freeze_check():
    status = subprocess.check_output(
        ["git", "-c", "core.quotePath=false", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT, text=True,
    )
    (OUT / "git_status_after.txt").write_text(status)
    original = (OUT / "git_status_before.txt").read_text().splitlines()
    current = [line for line in status.splitlines()
               if not (line.startswith("?? src/r6_e2_") and line.endswith(".py"))]
    inventory = subprocess.check_output(
        ["find", "src", "docs", "splits", "weights", "outputs",
         "-path", "outputs/r6_e2", "-prune", "-o", "-type", "f", "-printf", "%p\t%s\t%T@\n"],
        cwd=ROOT, text=True,
    ).splitlines()
    inventory = sorted(line for line in inventory if not (
        line.startswith("src/r6_e2_") and line.split("\t", 1)[0].endswith(".py")
    ))
    (OUT / "frozen_files_after.tsv").write_text("\n".join(inventory) + "\n")
    previous = (OUT / "frozen_files_before.tsv").read_text().splitlines()
    summary = {"git_status_matches_initial": original == current,
               "frozen_inventory_matches_initial": previous == inventory,
               "existing_e2_summary_bytes": (OUT / "codex_e2_summary.md").stat().st_size}
    write_json(OUT / "isolation_verification.json", summary)
    assert original == current and previous == inventory and summary["existing_e2_summary_bytes"] == 0
    return summary


def run():
    status = OUT / "pipeline_status.json"
    start = time.monotonic()
    phase = "verify_smoke"

    def set_phase(name):
        nonlocal phase
        phase = name
        write_json(status, {"phase": phase, "pid": os.getpid(), "seconds": time.monotonic() - start})
        print(phase, flush=True)

    try:
        set_phase(phase)
        smoke = verify_smoke()
        for i, wave in enumerate(WAVES, 1):
            set_phase(f"train_wave_{i}")
            wait_all([
                launch("r6_e2_train_dfine.py", ("--fold", fold), f"train_fold_{fold}.log", gpu)
                for fold, gpu in wave if not complete_training(fold)
            ])
        assert all(complete_training(fold) for fold in FOLDS)
        runs = {str(fold): json.loads((OUT / f"fold_{fold}_run_meta.json").read_text()) for fold in FOLDS}
        write_json(OUT / "run_meta.json", {"smoke": smoke, "folds": runs,
                   "scheduling_waves": WAVES, "training_wall_seconds": time.monotonic() - start})
        for i, wave in enumerate(WAVES, 1):
            set_phase(f"cache_wave_{i}")
            wait_all([
                launch("r6_e2_cache_dfine.py", ("--fold", fold), f"cache_fold_{fold}.log", gpu)
                for fold, gpu in wave
            ])
        set_phase("combine_views_and_fuse")
        wait_all([launch("r6_e2_cache_dfine.py", ("--combine",), "combine_views.log")])
        wait_all([launch("r6_e2_eval_dfine.py", ("--geometry",), "build_geometry.log")])
        for i, wave in enumerate(WAVES, 1):
            set_phase(f"stage2_wave_{i}")
            wait_all([
                launch("r6_e2_eval_dfine.py", ("--stage2-fold", fold), f"stage2_fold_{fold}.log", gpu)
                for fold, gpu in wave
            ])
        set_phase("score_and_bootstrap")
        freeze_check()
        wait_all([launch("r6_e2_eval_dfine.py", ("--evaluate",), "evaluate.log")])
        for path in ("e2_results.json", "e2_report.md", "cache_views_dfinel.pkl", "s2_cache_e2.pkl"):
            assert (OUT / path).stat().st_size > 0
        freeze_check()
        set_phase("complete")
    except Exception as error:
        write_json(status, {"phase": phase, "status": "failed", "error": str(error), "pid": os.getpid()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-isolation", action="store_true")
    args = parser.parse_args()
    if args.check_isolation:
        print(json.dumps(freeze_check(), indent=2))
        return
    with (OUT / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()


if __name__ == "__main__":
    main()
