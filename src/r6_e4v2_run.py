"""Run E4-v2 on physical GPUs 0–2 with verified fold checkpoints and frozen replay."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time

from r6_e4_run import (CACHE_PATHS, FOLDS, GEOMETRIES, PYTHON, ROOT, WAVES, dump_pickle,
                       gpu_inventory, load_pickle, split_data, wait_group, write_json)
from r6_e4v2_audit import BACKBONES, OUT, compliance, sha256, snapshot, verify_isolation


def status(phase, **details):
    write_json(OUT / "pipeline_status.json", {"phase": phase, **details})
    print(phase, details, flush=True)


def launch(script, args, tag, inventory, gpu=None):
    assert gpu is None or gpu in (0, 1, 2)
    for path in CACHE_PATHS.values():
        (OUT / path).mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **{key: str(OUT / path) for key, path in CACHE_PATHS.items()},
           "PYTHONDONTWRITEBYTECODE": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES": "" if gpu is None else inventory[gpu]["uuid"],
           "E4V2_PHYSICAL_GPU": "" if gpu is None else str(gpu),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "YOLO_OFFLINE": "true",
           "YOLO_AUTOINSTALL": "false", "NO_ALBUMENTATIONS_UPDATE": "1", "ALBUMENTATIONS_OFFLINE": "1",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    with (OUT / f"{tag}.log").open("a") as log:
        log.write(f"\n{time.strftime('%Y-%m-%dT%H:%M:%S')} {script} {args} physical_gpu={gpu}\n")
        log.flush()
        child = subprocess.Popen([str(PYTHON), "-B", "-u", str(ROOT / f"src/r6_e4v2_{script}.py"),
                                  *map(str, args)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    return tag, child


def combine_scores():
    from r6_e4v2_train import completed, exact_keys, GEOMETRY_CACHE

    rows, _ = split_data()
    fold_by_name = {row["filename"]: int(row["fold"]) for row in rows}
    geometry_sha = sha256(GEOMETRY_CACHE)
    for branch, cfg in BACKBONES.items():
        all_scores, checkpoints = {}, {}
        for fold in FOLDS:
            archive = load_pickle(OUT / f"{branch}_scores_fold_{fold}.pkl")
            meta = completed(branch, fold)
            assert meta is not None
            assert archive["fold"] == fold and archive["branch"] == branch
            assert archive["epochs"] == 16 and archive["hflip_tta"]
            assert archive["checkpoint_sha256"] == meta["checkpoint_sha256"]
            assert archive["geometry_sha256"] == geometry_sha
            scores = archive["scores"]
            assert scores.keys() == set(exact_keys(fold, fold_by_name))
            assert not (all_scores.keys() & scores.keys())
            all_scores.update(scores)
            checkpoints[fold] = archive["checkpoint_sha256"]
        dump_pickle(OUT / cfg["score_cache"], {"scores": all_scores, "geometries": GEOMETRIES,
                    "hflip_tta": True, "epochs": 16, "checkpoints": checkpoints,
                    "geometry_sha256": geometry_sha})


def finalize(inventory):
    results = json.loads((OUT / "e4v2_results.json").read_text())
    assert len(results["detection"]) == len(GEOMETRIES)
    assert all(len(variants) == 10 for variants in results["detection"].values())
    status("isolation_verification")
    verification = verify_isolation()
    if not verification["passed"]:
        raise RuntimeError("Protected files changed. See isolation_verification.json.")
    wait_group([launch("report", [], "report", inventory)])
    status("completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("all", "smoke", "continue", "evaluate", "finalize", "verify"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    assert sys.dont_write_bytecode and os.environ.get("PYTHONDONTWRITEBYTECODE") == "1"
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "verify":
            assert verify_isolation()["passed"]
            return
        if args.phase == "finalize":
            try:
                finalize(gpu_inventory())
            except BaseException as error:
                status("failed", error=str(error))
                raise
            return
        try:
            snapshot()
            inventory = gpu_inventory()
            compliance(inventory)
            if args.phase in ("all", "smoke"):
                status("smoke")
                wait_group([launch("train", ["smoke", branch, "--fold", 0, "--workers", args.workers],
                                   f"smoke_{branch}", inventory, gpu)
                            for gpu, branch in enumerate(BACKBONES)])
                status("smoke_passed")
            if args.phase in ("all", "continue"):
                from r6_e4v2_train import completed

                assert all(completed(branch, 0, smoke=True) is not None for branch in BACKBONES)
                status("frozen_replay")
                wait_group([launch("eval", ["replay"], "replay", inventory)])
                for wave_number, wave in enumerate(WAVES, 1):
                    for branch in BACKBONES:
                        status(f"wave_{wave_number}_{branch}", assignments=wave)
                        wait_group([launch("train", ["fold", branch, "--fold", fold, "--workers",
                                                     args.workers], f"{branch}_fold_{fold}", inventory, gpu)
                                    for fold, gpu in wave])
                combine_scores()
            if args.phase in ("all", "continue", "evaluate"):
                status("evaluation")
                wait_group([launch("eval", ["evaluate", "--jobs", args.jobs], "evaluate", inventory)])
                finalize(inventory)
        except BaseException as error:
            status("failed", error=str(error))
            if (OUT / "isolation_before.json").exists():
                verify_isolation()
            raise


if __name__ == "__main__":
    main()
