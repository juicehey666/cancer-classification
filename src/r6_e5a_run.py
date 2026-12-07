#!/usr/bin/env python3
"""Orchestrate, resume, and verify E5-A on the three permitted physical GPUs."""
import argparse
import fcntl
import json
import os
import subprocess
import time

from r6_e5a_isolation import OUT, ROOT, configure, sha256, take_initial, verify, write_json

FOLDS = range(5)
WAVES = (((0, 0), (1, 1), (2, 2)), ((3, 0), (4, 1)))
E2 = ROOT / "outputs/r6_e2"
E4V2 = ROOT / "outputs/r6_e4v2"
SPLITS = ROOT / "splits/splits_5fold.csv"
PRETRAINED = E2 / "pretrained/dfine_l_obj2coco_e25.pth"
PRETRAINED_SHA = "c913aef6dc89c327c1a8b9e4ee5cf93eeeb3a1692ffe8ab40f1aa576ee6c3611"
SPLIT_SHA = "f0e17fe3723d460080ec1aa5f24d43ef21aa61f9e9292c6f7a18f1ca3967a2bb"


def read(path):
    return json.loads(path.read_text())


def gpu_inventory():
    lines = subprocess.check_output([
        "nvidia-smi", "-i", "0,1,2", "--query-gpu=index,uuid,pci.bus_id,name",
        "--format=csv,noheader",
    ], text=True).splitlines()
    inventory = {}
    for line in lines:
        index, uuid, bus, name = (field.strip() for field in line.split(","))
        inventory[int(index)] = {"uuid": uuid, "pci_bus_id": bus, "name": name}
    assert set(inventory) == {0, 1, 2} and len({item["uuid"] for item in inventory.values()}) == 3
    return inventory


def audit(inventory):
    original = read(OUT / "isolation_before.json")["protected"]

    def verify_input(path, expected=None):
        label = str(path.relative_to(ROOT))
        actual = sha256(path)
        assert actual == original[label]["sha256"] and (expected is None or actual == expected), label
        return {"path": label, "sha256": actual, "size_bytes": path.stat().st_size}

    e2_audit = read(E2 / "compliance_audit.json")
    e4v2_audit = read(E4V2 / "compliance_audit.json")
    assert PRETRAINED_SHA == e2_audit["pretrained"]["sha256"]
    assert SPLIT_SHA == e2_audit["split_sha256"] == e4v2_audit["split_file_sha256"]
    assert e4v2_audit["dataset_b_access"] is False
    assert e4v2_audit["external_medical_data"] == e4v2_audit["external_medical_weights"] == []
    repo_commit = subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(E2 / "D-FINE"), "rev-parse", "HEAD"], text=True
    ).strip()
    assert repo_commit == e2_audit["repository"]["commit"]
    upstream = {"dfinel_s2026": {}, "cnx": {}, "swin": {}, "tight": {}, "mask": {}}
    for fold in FOLDS:
        meta = read(E2 / f"fold_{fold}_run_meta.json")
        assert meta["fold"] == fold and not meta["smoke"] and meta["completed_epochs"] == 80
        assert meta["pretrained_sha256"] == PRETRAINED_SHA and meta["split_sha256"] == SPLIT_SHA
        upstream["dfinel_s2026"][fold] = {
            **verify_input(E2 / f"fold_{fold}_last_ema.pth", meta["final_ema_sha256"]),
            "fine_tuning": "Dataset A fold-excluded images", "base_seed_plus_fold": 2026 + fold,
        }
        for branch in ("cnx", "swin"):
            path = E4V2 / f"{branch}_final_fold_{fold}.pt"
            meta = read(path.with_suffix(".json"))
            assert (meta["branch"], meta["fold"], meta["epochs"]) == (branch, fold, 16)
            assert meta["signature"]["files"]["splits/splits_5fold.csv"] == SPLIT_SHA
            assert meta["outer_validation_epoch_selection"] is False
            upstream[branch][fold] = {
                **verify_input(path, meta["checkpoint_sha256"]),
                "fine_tuning": "Dataset A fold-excluded GT boxes", "backbone": e4v2_audit["backbones"][branch],
            }
        for branch, dirname in (("tight", "s2_convnexts_tight"), ("mask", "round5b_roi_refiner")):
            path = ROOT / f"outputs/{dirname}/weights/fold_{fold}_ema.pt"
            upstream[branch][fold] = verify_input(path)
    split = verify_input(SPLITS, SPLIT_SHA)
    checkpoint_inventory = {
        name: item for name, item in original.items()
        if name.startswith(("outputs/r6_e2/", "outputs/r6_e4v2/"))
        and name.endswith((".pt", ".pth", ".safetensors")) and "sha256" in item
    }
    result = {
        "dataset": "Dataset A", "dataset_root": "datasetA_train", "dataset_b_access": False,
        "external_medical_data": [], "external_medical_weights": [], "network_downloads": [],
        "split": split, "split_sha256": split["sha256"], "images": 637, "duplicate_isolated_groups": 625,
        "allowed_physical_gpus": [0, 1, 2], "gpu_inventory": inventory, "waves": WAVES,
        "pretrained": {**e2_audit["pretrained"], **verify_input(PRETRAINED, PRETRAINED_SHA)},
        "upstream_dfine_repository": e2_audit["repository"], "upstream_checkpoints": upstream,
        "frozen_e2_e4v2_checkpoint_inventory": checkpoint_inventory,
        "seed_base": 20270, "checkpoint_selection": "Fixed epoch 80 EMA",
    }
    write_json(OUT / "compliance_audit.json", result)


def launch(inventory, script, arguments, log_name, gpu=None):
    env = {
        **os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "E5A_PHYSICAL_GPU": "" if gpu is None else str(gpu),
        "CUDA_VISIBLE_DEVICES": "" if gpu is None else inventory[gpu]["uuid"],
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    with (OUT / log_name).open("a") as log:
        process = subprocess.Popen(
            [str(ROOT / ".venv/bin/python"), "-B", "-u", str(ROOT / "src" / script), *map(str, arguments)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        )
    return process, log_name


def wait_all(children):
    failures = [(name, code) for process, name in children if (code := process.wait()) != 0]
    if failures:
        raise RuntimeError(f"Worker failures {failures}. See the logs under {OUT}.")


def run(jobs):
    started = time.monotonic()
    status = OUT / "pipeline_status.json"
    phase = "isolation_snapshot"

    def mark(name, state="running", **extra):
        nonlocal phase
        phase = name
        save = {"phase": phase, "status": state, "pid": os.getpid(),
                "elapsed_seconds": time.monotonic() - started, **extra}
        write_json(status, save)
        print(json.dumps(save), flush=True)

    try:
        mark(phase)
        take_initial()
        mark("verify_provenance")
        inventory = gpu_inventory()
        audit(inventory)
        mark("smoke")
        wait_all([launch(inventory, "r6_e5a_train_dfine.py", ("--fold", 0, "--smoke"), "smoke_fold_0.log", 0)])
        smoke = read(OUT / "smoke/fold_0_run_meta.json")
        assert smoke["physical_gpu"] == 0 and smoke["seed"] == 20270 and smoke["completed_epochs"] == 2
        assert smoke["peak_reserved_vram_bytes"] < 20 * 2**30
        probe = smoke["fixed_train_probe"]
        assert probe["passed"] and probe["after"] < probe["before"]
        assert all(set(row["validation_diagnostic"]["fdr_images_checked_by_size"]) == {"576", "640", "704"}
                   for row in smoke["history"])
        assert smoke["final_ema_sha256"] == sha256(OUT / "smoke/fold_0_smoke_ema.pth")
        for step, script, argument in (
            ("training", "r6_e5a_train_dfine.py", "--fold"),
            ("cache", "r6_e5a_cache_dfine.py", "--fold"),
            ("stage2", "r6_e5a_eval.py", "--stage2-fold"),
        ):
            for number, wave in enumerate(WAVES, 1):
                mark(f"{step}_wave_{number}")
                wait_all([launch(inventory, script, (argument, fold), f"{step}_fold_{fold}.log", gpu)
                          for fold, gpu in wave])
            if step == "training":
                runs = {fold: read(OUT / f"fold_{fold}_run_meta.json") for fold in FOLDS}
                for fold, meta in runs.items():
                    assert (meta["fold"], meta["seed"], meta["completed_epochs"]) == (fold, 20270 + fold, 80)
                    assert meta["final_ema_sha256"] == sha256(OUT / f"fold_{fold}_last_ema.pth")
                write_json(OUT / "run_meta.json", {"smoke": smoke, "folds": runs, "waves": WAVES})
                compliance = read(OUT / "compliance_audit.json")
                compliance["e5a_checkpoints"] = {
                    fold: {"seed": meta["seed"], "sha256": meta["final_ema_sha256"],
                           "epochs": meta["completed_epochs"], "gpu": meta["physical_gpu"]}
                    for fold, meta in runs.items()
                }
                write_json(OUT / "compliance_audit.json", compliance)
            if step == "cache":
                mark("combine_views_and_geometry")
                wait_all([launch(inventory, script, ("--combine",), "combine_views.log")])
                wait_all([launch(inventory, "r6_e5a_eval.py", ("--geometry",), "geometry.log")])
        mark("evaluation")
        wait_all([launch(inventory, "r6_e5a_eval.py", ("--evaluate", "--jobs", jobs), "evaluation.log")])
        for file in ("cache_views_dfinel_s20270.pkl", "e5a_results.json", "e5a_report.md", "compliance_audit.json"):
            assert (OUT / file).stat().st_size > 0
        mark("verify_isolation")
        verify()
        mark("complete", "complete")
    except Exception as error:
        mark(phase, "failed", error=str(error))
        raise


def main():
    configure()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    with (OUT / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.verify_only:
            verify()
        else:
            run(args.jobs)


if __name__ == "__main__":
    main()
