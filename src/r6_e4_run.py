"""Run the isolated Dataset A E4 experiment on physical GPUs 0, 1, and 2."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/r6_e4"
PYTHON = ROOT / ".venv/bin/python"
FOLDS = tuple(range(5))
WAVES = (((0, 0), (1, 1), (2, 2)), ((3, 0), (4, 1)))
GEOMETRIES = ("E3c_NestedOOF_BiasCalib_SymEpistemic_lam0.5", "E3a_SymEpistemic_VV")
BACKBONES = {
    "fullimg": {"model": "convnext_small.fb_in22k_ft_in1k_384", "license": "apache-2.0",
                "revision": "14a837353b6ffeced1c635dc5c8c799356e316f4",
                "sha256": "17e4aa3c6ba437a7ba160dc2792c86ec35a22d4a9d51443f0422e97e14f49097"},
    "eva02": {"model": "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", "license": "mit",
              "revision": "81063ecfe9c381a16a19d06f396d6c7011aa426a",
              "sha256": "533937d6f9f8f8d4f50627ef0d00829a5015861a5b67e1c69c5a5e45b7dc2609"},
}
SCRIPTS = {"fullimg": "train_fullimg", "eva02": "train_eva02"}
CLASSIFIERS = {"fullimg": "E4a_FullImg_Anat4Zone_ConvNeXtS", "eva02": "E4b_AnatROI_EVA02Base448"}
CACHE_PATHS = {"XDG_CACHE_HOME": "cache", "YOLO_CONFIG_DIR": "cache/ultralytics",
               "MPLCONFIGDIR": "cache/matplotlib", "TMPDIR": "cache/tmp",
               "CUDA_CACHE_PATH": "cache/cuda", "TORCH_HOME": "cache/torch",
               "NUMBA_CACHE_DIR": "cache/numba", "TRITON_CACHE_DIR": "cache/triton",
               "HF_HOME": "cache/hf", "TORCHINDUCTOR_CACHE_DIR": "cache/inductor"}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n")
    temp.replace(path)


def load_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def dump_pickle(path, obj):
    temp = path.with_suffix(path.suffix+".tmp")
    with temp.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(path)


def split_data():
    with (ROOT/"splits/splits_5fold.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    groups, gt = {}, {}
    for row in rows:
        name, fold, cls = row["filename"], int(row["fold"]), int(row["cls"])
        assert Path(name).name == name and fold in FOLDS and cls in (0, 1)
        assert groups.setdefault(row["group_id"], (fold, cls)) == (fold, cls)
        label = (ROOT/"datasetA_train/labels"/(Path(name).stem+".txt")).read_text().split()
        assert len(label) == 5 and int(float(label[0])) == cls
        gt[name] = {"w": int(row["width"]), "h": int(row["height"]),
                    "gts": [{"cls": cls, "bbox": tuple(map(float, label[1:]))}]}
    assert len(rows) == len(gt) == 637 and len(groups) == 625
    assert {fold for fold, _ in groups.values()} == set(FOLDS)
    return rows, gt


def git_items(*args):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    result = subprocess.check_output(["git", *args], cwd=ROOT, env=env)
    return result.decode(errors="surrogateescape").split("\0")[:-1]


def inventory_paths(patterns):
    return sorted({str(p.relative_to(ROOT)) for pattern in patterns for root in ROOT.glob(pattern)
                   for p in (root, *root.rglob("*")) if p.is_symlink() or p.is_file()})


def inventory_digest(path):
    if path.is_symlink():
        target = os.readlink(path)
        return {"link": target, "sha256": hashlib.sha256(os.fsencode(target)).hexdigest()}
    if path.is_file():
        return {"sha256": sha256(path), "size": path.stat().st_size}
    return {"missing": True}


def verify_isolation():
    before = json.loads((OUT/"isolation_before.json").read_text())
    supplemental = json.loads((OUT/"isolation_frozen_before.json").read_text())
    expected = {**before["inventories"], "frozen_outputs": supplemental["inventory"]}
    paths = {"tracked": sorted(set(git_items("ls-files", "-z"))),
             "e1_e3": inventory_paths(["src/r6_e[123]*", "outputs/r6_e[123]"]),
             "pycache": inventory_paths(["src/__pycache__"]),
             "frozen": inventory_paths(["src/r[1-5]*", "outputs/r[1-5]*", "scripts/r[1-5]*", "configs/r[1-5]*"]),
             "frozen_outputs": inventory_paths(["outputs/"+pattern for pattern in supplemental["patterns"]])}
    hashes = {name: inventory_digest(ROOT/name) for name in sorted(set().union(*paths.values()))}
    status = []
    for line in git_items("status", "--porcelain=v1", "--untracked-files=all", "-z"):
        path = line[3:] if len(line)>3 and line[2]==" " else line
        if path.startswith("outputs/r6_e4/") or (path.startswith("src/r6_e4_") and path.endswith(".py")):
            continue
        status.append(line)
    actual = {group: {name: hashes[name] for name in names} for group, names in paths.items()}
    differences = {}
    for group, original in expected.items():
        current = actual[group]
        differences[group] = {"paths_before": len(original), "paths_after": len(current),
                              "added": sorted(current.keys()-original.keys()),
                              "removed": sorted(original.keys()-current.keys()),
                              "changed": sorted(k for k in original.keys() & current.keys()
                                                if original[k] != current[k])}
    result = {"passed": status == before["status"] and all(expected[k] == actual[k] for k in expected),
              "git_status_matches_initial": status == before["status"], "inventories": differences}
    write_json(OUT/"isolation_after.json", {"status": status, "inventories": actual})
    write_json(OUT/"isolation_verification.json", result)
    return result


def compliance():
    audit = {"dataset": "datasetA_train", "external_medical_data": [], "external_medical_weights": [],
             "dataset_b_access": False, "allowed_gpu_indices": [0, 1, 2], "backbones": {},
             "split_file_sha256": sha256(ROOT/"splits/splits_5fold.csv")}
    for branch, cfg in BACKBONES.items():
        model = cfg["model"]
        path = OUT/"pretrained"/(model+".safetensors")
        remote = json.loads((OUT/"pretrained"/(model+".json")).read_text())
        weights = next(entry for entry in remote["siblings"] if entry["rfilename"] == "model.safetensors")
        assert remote["sha"] == cfg["revision"] and remote["id"] == f"timm/{model}"
        assert remote["cardData"]["license"] == cfg["license"]
        assert all(remote[k][:10] < "2026-10-10" for k in ("createdAt", "lastModified"))
        assert {"dataset:imagenet-1k", "dataset:imagenet-22k"} <= set(remote["tags"])
        assert sha256(path) == weights["lfs"]["sha256"] == cfg["sha256"]
        audit["backbones"][branch] = {**cfg, "classifier": CLASSIFIERS[branch],
                                     "hf_repo": remote["id"], "created": remote["createdAt"],
                                     "last_modified": remote["lastModified"],
                                     "weight_file": str(path.relative_to(ROOT)), "weight_bytes": path.stat().st_size,
                                     "pretraining": ("ImageNet-22K MIM with EVA-CLIP teacher, then ImageNet-22K and ImageNet-1K"
                                                     if branch == "eva02" else "ImageNet-22K then ImageNet-1K")}
    write_json(OUT/"compliance_audit.json", audit)
    return audit


def gpu_inventory():
    fields = "index,uuid,name"
    result = subprocess.check_output(["nvidia-smi", "-i", "0,1,2", f"--query-gpu={fields}",
                                      "--format=csv,noheader"], text=True)
    inventory = {int(index): {"uuid": uuid.strip(), "device": name.strip()}
                 for index, uuid, name in csv.reader(result.splitlines())}
    assert set(inventory) == {0, 1, 2}
    return inventory


def launch(script, args, tag, gpu=None, inventory=None):
    assert gpu is None or gpu in (0, 1, 2)
    env = {**os.environ, **{name: str(OUT/path) for name, path in CACHE_PATHS.items()},
           "PYTHONDONTWRITEBYTECODE": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES": "" if gpu is None else inventory[gpu]["uuid"],
           "E4_PHYSICAL_GPU": "" if gpu is None else str(gpu),
           "HF_HUB_OFFLINE": "1", "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false",
           "NO_ALBUMENTATIONS_UPDATE": "1", "ALBUMENTATIONS_OFFLINE": "1",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    for path in CACHE_PATHS.values():
        (OUT/path).mkdir(parents=True, exist_ok=True)
    with (OUT/f"{tag}.log").open("a") as log:
        log.write(f"\n{time.strftime('%Y-%m-%dT%H:%M:%S')} {script} {args} physical_gpu={gpu}\n")
        log.flush()
        process = subprocess.Popen([str(PYTHON), "-B", "-u", str(ROOT/"src"/f"r6_e4_{script}.py"),
                                    *map(str, args)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    return tag, process


def wait_group(children):
    pending = dict(children)
    try:
        while pending:
            for tag, process in list(pending.items()):
                status = process.poll()
                if status is None:
                    continue
                if status != 0:
                    raise RuntimeError(f"{tag} exited {status}. See {OUT}/{tag}.log")
                del pending[tag]
            if pending:
                time.sleep(2)
    finally:
        for process in pending.values():
            if process.poll() is None:
                process.terminate()
        for process in pending.values():
            process.wait()


def status(phase, **fields):
    write_json(OUT/"pipeline_status.json", {"phase": phase, **fields})
    print(phase, fields, flush=True)


def smoke(inventory, workers):
    status("smoke")
    wait_group([launch(script, ["smoke", "--fold", 0, "--workers", workers], f"smoke_{branch}",
                       gpu, inventory) for gpu, (branch, script) in enumerate(SCRIPTS.items())])


def check_smoke():
    for branch in SCRIPTS:
        meta = json.loads((OUT/f"{branch}_smoke_fold_0.json").read_text())
        assert meta["epochs"] == 2 and meta["forward_checkpoint_parity"]
        assert meta["clean_training_probe_bce"][1] < meta["clean_training_probe_bce"][0]
        assert meta["peak_reserved_gib"] < 20


def production(inventory, workers):
    check_smoke()
    for wave_number, wave in enumerate(WAVES, 1):
        for branch, script in SCRIPTS.items():
            for phase in ("train", "infer"):
                status(f"wave_{wave_number}_{branch}_{phase}", assignments=wave)
                wait_group([launch(script, [phase, "--fold", fold, "--workers", workers],
                                   f"{phase}_{branch}_fold_{fold}", gpu, inventory)
                            for fold, gpu in wave
                            if not (OUT/(f"{branch}_final_fold_{fold}.json" if phase == "train"
                                         else f"{branch}_scores_fold_{fold}.pkl")).exists()])
    for branch, name in (("fullimg", "s2_e4a_fullimg.pkl"), ("eva02", "s2_e4b_eva02.pkl")):
        fold_cache = [load_pickle(OUT/f"{branch}_scores_fold_{fold}.pkl") for fold in FOLDS]
        scores = {}
        variants = load_pickle(ROOT/"outputs/r6_e3/geometry_e3.pkl")["variants"]
        for fold, archive in enumerate(fold_cache):
            assert archive["fold"] == fold and not (scores.keys() & archive["scores"].keys())
            assert archive["checkpoint_sha256"] == sha256(OUT/f"{branch}_final_fold_{fold}.pt")
            expected = {(item["filename"], tuple(item["ref_bbox"])) for geometry in GEOMETRIES
                        for item in variants[geometry] if item["fold"] == fold}
            assert expected == archive["scores"].keys()
            scores.update(archive["scores"])
        dump_pickle(OUT/name, {"scores": scores, "geometries": GEOMETRIES, "hflip_tta": True,
                               "checkpoints": {c["fold"]: c["checkpoint_sha256"] for c in fold_cache}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("all", "smoke", "continue", "preflight", "verify"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    assert os.environ.get("PYTHONDONTWRITEBYTECODE") == "1"
    with (OUT/"pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "verify":
            assert verify_isolation()["passed"]
            return
        try:
            audit = compliance()
            inventory = gpu_inventory()
            write_json(OUT/"compliance_audit.json", {**audit, "gpu_inventory": inventory})
            if args.phase in ("preflight", "all"):
                wait_group([launch("radiomics_and_eval", ["replay"], "replay")])
            if args.phase in ("smoke", "all"):
                smoke(inventory, args.workers)
                check_smoke()
            if args.phase in ("all", "continue"):
                production(inventory, args.workers)
                status("evaluation")
                wait_group([launch("radiomics_and_eval", ["evaluate", "--jobs", args.jobs], "evaluate")])
                status("isolation_verification")
                assert verify_isolation()["passed"]
                wait_group([launch("report", [], "report")])
                result = json.loads((OUT/"e4_results.json").read_text())
                blocked = sorted({variant for geom in result["nested_calibration"].values()
                                  for variant, entry in geom.items()
                                  if isinstance(entry, dict) and entry.get("status") == "blocked"})
                status("completed_with_blocked_variants", blocked=blocked) if blocked else status("completed")
        except BaseException as error:
            status("failed", error=str(error))
            if args.phase in ("all", "continue"):
                verify_isolation()
            raise


if __name__ == "__main__":
    main()
