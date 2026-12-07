"""Isolation inventory and provenance for the local ImageNet backbones."""

import argparse
import fnmatch
import json
from pathlib import Path
import shutil
import urllib.request

from r6_e4_run import ROOT, git_items, inventory_digest, inventory_paths, sha256, write_json

OUT = ROOT / "outputs/r6_e4v2"
BACKBONES = {
    "cnx": {
        "model": "convnext_small.fb_in22k_ft_in1k_384",
        "classifier": "E4v2a_Anat4Zone_ConvNeXtS_Calib",
        "license": "apache-2.0", "created_date": "2022-12-13",
        "revision": "14a837353b6ffeced1c635dc5c8c799356e316f4",
        "sha256": "17e4aa3c6ba437a7ba160dc2792c86ec35a22d4a9d51443f0422e97e14f49097",
        "size": 512, "score_cache": "s2_e4v2a_cnx.pkl",
    },
    "swin": {
        "model": "swin_base_patch4_window12_384.ms_in22k_ft_in1k",
        "classifier": "E4v2b_Anat4Zone_SwinB384_Calib",
        "license": "mit", "created_date": "2023-03-18",
        "revision": "006b1859d333de1eaf2c2c5e332a8d530df6cb8a",
        "sha256": "7ff88869f8609f09e36a48846aba48665c0a4164910391a1d24595d774db85c2",
        "size": 384, "score_cache": "s2_e4v2b_swin.pkl",
    },
}
FROZEN_OUTPUTS = ("round5*", "sprint_a_*", "sprint_b_*", "s2_*", "replay_audit_r5ab*",
                  "rtdetr_l_*", "yolov8m_*", "yolo11l_*", "yolo11m_*", "yolo_folds",
                  "submission_weights")
NEW_SOURCE_PATTERN = "src/r6_e4v2_*.py"


def protected_state():
    tracked = sorted(set(git_items("ls-files", "-z")))
    assert not any(fnmatch.fnmatch(path, NEW_SOURCE_PATTERN) or
                   path.startswith("outputs/r6_e4v2/") for path in tracked)
    groups = {
        "tracked": tracked,
        "e1_to_e4": [path for path in inventory_paths(["src/r6_e[1-4]*.py", "outputs/r6_e[1-4]"])
                     if not fnmatch.fnmatch(path, NEW_SOURCE_PATTERN)],
        "frozen": inventory_paths(["src/r[1-5]*", "scripts/r[1-5]*", "configs/r[1-5]*",
                                   "outputs/r[1-5]*", *("outputs/" + p for p in FROZEN_OUTPUTS)]),
        "pycache": inventory_paths(["src/__pycache__"]),
    }
    hashes = {path: inventory_digest(ROOT / path) for path in sorted(set().union(*groups.values()))}
    status = [line for line in git_items("status", "--porcelain=v1", "-z", "--untracked-files=all")
              if not fnmatch.fnmatch(line, "?? " + NEW_SOURCE_PATTERN)]
    return {"status": status, "inventories": {name: {path: hashes[path] for path in paths}
                                            for name, paths in groups.items()}}


def snapshot():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "isolation_before.json"
    if not path.exists():
        write_json(path, protected_state())


def verify_isolation():
    before = json.loads((OUT / "isolation_before.json").read_text())
    # Honor the authorized scope if the original E1–E4 glob included an E4-v2 file.
    earlier_sources = before["inventories"]["e1_to_e4"]
    excluded = sorted(path for path in earlier_sources if fnmatch.fnmatch(path, NEW_SOURCE_PATTERN))
    for path in excluded:
        del earlier_sources[path]
    after = protected_state()
    differences = {}
    for name, old in before["inventories"].items():
        new = after["inventories"][name]
        differences[name] = {
            "paths_before": len(old), "paths_after": len(new),
            "added": sorted(new.keys() - old.keys()), "removed": sorted(old.keys() - new.keys()),
            "changed": sorted(p for p in old.keys() & new.keys() if old[p] != new[p]),
        }
    status_matches = before["status"] == after["status"]
    count = sum(len(diff[field]) for diff in differences.values()
                for field in ("added", "removed", "changed"))
    result = {"passed": status_matches and count == 0, "git_status_matches_initial": status_matches,
              "inventory_change_count": count, "inventories": differences,
              "excluded_authorized_sources_in_initial_inventory": excluded}
    write_json(OUT / "isolation_after.json", after)
    write_json(OUT / "isolation_verification.json", result)
    return result


def weight_path(branch):
    return OUT / "pretrained" / (BACKBONES[branch]["model"] + ".safetensors")


def compliance(inventory):
    (OUT / "pretrained").mkdir(exist_ok=True)
    audit = {"dataset": "datasetA_train", "dataset_b_access": False, "external_medical_data": [],
             "external_medical_weights": [], "allowed_gpu_indices": [0, 1, 2],
             "gpu_inventory": inventory, "split_file_sha256": sha256(ROOT / "splits/splits_5fold.csv"),
             "backbones": {}}
    for branch, spec in BACKBONES.items():
        model = spec["model"]
        repo = "timm/" + model
        meta_path = OUT / "pretrained" / (model + ".json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
        elif branch == "cnx":
            meta = json.loads((ROOT / "outputs/r6_e4/pretrained" / meta_path.name).read_text())
        else:
            with urllib.request.urlopen("https://huggingface.co/api/models/" + repo + "?blobs=true",
                                        timeout=30) as response:
                meta = json.load(response)
        weights = next(item for item in meta["siblings"] if item["rfilename"] == "model.safetensors")
        assert meta["id"] == repo and meta["sha"] == spec["revision"]
        assert meta["cardData"]["license"] == spec["license"]
        assert meta["createdAt"][:10] == spec["created_date"]
        assert all(meta[field][:10] < "2026-10-10" for field in ("createdAt", "lastModified"))
        assert {"dataset:imagenet-1k", "dataset:imagenet-22k"} <= set(meta["tags"])
        assert weights["lfs"]["sha256"] == spec["sha256"]
        source = (ROOT / "outputs/r6_e4/pretrained" / weight_path(branch).name if branch == "cnx" else
                  Path.home() / ".cache/huggingface/hub" / ("models--timm--" + model) /
                  "snapshots" / spec["revision"] / "model.safetensors")
        target = weight_path(branch)
        if not target.exists():
            temp = target.with_suffix(".tmp")
            shutil.copyfile(source, temp)
            assert sha256(temp) == spec["sha256"]
            temp.replace(target)
        assert sha256(target) == spec["sha256"] and target.stat().st_size == weights["lfs"]["size"]
        write_json(meta_path, meta)
        audit["backbones"][branch] = {
            **spec, "hf_repo": repo, "model_card": "https://huggingface.co/" + repo,
            "created": meta["createdAt"], "last_modified": meta["lastModified"],
            "source_file": str(source), "weight_file": str(target.relative_to(ROOT)),
            "weight_bytes": target.stat().st_size, "pretraining": "ImageNet-22K to ImageNet-1K",
        }
    write_json(OUT / "compliance_audit.json", audit)


if __name__ == "__main__":
    from r6_e4_run import gpu_inventory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "verify"))
    args = parser.parse_args()
    if args.phase == "prepare":
        snapshot()
        compliance(gpu_inventory())
    else:
        assert verify_isolation()["passed"]
