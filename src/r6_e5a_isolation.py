"""Record and verify the protected workspace without traversing Dataset B."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/r6_e5a"
CACHE = OUT / "cache"


def configure():
    for name, dirname in {
        "XDG_CACHE_HOME": "xdg", "TORCH_HOME": "torch", "YOLO_CONFIG_DIR": "ultralytics",
        "MPLCONFIGDIR": "matplotlib", "TMPDIR": "tmp", "CUDA_CACHE_PATH": "cuda",
        "HF_HOME": "huggingface", "TRITON_CACHE_DIR": "triton", "NUMBA_CACHE_DIR": "numba",
        "TORCHINDUCTOR_CACHE_DIR": "inductor", "JOBLIB_TEMP_FOLDER": "joblib",
    }.items():
        path = CACHE / dirname
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    os.environ["NO_ALBUMENTATIONS_UPDATE_CHECK"] = "1"
    os.environ["ULTRALYTICS_OFFLINE"] = "true"


def sha256(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT)


def is_new_source(name):
    path = Path(name)
    return path.parent == Path("src") and path.name.startswith("r6_e5a_") and path.suffix == ".py"


def snapshot():
    tracked = {os.fsdecode(path) for path in git("ls-files", "-z").split(b"\0") if path}
    status = [os.fsdecode(line) for line in git(
        "status", "--porcelain=v1", "-z", "--untracked-files=all"
    ).split(b"\0") if line]
    roots = ("src", "docs", "configs", "splits", "weights", "outputs")
    protected = tracked.copy()
    for root in roots:
        for dirname, dirs, files in os.walk(ROOT / root):
            dirs.sort()
            relative_dir = Path(dirname).relative_to(ROOT)
            if relative_dir == Path("outputs"):
                dirs[:] = [name for name in dirs if name != OUT.name]
            entries = [*files, *(name for name in dirs if (Path(dirname) / name).is_symlink())]
            if relative_dir == Path("src/__pycache__") or relative_dir.is_relative_to("src/__pycache__"):
                protected.add(str(relative_dir))
            for name in entries:
                candidate = str(relative_dir / name)
                if not is_new_source(candidate):
                    protected.add(candidate)
    inventory = {}
    for name in sorted(protected):
        if Path(name).parts[0].startswith("datasetB"):
            raise RuntimeError("A protected path unexpectedly points into Dataset B")
        path = ROOT / name
        if path.is_symlink():
            raw = os.fsencode(os.readlink(path))
            inventory[name] = {"symlink": os.fsdecode(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        elif path.is_file():
            stat = path.stat()
            inventory[name] = {
                "sha256": sha256(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                "mode": stat.st_mode,
            }
        elif path.is_dir():
            inventory[name] = {"directory": True}
        else:
            inventory[name] = {"missing": True}
    return {"tracked": sorted(tracked), "git_status": status, "protected": inventory}


def take_initial():
    path = OUT / "isolation_before.json"
    if not path.exists():
        write_json(path, snapshot())


def verify():
    initial = json.loads((OUT / "isolation_before.json").read_text())
    current = snapshot()
    before, after = initial["protected"], current["protected"]
    differences = sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
    statuses = [
        [line for line in side["git_status"] if not (line.startswith("?? ") and (
            is_new_source(line[3:]) or line[3:].startswith("outputs/r6_e5a/")
        ))] for side in (initial, current)
    ]
    result = {
        "passed": not differences and initial["tracked"] == current["tracked"] and statuses[0] == statuses[1],
        "inventory_change_count": len(differences),
        "protected_file_count_before": len(before), "protected_file_count_after": len(after),
        "tracked_files_unchanged": initial["tracked"] == current["tracked"]
        and not set(differences).intersection(initial["tracked"]),
        "git_status_unchanged_outside_e5a": statuses[0] == statuses[1],
        "git_status_before": initial["git_status"], "git_status_after": current["git_status"],
        "src_pycache_unchanged": not any(name.startswith("src/__pycache__") for name in differences),
        "frozen_outputs_unchanged": not any(name.startswith("outputs/") for name in differences),
        "submission_zip_unchanged": "outputs/队名.zip" not in differences,
        "e1_to_e4v2_sources_unchanged": not any(name.startswith("src/r6_e") for name in differences),
        "changed_paths": differences,
    }
    write_json(OUT / "isolation_verification.json", result)
    if not result["passed"]:
        raise RuntimeError("Workspace isolation check failed")
    return result


if __name__ == "__main__":
    configure()
    if sys.argv[1:] == ["--before"]:
        take_initial()
    elif sys.argv[1:] == ["--verify"]:
        verify()
    else:
        raise SystemExit("Specify --before or --verify")
