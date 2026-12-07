"""E3 paths, protected imports, and fold-matched data access."""

import os
import pickle
from pathlib import Path

from r6_e3_run import CACHE_ENV, OUT, ROOT, sha256, write_json

for name, path in CACHE_ENV.items():
    directory = OUT / path
    directory.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(directory)
os.environ.update(NO_ALBUMENTATIONS_UPDATE="1", ALBUMENTATIONS_OFFLINE="1",
                  HF_HUB_OFFLINE="1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")

# Load these before the frozen D-FINE module temporarily sets its E2 cache environment.
import cv2
import numpy as np
import torch

E2 = ROOT / "outputs/r6_e2"
original_cache_env = {name: os.environ[name] for name in CACHE_ENV}
for name in ("cache", "ultralytics", "cache/matplotlib", "tmp", "cache/cuda", "cache/torch"):
    assert (E2 / name).is_dir(), f"Missing frozen E2 cache directory: {name}"
try:
    import r6_e2_train_dfine as dfine
finally:
    os.environ.update(original_cache_env)

from r6_e2_eval_dfine import CANDIDATES, VIEW_PATHS

FAMILIES = ("yv8m", "rtdetr", "dfinel")
FOLDS = tuple(range(5))
EDGES = ("x1", "y1", "x2", "y2")
SPLITS, IMAGES = dfine.SPLITS, dfine.IMAGES
PREPARED = OUT / "full_image_geometry.pkl"
ZOOM = OUT / "cache_zoom_views.pkl"
GEOMETRY = OUT / "geometry_e3.pkl"


def load_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def dump_pickle(path, value):
    dfine.dump_pickle(path, value)


def detector_weights(fold):
    return {
        "yv8m": ROOT / f"outputs/yolov8m_640_last80/weights/fold_{fold}/weights/last.pt",
        "rtdetr": ROOT / f"outputs/rtdetr_l_640_last80/weights/fold_{fold}/weights/last.pt",
        "dfinel": E2 / f"fold_{fold}_last_ema.pth",
    }


def pixel_scale(w, h):
    return np.array([w, h, w, h], dtype=float)


def pixel_variance(w, h):
    return np.square(1.0 / pixel_scale(w, h)) / 12.0


def source_signature(paths):
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def e3_source(name):
    return Path(__file__).with_name(f"r6_e3_{name}.py")
