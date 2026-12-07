"""Fold-matched exact-coordinate inference with all four frozen Stage 2 branches."""
import json
import os

from r6_e5a_upstream import cuda_device

import cv2
import numpy as np
import torch

from r6_e2_eval_dfine import BACKBONE, WEIGHT_DIRS, box_key, stage2_signature
from r6_e2_train_dfine import FOLDS, IMAGES, dump_pickle
from r6_e4_run import load_pickle
from r6_e4_train_fullimg import image_record
from r6_e4v2_train import EPOCHS as E4_EPOCHS, checkpoint_path, restore, views
from r6_e5a_geometry import GEOMETRY_PATH
from r6_e5a_isolation import OUT, ROOT, sha256
from train_stage2_cls import SpecialistClassifier, predict_probs
from train_stage2_multitask_refiner import MultiTaskROIRefinerNet, predict_multitask_roi

E3 = ROOT / "outputs/r6_e3"
E4V2 = ROOT / "outputs/r6_e4v2"
BRANCHES = {"tight": "p_tight_old", "mask": "p_mask_old", "cnx": "p_e4v2a_cnx", "swin": "p_e4v2b_swin"}


def requests_for(geometry, fold, rows):
    filename_fold = {row["filename"]: int(row["fold"]) for row in rows}
    requests = {}
    for items in geometry["variants"].values():
        for item in items:
            fn, coords = box_key(item)
            assert filename_fold[fn] == item["fold"]
            if item["fold"] == fold:
                requests.setdefault((fn, coords), {"filename": fn, "bbox": coords, "ref_bbox": coords})
    return requests


def score_path(fold):
    return OUT / f"s2_e5a_fold_{fold}.pkl"


def signature(fold):
    audit = json.loads((OUT / "compliance_audit.json").read_text())
    return {"fold": fold, "geometry_sha256": sha256(GEOMETRY_PATH), "hflip_tta": True,
            "split_sha256": audit["split_sha256"], "checkpoint_sha256": {
                branch: audit["upstream_checkpoints"][branch][str(fold)]["sha256"] for branch in BRANCHES
            }}


def warm_archives(fold, identity):
    old_path = E3 / f"s2_cache_e3_fold_{fold}.pkl"
    old = load_pickle(old_path)
    expected = stage2_signature(fold)
    assert old["signature"] == expected and expected["split_sha256"] == identity["split_sha256"]
    assert all(identity["checkpoint_sha256"][branch] == expected["weights"][branch] for branch in ("tight", "mask"))
    archives = {branch: {key: values[i] for key, values in old["scores"].items()}
                for i, branch in enumerate(("tight", "mask"))}
    hashes = {str(old_path.relative_to(ROOT)): sha256(old_path)}
    e3_geometry_sha = sha256(E3 / "geometry_e3.pkl")
    for branch in ("cnx", "swin"):
        path = E4V2 / f"{branch}_scores_fold_{fold}.pkl"
        prior = load_pickle(path)
        fields = (prior["fold"], prior["branch"], prior["epochs"], prior["hflip_tta"], prior["geometry_sha256"],
                  prior["checkpoint_sha256"])
        assert fields == (fold, branch, E4_EPOCHS, True, e3_geometry_sha, identity["checkpoint_sha256"][branch])
        archives[branch] = {key: value["prob"] for key, value in prior["scores"].items()}
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    return archives, hashes


def image_inputs(keys, gt):
    images, dimensions = {}, {}
    for fn in sorted({key[0] for key in keys}):
        raw = cv2.imread(str(IMAGES / fn), cv2.IMREAD_COLOR)
        w, h = gt[fn]["w"], gt[fn]["h"]
        assert raw is not None and raw.shape[:2] == (h, w), fn
        images[fn] = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        dimensions[fn] = (w, h)
    return images, dimensions


def score_old(branch, keys, requests, gt, fold, device):
    images, dimensions = image_inputs(keys, gt)
    checkpoint = torch.load(WEIGHT_DIRS[branch] / f"fold_{fold}_ema.pt", map_location="cpu", weights_only=False)
    if branch == "tight":
        model = SpecialistClassifier(BACKBONE, use_pixel_ar=False, pretrained=False)
    else:
        model = MultiTaskROIRefinerNet(BACKBONE, drop_rate=0.25, pretrained=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model = model.to(device).eval()
    for start in range(0, len(keys), 256):
        batch = keys[start:start + 256]
        items = [requests[key] for key in batch]
        if branch == "tight":
            output = predict_probs(model, items, images, "tight", 384, checkpoint["ar_mean"],
                                   checkpoint["ar_std"], device, hflip_tta=True)
        else:
            output = predict_multitask_roi(model, items, images, dimensions, device, img_size=384, hflip_tta=True)
            output = [item["p_cls_roi"] for item in output]
        assert len(output) == len(batch)
        yield dict(zip(batch, map(float, output)))


def score_anatomical(branch, keys, gt, fold, device):
    model, stats = restore(checkpoint_path(branch, fold), branch, fold, False, device)
    for start in range(0, len(keys), 240):
        batch = keys[start:start + 240]
        records = [image_record(fn, box, gt) for fn, box in batch]
        original, flipped = views(model, records, branch, stats, 3, device)
        output = ((original + flipped) / 2).sigmoid()
        assert len(output) == len(batch)
        yield dict(zip(batch, output.tolist()))


def valid_probabilities(values):
    assert all(np.isfinite(p) and 0 <= p <= 1 for p in values)


def score_fold(fold, geometry, rows, gt):
    requests = requests_for(geometry, fold, rows)
    identity = signature(fold)
    path = score_path(fold)
    prior = load_pickle(path) if path.exists() else {}
    archives, warm_hashes = warm_archives(fold, identity)
    valid_prior = prior.get("signature") == identity and prior.get("warm_cache_sha256") == warm_hashes
    old_scores = prior["scores"] if valid_prior else {}
    scores, reused = {}, {}
    for branch in BRANCHES:
        warm = archives[branch]
        reused[branch] = sum(key in warm for key in requests)
        stored = old_scores.get(branch, {})
        scores[branch] = {key: warm[key] if key in warm else stored[key]
                          for key in requests if key in warm or key in stored}
        valid_probabilities(scores[branch].values())
    doc = {
        "signature": identity, "warm_cache_sha256": warm_hashes, "scores": scores,
        "requested": len(requests), "warm_hits": reused,
        "new_exact_boxes": {branch: len(requests) - count for branch, count in reused.items()},
        "physical_gpu": int(os.environ["E5A_PHYSICAL_GPU"]),
    }
    missing = {branch: [key for key in requests if key not in scores[branch]] for branch in BRANCHES}
    if any(missing.values()):
        device = cuda_device()
        for branch, keys in missing.items():
            if not keys:
                continue
            model_file = ROOT / json.loads((OUT / "compliance_audit.json").read_text())["upstream_checkpoints"][
                branch][str(fold)]["path"]
            assert sha256(model_file) == identity["checkpoint_sha256"][branch]
            batches = (score_old(branch, keys, requests, gt, fold, device) if branch in ("tight", "mask")
                       else score_anatomical(branch, keys, gt, fold, device))
            for batch in batches:
                valid_probabilities(batch.values())
                scores[branch].update(batch)
                dump_pickle(path, doc)
                print(f"Fold {fold} {branch} {len(scores[branch])}/{len(requests)} exact boxes scored", flush=True)
            torch.cuda.empty_cache()
    assert all(set(branch_scores) == set(requests) for branch_scores in scores.values())
    dump_pickle(path, doc)
    print(f"Fold {fold} complete. Warm hits {reused}", flush=True)


def collect(geometry, rows):
    scores = {branch: {} for branch in BRANCHES}
    summary = {}
    for fold in FOLDS:
        prior = load_pickle(score_path(fold))
        assert prior["signature"] == signature(fold)
        requests = requests_for(geometry, fold, rows)
        assert prior["requested"] == len(requests)
        for branch in BRANCHES:
            values = prior["scores"][branch]
            assert set(values) == set(requests) and not set(values).intersection(scores[branch])
            valid_probabilities(values.values())
            scores[branch].update(values)
        summary[fold] = {key: value for key, value in prior.items() if key != "scores"}
    return scores, summary
