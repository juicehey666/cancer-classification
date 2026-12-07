#!/usr/bin/env python3
"""R6 export and geometry unit tests plus opt-in Dataset A integration checks."""

import argparse
import csv
import json
import os
import pickle
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from infer_testB import (
    DETECTOR_STREAMS,
    FOLD_MEDIAN_RESIDUAL_PX,
    MEAN_MEDIAN_RESIDUAL_PX,
    dedup_voted_candidates,
    describe_streams,
    emit_calibrated_predictions,
    fuse_stage1_candidates,
    match_views,
    vote,
    validate_and_export,
    validate_csv_on_disk,
    wbf_multi_view,
)
from dfine_infer import VIEWS, cast_state_dict_float32, deduplicate, infer_view, load_dfine
from export_r6_submission_weights import fp16_state_dict
from stage2_anat4zone import load_anatomical_classifier, predict_anat4zone


def test_nan_conf_caught_before_filter():
    img_meta = {"001.Jpg": {"w": 768, "h": 576}}
    preds = {"001.Jpg": [{"cls": 1, "bbox": [0.5, 0.5, 0.2, 0.2], "conf": float("nan")}]}
    with tempfile.TemporaryDirectory() as td:
        try:
            validate_and_export(preds, img_meta, td)
            raise RuntimeError("Expected AssertionError for NaN conf, but export succeeded!")
        except AssertionError as e:
            assert "NaN/Inf" in str(e), f"Unexpected error message: {e}"
    print("[PASS] test_nan_conf_caught_before_filter")


def test_missing_filename_caught():
    img_meta = {"001.Jpg": {"w": 768, "h": 576}, "002.Jpg": {"w": 768, "h": 576}}
    preds = {"001.Jpg": [{"cls": 0, "bbox": [0.5, 0.5, 0.2, 0.2], "conf": 0.9}]}
    with tempfile.TemporaryDirectory() as td:
        try:
            validate_and_export(preds, img_meta, td)
            raise RuntimeError("Expected AssertionError for missing filename!")
        except AssertionError as e:
            assert "Missing predictions" in str(e), f"Unexpected error message: {e}"
    print("[PASS] test_missing_filename_caught")


def test_official_csv_export_and_dedup():
    img_meta = {"001.Jpg": {"w": 768, "h": 576}, "002.Jpg": {"w": 1024, "h": 768}}
    preds = {
        "001.Jpg": [
            {"cls": 1, "bbox": [0.5123451, 0.4123451, 0.2, 0.15], "conf": 0.88},
            {"cls": 1, "bbox": [0.5123452, 0.4123452, 0.2, 0.15], "conf": 0.88},
            {"cls": 0, "bbox": [0.2, 0.3, 0.1, 0.1], "conf": 0.0001},
        ],
        "002.Jpg": [{"cls": 0, "bbox": [0.4, 0.6, 0.3, 0.2], "conf": 0.72}],
    }
    with tempfile.TemporaryDirectory() as td:
        summary = validate_and_export(preds, img_meta, td, min_export_conf=0.001, write_conf=True)
        assert summary["total_rows_exported"] == 2, f"Expected 2 deduped rows, got {summary}"
        csv_path = os.path.join(td, "predictions.csv")
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["image_id", "class_id", "xc", "yc", "bw", "bh", "score"]
        assert rows[1][0] == "001" and rows[2][0] == "002", f"Zero-padding lost: {rows}"
    print("[PASS] test_official_csv_export_and_dedup")


def test_csv_validator_rejects_bad_rows():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "predictions.csv")
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["image_id", "class_id", "xc", "yc", "bw", "bh", "score"])
            w.writerow(["999", "0", "0.5", "0.5", "0.2", "0.2", "0.8"])
        try:
            validate_csv_on_disk(p, ["001", "002"])
            raise RuntimeError("Validator failed to reject unknown image_id 999")
        except AssertionError as e:
            assert "unknown/malformed image_id" in str(e)

        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["image_id", "class_id", "xc", "yc", "bw", "bh", "score"])
            w.writerow(["001", "0", "0.5", "0.5", "0.2", "0.2", "0.8"])
            w.writerow(["001", "0", "0.5", "0.5", "0.2", "0.2", "0.8"])
        try:
            validate_csv_on_disk(p, ["001", "002"])
            raise RuntimeError("Validator failed to reject exact duplicate row")
        except AssertionError as e:
            assert "exact duplicate row" in str(e)

        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["image_id", "class_id", "xc", "yc", "bw", "bh", "score"])
            w.writerow(["001", "1", "0.5", "0.5", "0.0", "0.2", "0.8"])
        try:
            validate_csv_on_disk(p, ["001", "002"])
            raise RuntimeError("Validator failed to reject bw == 0")
        except AssertionError as e:
            assert "out-of-range" in str(e)
    print("[PASS] test_csv_validator_rejects_bad_rows")


def test_wbf_drops_degenerate_border_box():
    views = [[{"bbox": [0.5, 1.0, 0.2, 0.0], "s_loc": 0.1}], [{"bbox": [0.5, 0.5, 0.2, 0.2], "s_loc": 0.9}]]
    fused = wbf_multi_view(views, 768, 576, iou_thr=0.55)
    assert len(fused) == 1, f"Expected degenerate border box dropped, got {fused}"
    assert all(0.0 <= v <= 1.0 for v in fused[0]["bbox"])
    print("[PASS] test_wbf_drops_degenerate_border_box")


def test_cmsafe_dual_invariant():
    items = [
        {"filename": "001.Jpg", "s_loc": 1.0, "p_det_tri_bag": 0.51, "ref_bbox": [0.5, 0.5, 0.2, 0.2], "q_matched": 1.0},
        {"filename": "002.Jpg", "s_loc": 0.95, "p_det_tri_bag": 0.99, "ref_bbox": [0.4, 0.4, 0.2, 0.2], "q_matched": 0.92},
    ]
    preds = emit_calibrated_predictions(items, [0.51, 0.99], mode="primary")
    # Worst-case boundary ambiguity (p_fuse=0.51, s_loc=1.0, q=1.0): secondary MUST stay strictly < 0.25!
    p001 = sorted(preds["001.Jpg"], key=lambda x: -x["conf"])
    assert len(p001) == 2 and p001[0]["cls"] == 1 and p001[1]["cls"] == 0
    assert p001[0]["conf"] >= 0.50 and p001[1]["conf"] < 0.25, f"cmSafeDual violated: {p001}"
    print("[PASS] test_cmsafe_dual_invariant")


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "outputs" / "submission_weights_r6"
FOLD_MAP = ROOT / "splits" / "splits_5fold.csv"
DATASET_A = ROOT / "datasetA_train" / "images"
CHAMPION = "E5a_4Stream_SepSeeds_SymEpistemic_BiasCalib_lam0.5"


def test_four_stream_epistemic_vote_and_dedup():
    ref = [0.5, 0.5, 0.2, 0.2]
    views = {}
    for i, kind in enumerate(DETECTOR_STREAMS):
        offset = i * 0.005
        best = {"bbox": [0.5 + offset, *ref[1:]], "s_loc": 0.8,
                "fdr_edge_std_image": [0.01] * 4}
        weaker_overlap = {**best, "bbox": [0.55, *ref[1:]], "s_loc": 1.0}
        views[kind, 0] = [[weaker_overlap, best]] * 6
    matches = {key: match_views(ref, bank, 768, 576) for key, bank in views.items()}
    assert all(len(bank) == 6 and bank[0]["s_loc"] == 0.8 for bank in matches.values())
    streams, _ = describe_streams(matches, 768, 576)
    voted, shares = vote(ref, streams, 768, 576)
    np.testing.assert_allclose(voted, [0.5075, *ref[1:]], atol=1e-12, rtol=0)
    np.testing.assert_allclose(list(shares.values()), 0.25, atol=1e-12, rtol=0)

    # Fold disagreement must stay outside the within-checkpoint variance.
    twenty = {
        (kind, fold): [{**bank[0], "bbox": [bank[0]["bbox"][0] + .008 * fold, *ref[1:]]}] * 6
        for (kind, _), bank in matches.items() for fold in range(5)
    }
    streams, _ = describe_streams(twenty, 768, 576)
    assert len(streams) == 20
    np.testing.assert_allclose([stream.tau2 for stream in streams.values()], 0.0, atol=1e-28, rtol=0)
    voted_folds, shares_folds = vote(ref, streams, 768, 576)
    np.testing.assert_allclose(voted_folds, [0.5235, *ref[1:]], atol=1e-12, rtol=0)
    for kind in DETECTOR_STREAMS:
        np.testing.assert_allclose(sum(shares_folds[kind, fold] for fold in range(5)), 0.25,
                                   atol=1e-12, rtol=0)

    lead = {"filename": "001.Jpg", "ref_bbox": voted, "s_loc": 0.9, "q_matched": 0.8}
    collision = {**lead, "ref_bbox": ref, "s_loc": 0.6, "q_matched": 1.0}
    separate = {**lead, "ref_bbox": [0.8, 0.8, 0.1, 0.1], "s_loc": 0.4}
    kept, audit = dedup_voted_candidates([collision, separate, lead], {"001.Jpg": {"w": 768, "h": 576}})
    assert kept == [lead, separate] and audit["removed_candidates"] == 1
    print("[PASS] test_four_stream_epistemic_vote_and_dedup")


def test_q120_bias_and_cluster_max_fusion():
    fn, w, h = "001.Jpg", 400, 200
    ref = [0.5, 0.5, 0.2, 0.2]
    edges = np.array([[160, 80, 240, 120], [162, 81, 242, 121]], dtype=float)
    views, raw = {}, {}
    for i, family in enumerate(DETECTOR_STREAMS):
        for fold in range(5):
            dx = 0.002 * (i + fold)
            box = {"bbox": [ref[0] + dx, *ref[1:]], "s_loc": 0.9, "det_conf": 0.9,
                   "fdr_edge_std_image": [0.01] * 4}
            views[family, fold] = {fn: [[box]] * 6}
            scores = [[0.8, 0.1], [0.3, 0.2]] if i < 2 else [[0.2, 0.3], [0.1, 0.7]]
            raw[family, fold] = {fn: [(edges, np.array(scores))] * 2}
    meta = {fn: {"w": w, "h": h}}
    control, _ = fuse_stage1_candidates([fn], views, raw, meta, None, 0.001)
    calibrated, _ = fuse_stage1_candidates([fn], views, raw, meta, MEAN_MEDIAN_RESIDUAL_PX, 0.001)
    assert len(control) == len(calibrated) == 1
    np.testing.assert_allclose(np.mean(FOLD_MEDIAN_RESIDUAL_PX, axis=0), MEAN_MEDIAN_RESIDUAL_PX, atol=1e-15, rtol=0)

    from dfine_infer import box_to_xyxy
    from eval_det import compute_iou_matrix, xywh_norm_to_xyxy_px
    before, after = [box_to_xyxy(np.asarray(items[0]["ref_bbox"])) for items in (control, calibrated)]
    np.testing.assert_allclose((after - before) * [w, h, w, h],
                               0.5 * np.array(MEAN_MEDIAN_RESIDUAL_PX), atol=1e-12, rtol=0)
    anchor = xywh_norm_to_xyxy_px(calibrated[0]["ref_bbox"], w, h)[None]
    all_ious = [compute_iou_matrix(anchor, xywh_norm_to_xyxy_px(view[0]["bbox"], w, h)[None])[0, 0]
                for bank in views.values() for view in bank[fn]]
    assert len(all_ious) == 120 and min(all_ious) >= 0.55
    np.testing.assert_allclose(calibrated[0]["q_matched"], np.mean(all_ious), atol=1e-15, rtol=0)
    expected = (2 * (0.2 / (1.0 + 1e-8)) + 0.7 / (0.9 + 1e-8)) / 3
    np.testing.assert_allclose(calibrated[0]["p_det_tri_bag"], expected, atol=1e-15, rtol=0)
    print("[PASS] test_q120_bias_and_cluster_max_fusion")


def test_beta075_worst_case_and_single_class():
    probability = 0.5001
    box = {"filename": "001.Jpg", "s_loc": 1.0, "p_det_tri_bag": probability,
           "ref_bbox": [0.5, 0.5, 0.2, 0.2], "q_matched": 1.0}
    dual = emit_calibrated_predictions([box], [probability], mode="primary")[box["filename"]]
    single = emit_calibrated_predictions([box], [probability], mode="primary_1cls")[box["filename"]]
    assert [item["cls"] for item in dual] == [1, 0]
    assert dual[1]["conf"] == 0.249 < 0.25
    np.testing.assert_allclose(dual[0]["conf"], probability ** 0.75, atol=1e-15, rtol=0)
    assert len(single) == 1 and single[0]["cls"] == 1
    np.testing.assert_allclose(single[0]["conf"], probability, atol=1e-15, rtol=0)
    print("[PASS] test_beta075_worst_case_and_single_class")


def test_checkpoint_fp16_overflow_roundtrip():
    source = {"running_var": torch.tensor([1.0, 175213.625, float("inf")]),
              "count": torch.tensor(80, dtype=torch.long)}
    half, overflow = fp16_state_dict(source)
    assert half["running_var"].dtype == torch.float16
    assert torch.equal(half["running_var"], source["running_var"].half())
    restored = cast_state_dict_float32(half, overflow)
    assert all(torch.equal(value, source[key]) for key, value in restored.items())
    print("[PASS] test_checkpoint_fp16_overflow_roundtrip")


def offline_environment():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1" or os.environ.get("HF_HUB_OFFLINE") != "1":
        raise RuntimeError("Run integration checks with CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1.")
    if any(Path(entry).parts[-3:] == ("outputs", "r6_e2", "deps") for entry in sys.path):
        raise RuntimeError("Remove experiment dependencies from PYTHONPATH.")
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    return device


def reject_network(event, args):
    tcp_or_udp = event in {"socket.connect", "socket.sendto"} and args[0].family in (socket.AF_INET, socket.AF_INET6)
    if tcp_or_udp or event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"}:
        raise RuntimeError(f"Network access during offline verification: {event}")


def cached(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def test_offline_fp16_parity():
    """Compare original checkpoints and archived references on the first Fold 0 sample."""
    device = offline_environment()
    sys.addaudithook(reject_network)
    with FOLD_MAP.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["fold"] == "0"][:12]
    paths = [DATASET_A / row["filename"] for row in rows]
    row = rows[0]
    fn, w, h = row["filename"], int(row["width"]), int(row["height"])
    img_meta = {fn: {"w": w, "h": h}}
    print(f"Offline FP16 parity on Dataset A Fold 0 sample {fn}", flush=True)

    caches = {}
    for folder, experiment, cache_name in (
        ("dfinel_s2026", "r6_e2", "cache_views_dfinel_fold_0.pkl"),
        ("dfinel_s20270", "r6_e5a", "cache_views_dfinel_s20270_fold_0.pkl"),
    ):
        experiment_root = ROOT / "outputs" / experiment
        reference = cached(experiment_root / cache_name)
        caches[folder] = reference
        model, weighting = load_dfine(experiment_root / "fold_0_last_ema.pth", device)
        native = [next(infer_view(model, paths, device, weighting, size, flipped))[1:]
                  for size, flipped in VIEWS]
        del model
        archive_diff = 0.0
        scale = np.array([w, h, w, h], np.float32)
        for view_index, original in enumerate(native):
            edges, scores, *_ = original
            dedup = deduplicate(*original, w, h)
            prior = reference["dedup"][fn][view_index] if view_index < 2 else reference["ms_aux"][fn][view_index - 2]
            assert len(dedup) == len(prior), (folder, view_index, len(dedup), len(prior))
            pairs = [(scores.max(axis=1), reference["query_max_scores"][fn][view_index])]
            for current_box, archived_box in zip(dedup, prior, strict=True):
                for field in ("det_cls", "query_index"):
                    assert current_box[field] == archived_box[field], (folder, view_index, field)
                pairs.extend((current_box[field], archived_box[field]) for field in current_box
                             if field not in {"det_cls", "query_index"})
            if view_index < 2:
                prior_edges, prior_scores = reference["raw"][fn][view_index]
                pairs.extend(((edges, prior_edges / scale), (scores, prior_scores)))
            for actual, expected in pairs:
                np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6,
                                           err_msg=f"{folder} archived FP32 view {view_index}")
                archive_diff = max(archive_diff, float(np.max(np.abs(np.asarray(actual) - expected))))

        model, weighting = load_dfine(WEIGHTS / folder / "fold_0_ema.pt", device)
        # Preserve original batching for cache parity. FP16 still executes in FP32.
        exported = [next(infer_view(model, paths, device, weighting, size, flipped))[1:]
                    for size, flipped in VIEWS]
        del model
        differences = []
        for original, compressed in zip(native, exported, strict=True):
            edges, scores, _, _, image_std = original
            # Query indices can shift because encoder top-k depends on the rounded weights.
            before = int(scores.max(axis=1).argmax())
            after = int(compressed[1].max(axis=1).argmax())
            differences.append([float(np.max(np.abs(a[before] - b[after])))
                                for a, b in zip((edges, scores, image_std),
                                                (compressed[0], compressed[1], compressed[4]), strict=True)])
        maxima = np.max(differences, axis=0)
        print(f"  {folder} FP32 archive max normalized diff across 6 views={archive_diff:.8g}, FP16 max top-query "
              f"edge={maxima[0]:.8g}, score={maxima[1]:.8g}, FDR edge SD={maxima[2]:.8g}", flush=True)
        np.testing.assert_array_less(maxima, [0.005, 0.025, 0.003])

    replay_cached_geometry(fn, img_meta, caches)
    geometry = cached(ROOT / "outputs/r6_e5a/geometry_e5a.pkl")
    item = max((item for item in geometry["variants"][CHAMPION] if item["filename"] == fn),
               key=lambda box: box["s_loc"])
    reference = cached(ROOT / "outputs/r6_e5a/s2_e5a_fold_0.pkl")["scores"]
    key = fn, tuple(item["ref_bbox"])
    for branch, folder in (("cnx", "s2_e4v2a_cnx"), ("swin", "s2_e4v2b_swin")):
        # Recreate the original batch size and position because GPU kernels can
        # make different BF16 rounding choices for a singleton forward.
        warm = cached(ROOT / f"outputs/r6_e4v2/{branch}_scores_fold_0.pkl")["scores"]
        rescored = [entry for entry in reference[branch] if entry not in warm]
        index = rescored.index(key)
        start = index // 12 * 12
        batch = [{"filename": name, "ref_bbox": box} for name, box in rescored[start:start + 12]]
        img_cache, img_meta = {}, {}
        for name in {box["filename"] for box in batch}:
            image = cv2.imread(str(DATASET_A / name), cv2.IMREAD_COLOR)
            height, width = image.shape[:2]
            img_cache[name] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            img_meta[name] = {"w": width, "h": height}
        path = ROOT / "outputs" / "r6_e4v2" / f"{branch}_final_fold_0.pt"
        model = load_anatomical_classifier(path, branch, device)
        original = predict_anat4zone(model, branch, batch, img_cache, img_meta, device)[index - start]
        del model
        model = load_anatomical_classifier(WEIGHTS / folder / "fold_0_ema.pt", branch, device)
        exported = predict_anat4zone(model, branch, batch, img_cache, img_meta, device)[index - start]
        del model
        archive_diff = abs(float(original) - reference[branch][key])
        precision_diff = abs(float(original) - float(exported))
        print(f"  {branch} probability FP32-vs-archive={archive_diff:.8g}, FP16-vs-FP32={precision_diff:.8g}",
              flush=True)
        assert archive_diff <= 1e-7 and precision_diff <= 0.01, (branch, original, exported)
    assert not any(name in sys.modules for name in ("tensorboard", "faster_coco_eval", "calflops"))
    print("[PASS] test_offline_fp16_parity")


def replay_cached_geometry(fn, img_meta, caches):
    views, raw = {}, {}
    for family in DETECTOR_STREAMS:
        if family.endswith(":dfinel"):
            cache = caches["dfinel_" + family.split(":")[0]]
        else:
            cache = cached(ROOT / f"outputs/sprint_b_ensemble/cache_views_{family}.pkl")
        bank = cache["dedup"][fn] + cache["ms_aux"][fn]
        floor = 0.0 if family == "yv8m" else 0.025
        views[family, 0] = {fn: [[box for box in view if box["det_conf"] >= floor] for view in bank]}
        raw[family, 0] = {fn: cache["raw"][fn]}
    result, _ = fuse_stage1_candidates([fn], views, raw, img_meta, FOLD_MEDIAN_RESIDUAL_PX[0], 0.001)
    geometry = cached(ROOT / "outputs/r6_e5a/geometry_e5a.pkl")
    expected = [item for item in geometry["variants"][CHAMPION]
                if item["filename"] == fn and item["s_loc"] >= 0.001]
    assert len(result) == len(expected)
    for actual, prior in zip(result, expected, strict=True):
        for field in ("s_loc", "ref_bbox", "p_det_r5ab", "p_dfinel_bag", "p_det_tri_bag"):
            if prior[field] is None:
                assert actual[field] is None
            else:
                np.testing.assert_allclose(actual[field], prior[field], rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual["q_matched"], prior["q_matched_24v"], rtol=0, atol=1e-12)
    print(f"  Cached FP32 seed-to-NMS geometry matched E5-A within 1e-12 ({len(result)} boxes)", flush=True)


def test_dataset_a_smoke(output_dir=None):
    offline_environment()
    launcher = """
import runpy
import socket
import sys
def reject_network(event, args):
    tcp_or_udp = event in {"socket.connect", "socket.sendto"} and args[0].family in (socket.AF_INET, socket.AF_INET6)
    if tcp_or_udp or event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"}:
        raise RuntimeError(f"Network access during CLI smoke test: {event}")
sys.addaudithook(reject_network)
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        (work / "weights").symlink_to(WEIGHTS, target_is_directory=True)
        # The new inference code and the existing R5ab helpers are the source closure.
        from shutil import copytree, copyfile
        (work / "src").mkdir()
        for filename in ("infer_testB.py", "dfine_infer.py", "stage2_anat4zone.py",
                         "export_r6_submission_weights.py", "eval_det.py", "eval_fliplr_tta.py",
                         "eval_prenms_fusion.py", "train_stage2_cls.py", "train_stage2_multitask_refiner.py"):
            copyfile(ROOT / "src" / filename, work / "src" / filename)
        copytree(ROOT / "third_party" / "D-FINE", work / "third_party" / "D-FINE",
                 ignore=lambda _, names: {"__pycache__"} & set(names))
        env = dict(os.environ, PYTHONPATH=str(work / "src"), PYTHONDONTWRITEBYTECODE="1")
        out = work / "predictions" if output_dir is None else output_dir.resolve()
        subprocess.run(
            [sys.executable, "-c", launcher, "src/infer_testB.py", "--test-dir", str(DATASET_A),
             "--out-dir", str(out), "--max-images", "5", "--fold-map-csv", str(FOLD_MAP),
             "--weights-root", "./weights", "--device", "cuda:0", "--save-vis"],
            cwd=work, env=env, check=True,
        )
        result = json.loads((out / "predictions.json").read_text())
        meta = result["meta"]
        assert len(result["predictions"]) == 5
        assert meta["detector_views_per_image"] == 24
        assert meta["export_summary"]["n_images"] == 5
        assert meta["export_summary"]["images_with_pred_all"] == 5
        assert (out / "sanity_grid_20.jpg").is_file()
        assert len(list((out / "labels_txt").glob("*.txt"))) == 5
        expected_hashes = {entry["path"]: entry["sha256"] for entry in json.loads(
            (WEIGHTS / "weights_manifest.json").read_text())["files"]}
        audits = meta["weights_audit"]
        assert len(audits["stage1"]) == len(audits["stage2"]) == 12
        for record in audits["stage1"] + audits["stage2"]:
            relative = Path(record["path"]).relative_to("weights").as_posix()
            assert record["sha256"] == expected_hashes[relative]
    print("[PASS] test_dataset_a_smoke (standalone, network calls blocked)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-parity", action="store_true", help="Run Dataset A Fold 0 CUDA parity")
    parser.add_argument("--smoke", action="store_true", help="Run the five-image standalone Dataset A CLI smoke test")
    parser.add_argument("--smoke-out-dir", type=Path, help="Keep the standalone smoke-test exports in this directory")
    args = parser.parse_args()
    unit_tests = (
        test_nan_conf_caught_before_filter, test_missing_filename_caught, test_official_csv_export_and_dedup,
        test_csv_validator_rejects_bad_rows, test_wbf_drops_degenerate_border_box, test_cmsafe_dual_invariant,
        test_four_stream_epistemic_vote_and_dedup, test_q120_bias_and_cluster_max_fusion,
        test_beta075_worst_case_and_single_class, test_checkpoint_fp16_overflow_roundtrip,
    )
    for test in unit_tests:
        test()
    print(f"\nALL {len(unit_tests)} UNIT TESTS PASSED.", flush=True)
    if args.offline_parity:
        test_offline_fp16_parity()
    if args.smoke:
        test_dataset_a_smoke(args.smoke_out_dir)
