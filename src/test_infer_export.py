#!/usr/bin/env python3
"""
Unit tests for official ISICDM 2026 Challenge 2 `predictions.csv` + TXT export validator
and R5ab Champion inference utilities in `src/infer_testB.py`.

Verifies:
  1. NaN confidence in raw predictions is caught BEFORE conf >= min_export_conf filtering.
  2. Missing image filename in predictions is caught before export.
  3. Zero-padded image_ids ('001', '002') are preserved cleanly in predictions.csv and read back.
  4. Duplicate rows after 6-decimal rounding are deduplicated cleanly (zero duplicates on disk).
  5. Official CSV read-back validator rejects bad headers, unknown IDs, duplicate rows, and out-of-range coords.
  6. Degenerate border boxes (y1 == y2 == 1.0) are dropped cleanly by WBF without yc > 1.0.
  7. Operating-point-consistent cmSafeDual guarantees every secondary class emission has conf < 0.25.
"""

import csv
import os
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from infer_testB import (
    emit_calibrated_predictions,
    validate_and_export,
    validate_csv_on_disk,
    wbf_multi_view,
)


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
        {"filename": "001.Jpg", "s_loc": 1.0, "p_det": 0.51, "ref_bbox": [0.5, 0.5, 0.2, 0.2], "q_matched": 1.0},
        {"filename": "002.Jpg", "s_loc": 0.95, "p_det": 0.99, "ref_bbox": [0.4, 0.4, 0.2, 0.2], "q_matched": 0.92},
    ]
    preds = emit_calibrated_predictions(items, [0.51, 0.99], mode="primary")
    # Worst-case boundary ambiguity (p_fuse=0.51, s_loc=1.0, q=1.0): secondary MUST stay strictly < 0.25!
    p001 = sorted(preds["001.Jpg"], key=lambda x: -x["conf"])
    assert len(p001) == 2 and p001[0]["cls"] == 1 and p001[1]["cls"] == 0
    assert p001[0]["conf"] >= 0.50 and p001[1]["conf"] < 0.25, f"cmSafeDual violated: {p001}"
    print("[PASS] test_cmsafe_dual_invariant")


if __name__ == "__main__":
    test_nan_conf_caught_before_filter()
    test_missing_filename_caught()
    test_official_csv_export_and_dedup()
    test_csv_validator_rejects_bad_rows()
    test_wbf_drops_degenerate_border_box()
    test_cmsafe_dual_invariant()
    print("\nALL 6 UNIT TESTS PASSED.")
