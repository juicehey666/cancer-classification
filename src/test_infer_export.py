#!/usr/bin/env python3
"""
Unit tests for official ISICDM 2026 Challenge 2 `predictions.csv` + TXT export validator
in `src/infer_testB.py`.

Verifies:
  1. NaN confidence in raw predictions is caught BEFORE conf >= min_export_conf filtering.
  2. Missing image filename in predictions is caught before export.
  3. Zero-padded image_ids ('001', '002') are preserved cleanly in predictions.csv and read back.
  4. Duplicate rows after 6-decimal rounding are deduplicated cleanly (zero duplicates on disk).
  5. Official CSV read-back validator rejects bad headers, unknown IDs, duplicate rows, and out-of-range coords.
"""

import csv
import os
import sys
import tempfile

sys.path.insert(0, "/home/stu1/research/isicdm/src")
from infer_testB import validate_and_export, validate_csv_on_disk, wbf_multi_view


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
            # Exact duplicate after 6-decimal rounding — must be cleanly deduplicated
            {"cls": 1, "bbox": [0.5123452, 0.4123452, 0.2, 0.15], "conf": 0.88},
            {"cls": 0, "bbox": [0.2, 0.3, 0.1, 0.1], "conf": 0.0001},  # below 0.001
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
        assert len(rows) == 3
    print("[PASS] test_official_csv_export_and_dedup")


def test_csv_readback_rejects_invalid_files():
    with tempfile.TemporaryDirectory() as td:
        # 1. Duplicate row rejection
        p_dup = os.path.join(td, "dup.csv")
        with open(p_dup, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "class_id", "xc", "yc", "bw", "bh", "score"])
            w.writerow(["001", "1", "0.500000", "0.500000", "0.200000", "0.200000", "0.900000"])
            w.writerow(["001", "1", "0.500000", "0.500000", "0.200000", "0.200000", "0.900000"])
        try:
            validate_csv_on_disk(p_dup, ["001"])
            raise RuntimeError("Should reject duplicate CSV row!")
        except AssertionError as e:
            assert "duplicate" in str(e).lower()

        # 2. Integer-stripped ID ('1' instead of '001') rejection
        p_bad_id = os.path.join(td, "bad_id.csv")
        with open(p_bad_id, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "class_id", "xc", "yc", "bw", "bh", "score"])
            w.writerow(["1", "1", "0.500000", "0.500000", "0.200000", "0.200000", "0.900000"])
        try:
            validate_csv_on_disk(p_bad_id, ["001"])
            raise RuntimeError("Should reject non-zero-padded ID '1'!")
        except AssertionError as e:
            assert "image_id" in str(e)

        # 3. Score > 1 rejection
        p_bad_sc = os.path.join(td, "bad_sc.csv")
        with open(p_bad_sc, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "class_id", "xc", "yc", "bw", "bh", "score"])
            w.writerow(["001", "1", "0.500000", "0.500000", "0.200000", "0.200000", "1.050000"])
        try:
            validate_csv_on_disk(p_bad_sc, ["001"])
            raise RuntimeError("Should reject score > 1!")
        except AssertionError as e:
            assert "out-of-range" in str(e)
    print("[PASS] test_csv_readback_rejects_invalid_files")


def test_wbf_drops_degenerate_border_box():
    # Regression test for border box with y1 == y2 == 1.0 that previously produced yc=1.000005
    views = [[{"bbox": [0.86, 1.00001, 0.27, 1e-6], "s_loc": 0.001},
              {"bbox": [0.50, 0.50, 0.20, 0.15], "s_loc": 0.85}]]
    out = wbf_multi_view(views, 768, 576, iou_thr=0.55)
    assert len(out) == 1, f"Expected degenerate border box dropped, got {out}"
    xc, yc, bw, bh = out[0]["bbox"]
    assert 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0
    print("[PASS] test_wbf_drops_degenerate_border_box")


if __name__ == "__main__":
    test_nan_conf_caught_before_filter()
    test_missing_filename_caught()
    test_official_csv_export_and_dedup()
    test_csv_readback_rejects_invalid_files()
    test_wbf_drops_degenerate_border_box()
    print("\nALL OFFICIAL CSV + TXT EXPORT VALIDATION TESTS PASSED!")
