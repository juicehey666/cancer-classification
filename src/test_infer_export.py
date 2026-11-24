#!/usr/bin/env python3
"""Unit tests for infer_testB.py validate_and_export (pre-filter NaN catch, missing key catch, disk read-back)."""

import math
import sys
import tempfile

sys.path.insert(0, "/home/stu1/research/isicdm/src")
from infer_testB import validate_and_export


def test_nan_conf_caught_before_filter():
    img_meta = {"a.Jpg": {"w": 768, "h": 576}}
    preds = {"a.Jpg": [{"cls": 1, "bbox": [0.5, 0.5, 0.2, 0.2], "conf": float("nan")}]}
    with tempfile.TemporaryDirectory() as td:
        try:
            validate_and_export(preds, img_meta, td, min_export_conf=0.001, write_conf=True)
            raise RuntimeError("Expected AssertionError on NaN conf, but validation passed!")
        except AssertionError as e:
            assert "NaN/Inf" in str(e), f"Unexpected error: {e}"
            print("[PASS] NaN conf caught before filtering:", e)


def test_missing_filename_caught():
    img_meta = {"a.Jpg": {"w": 768, "h": 576}, "b.Jpg": {"w": 768, "h": 576}}
    preds = {"a.Jpg": [{"cls": 0, "bbox": [0.5, 0.5, 0.2, 0.2], "conf": 0.9}]}
    with tempfile.TemporaryDirectory() as td:
        try:
            validate_and_export(preds, img_meta, td, min_export_conf=0.001, write_conf=True)
            raise RuntimeError("Expected AssertionError on missing filename!")
        except AssertionError as e:
            assert "Missing predictions" in str(e), f"Unexpected error: {e}"
            print("[PASS] Missing filename caught:", e)


def test_valid_write_and_readback():
    img_meta = {"a.Jpg": {"w": 768, "h": 576}, "b.Jpg": {"w": 768, "h": 576}}
    preds = {
        "a.Jpg": [
            {"cls": 1, "bbox": [0.5, 0.4, 0.2, 0.15], "conf": 0.85},
            {"cls": 0, "bbox": [0.3, 0.3, 0.1, 0.1], "conf": 0.0001},  # below min_export_conf
        ],
        "b.Jpg": [{"cls": 0, "bbox": [0.45, 0.45, 0.18, 0.12], "conf": 0.92}],
    }
    with tempfile.TemporaryDirectory() as td:
        validate_and_export(preds, img_meta, td, min_export_conf=0.001, write_conf=True)
        validate_and_export(preds, img_meta, td, min_export_conf=0.001, write_conf=False)
        print("[PASS] Valid export & disk read-back passed (6-col & 5-col)!")


if __name__ == "__main__":
    test_nan_conf_caught_before_filter()
    test_missing_filename_caught()
    test_valid_write_and_readback()
    print("ALL EXPORT VALIDATION TESTS PASSED!")
