#!/usr/bin/env python3
"""Generate Ultralytics YOLO fold split txt files and data.yaml for all 5 folds."""

import csv
import os

SPLITS_CSV = "/home/stu1/research/isicdm/splits/splits_5fold.csv"
IMG_DIR = "/home/stu1/research/isicdm/datasetA_train/images"
LBL_DIR = "/home/stu1/research/isicdm/datasetA_train/labels"
OUT_ROOT = "/home/stu1/research/isicdm/outputs/yolo_folds"


def main():
    rows = []
    with open(SPLITS_CSV, "r") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    for fold in range(5):
        fdir = os.path.join(OUT_ROOT, f"fold_{fold}")
        os.makedirs(fdir, exist_ok=True)
        tr_paths, va_paths = [], []
        for r in rows:
            fn = r["filename"]
            img_p = os.path.join(IMG_DIR, fn)
            lbl_p = os.path.join(LBL_DIR, os.path.splitext(fn)[0] + ".txt")
            assert os.path.isfile(img_p), f"Missing {img_p}"
            assert os.path.isfile(lbl_p), f"Missing {lbl_p}"
            if int(r["fold"]) == fold:
                va_paths.append(img_p)
            else:
                tr_paths.append(img_p)

        tr_txt = os.path.join(fdir, "train.txt")
        va_txt = os.path.join(fdir, "val.txt")
        yaml_p = os.path.join(fdir, "data.yaml")

        with open(tr_txt, "w") as f:
            f.write("\n".join(tr_paths) + "\n")
        with open(va_txt, "w") as f:
            f.write("\n".join(va_paths) + "\n")
        with open(yaml_p, "w") as f:
            f.write(
                f"train: {tr_txt}\n"
                f"val: {va_txt}\n"
                f"nc: 2\n"
                f"names:\n"
                f"  0: benign\n"
                f"  1: malignant\n"
            )
        print(f"Fold {fold}: train={len(tr_paths)}, val={len(va_paths)} -> {yaml_p}")


if __name__ == "__main__":
    main()
