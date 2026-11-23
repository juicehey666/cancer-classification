#!/usr/bin/env python3
"""
Build fixed, leak-free 5-fold grouped split for ISICDM 2026 Challenge 2 (Dataset A, N=637).

Grouping rules (verified by RGB pixel hash + inner-FOV similarity + visual review):
  - 4 exact RGB duplicate groups (9 imgs):
      benign (100/101/102), malignant (53/54), malignant (71/72), malignant (98/111)
  - 5 identical-FOV near-duplicate groups (10 imgs, inner_cos >= 0.9996):
      benign (304/305), benign (350/418), benign (351/417), benign (352/423), benign (222/563)
  - 2 suspected homologous lesion groups (4 imgs, inner_cos >= 0.90, visually confirmed):
      malignant (128/129) [same malignant lesion without/with calipers],
      benign (91/92) [same benign lesion adjacent views]

Stratification priorities:
  1. 100% group isolation (hard constraint)
  2. Exact malignant count balance across 5 folds (28, 28, 28, 27, 27)
  3. Exact benign count balance across 5 folds (100, 100, 100, 100, 99)
  4. Balanced (cls, coarse_res_bucket) counts across 5 folds
"""

import csv
import os
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

DATA_ROOT = "/home/stu1/research/isicdm/datasetA_train"
IMG_DIR = os.path.join(DATA_ROOT, "images")
LBL_DIR = os.path.join(DATA_ROOT, "labels")
OUT_CSV = "/home/stu1/research/isicdm/splits/splits_5fold.csv"
OUT_MD = "/home/stu1/research/isicdm/splits/splits_summary.md"

VERIFIED_GROUPS = [
    ("exact_rgb", ["benign (100).Jpg", "benign (101).Jpg", "benign (102).Jpg"]),
    ("exact_rgb", ["malignant (53).Jpg", "malignant (54).Jpg"]),
    ("exact_rgb", ["malignant (71).Jpg", "malignant (72).Jpg"]),
    ("exact_rgb", ["malignant (98).Jpg", "malignant (111).Jpg"]),
    ("near_dup_identical_fov", ["benign (304).Jpg", "benign (305).Jpg"]),
    ("near_dup_identical_fov", ["benign (350).Jpg", "benign (418).Jpg"]),
    ("near_dup_identical_fov", ["benign (351).Jpg", "benign (417).Jpg"]),
    ("near_dup_identical_fov", ["benign (352).Jpg", "benign (423).Jpg"]),
    ("near_dup_identical_fov", ["benign (222).Jpg", "benign (563).Jpg"]),
    ("suspected_homologous", ["malignant (128).Jpg", "malignant (129).Jpg"]),
    ("suspected_homologous", ["benign (91).Jpg", "benign (92).Jpg"]),
]

MAJOR_RES = {"768x576", "1552x873", "1024x768", "1260x910"}
NUM_FOLDS = 5
SEED = 42


def main():
    files = sorted(os.listdir(IMG_DIR))
    assert len(files) == 637, f"Expected 637 images, found {len(files)}"

    # Map verified groups
    file_to_group = {}
    file_to_duptype = {}
    for g_idx, (dtype, members) in enumerate(VERIFIED_GROUPS):
        gid = f"G{g_idx:03d}"
        for m in members:
            assert m in files, f"Missing expected file {m}"
            assert m not in file_to_group, f"Duplicate group entry {m}"
            file_to_group[m] = gid
            file_to_duptype[m] = dtype

    next_gid = len(VERIFIED_GROUPS)
    records = []
    for fn in files:
        stem = os.path.splitext(fn)[0]
        with Image.open(os.path.join(IMG_DIR, fn)) as im:
            w, h = im.size
        with open(os.path.join(LBL_DIR, stem + ".txt"), "r") as f:
            lines = [l.strip() for l in f if l.strip()]
        assert len(lines) == 1, f"{fn} has {len(lines)} boxes"
        parts = lines[0].split()
        cls = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])
        pixel_ar = (bw * w) / (bh * h)
        norm_area = bw * bh
        res_str = f"{w}x{h}"
        res_bucket = res_str if res_str in MAJOR_RES else "other_res"

        if fn not in file_to_group:
            gid = f"G{next_gid:03d}"
            next_gid += 1
            dtype = "singleton"
        else:
            gid = file_to_group[fn]
            dtype = file_to_duptype[fn]

        records.append({
            "filename": fn,
            "cls": cls,
            "width": w,
            "height": h,
            "res_str": res_str,
            "res_bucket": res_bucket,
            "pixel_ar": round(pixel_ar, 5),
            "norm_area": round(norm_area, 6),
            "group_id": gid,
            "dup_type": dtype,
        })

    # Aggregate into group objects
    groups_map = defaultdict(list)
    for r in records:
        groups_map[r["group_id"]].append(r)

    group_list = []
    for gid, items in sorted(groups_map.items()):
        cls_set = {x["cls"] for x in items}
        assert len(cls_set) == 1, f"Mixed classes in group {gid}: {cls_set}"
        res_set = {x["res_bucket"] for x in items}
        assert len(res_set) == 1, f"Mixed res_buckets in group {gid}: {res_set}"
        group_list.append({
            "group_id": gid,
            "cls": items[0]["cls"],
            "res_bucket": items[0]["res_bucket"],
            "size": len(items),
            "items": items,
        })

    # Compute exact targets per fold
    tot_cls = Counter(r["cls"] for r in records)
    tot_cell = Counter((r["cls"], r["res_bucket"]) for r in records)

    # Sort groups deterministically: larger groups first, malignant first, then shuffled deterministically
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(group_list))
    for i, p in enumerate(perm):
        group_list[i]["rand_key"] = int(p)

    group_list.sort(key=lambda g: (-g["size"], -g["cls"], g["res_bucket"], g["rand_key"]))

    # Greedy assignment minimizing imbalance cost across (malignant, benign, (cls, res_bucket))
    fold_cls = [Counter() for _ in range(NUM_FOLDS)]
    fold_cell = [Counter() for _ in range(NUM_FOLDS)]
    fold_groups = [[] for _ in range(NUM_FOLDS)]

    for g in group_list:
        c = g["cls"]
        rb = g["res_bucket"]
        sz = g["size"]
        best_f = None
        best_score = None
        for f in range(NUM_FOLDS):
            # Target counts per fold
            t_cls = tot_cls[c] / NUM_FOLDS
            t_cell = tot_cell[(c, rb)] / NUM_FOLDS
            t_tot = len(records) / NUM_FOLDS

            old_c = fold_cls[f][c]
            old_cell = fold_cell[f][(c, rb)]
            old_tot = fold_cls[f][0] + fold_cls[f][1]
            new_c = old_c + sz
            new_cell = old_cell + sz
            new_tot = old_tot + sz

            # Marginal change in total sum-of-squares imbalance across all 5 folds
            d_c = (new_c - t_cls) ** 2 - (old_c - t_cls) ** 2
            d_cell = (new_cell - t_cell) ** 2 - (old_cell - t_cell) ** 2
            d_tot = (new_tot - t_tot) ** 2 - (old_tot - t_tot) ** 2

            w_c = 1000.0 if c == 1 else 200.0
            score = w_c * d_c + 50.0 * d_cell + 10.0 * d_tot + 0.01 * f
            if best_score is None or score < best_score:
                best_score = score
                best_f = f

        fold_cls[best_f][c] += sz
        fold_cell[best_f][(c, rb)] += sz
        fold_groups[best_f].append(g)

    # Assign fold IDs back to records
    gid_to_fold = {}
    for f, glist in enumerate(fold_groups):
        for g in glist:
            gid_to_fold[g["group_id"]] = f

    for r in records:
        r["fold"] = gid_to_fold[r["group_id"]]

    # Strict leak-free assertions
    for gid, items in groups_map.items():
        folds_seen = {x["fold"] for x in items}
        assert len(folds_seen) == 1, f"LEAKAGE DETECTED in {gid}: {folds_seen}"

    # Write CSV
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    fieldnames = ["filename", "cls", "width", "height", "res_bucket", "pixel_ar", "norm_area", "group_id", "dup_type", "fold"]
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in fieldnames})

    # Build summary markdown
    buckets = ["768x576", "1552x873", "1024x768", "1260x910", "other_res"]
    md_lines = [
        "# Dataset A 5-Fold 分组划分核查表（`splits_5fold.csv`）",
        "",
        "- **总样本数**：637（良性 499，恶性 138）",
        f"- **总独立组数**：{len(groups_map)}（含 11 组重复/疑似同源图像，共 23 张，全部强制隔离在同一折内）",
        "- **分组验证口径**：按重复或疑似同源图像分组验证（缺少患者 ID，患者级独立性仍待确认）",
        "- **稀有分辨率合并**：`640x480` (15)、`1280x876` (11)、`1618x1216` (9)、`1200x932` (4)、`1264x880` (4) 共 43 张合并为 `other_res` 桶",
        "",
        "## 1. 各折样本与分辨率桶分布",
        "",
        "| Fold | 总数 | 良性(0) | 恶性(1) | 恶性占比 | 组数 | 768×576 (B/M) | 1552×873 (B/M) | 1024×768 (B/M) | 1260×910 (B/M) | other_res (B/M) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for f in range(NUM_FOLDS):
        tot_f = fold_cls[f][0] + fold_cls[f][1]
        b_f, m_f = fold_cls[f][0], fold_cls[f][1]
        ng_f = len(fold_groups[f])
        b_strs = [f"{fold_cell[f][(0, rb)]}/{fold_cell[f][(1, rb)]}" for rb in buckets]
        md_lines.append(
            f"| Fold {f} | {tot_f} | {b_f} | **{m_f}** | {100*m_f/tot_f:.1f}% | {ng_f} | " + " | ".join(b_strs) + " |"
        )

    md_lines += [
        "",
        "## 2. 已隔离的 11 组重复 / 疑似同源图像明细",
        "",
        "| Group ID | 类型 | 类别 | 分配折 | 图像列表 |",
        "| :---: | :--- | :---: | :---: | :--- |",
    ]
    for g_idx, (dtype, members) in enumerate(VERIFIED_GROUPS):
        gid = f"G{g_idx:03d}"
        c = groups_map[gid][0]["cls"]
        fl = gid_to_fold[gid]
        md_lines.append(f"| `{gid}` | `{dtype}` | {'恶性(1)' if c == 1 else '良性(0)'} | Fold {fl} | {', '.join(members)} |")

    with open(OUT_MD, "w") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n".join(md_lines))
    print(f"\nSaved {OUT_CSV} and {OUT_MD} successfully.")


if __name__ == "__main__":
    main()
