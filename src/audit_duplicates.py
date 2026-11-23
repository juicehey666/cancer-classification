#!/usr/bin/env python3
"""Audit exact RGB duplicates and inner-FOV near-duplicates in datasetA_train."""

import csv
import hashlib
import os
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

DATA_ROOT = "/home/stu1/research/isicdm/datasetA_train"
IMG_DIR = os.path.join(DATA_ROOT, "images")
LBL_DIR = os.path.join(DATA_ROOT, "labels")
OUT_CSV = "/home/stu1/research/isicdm/splits/duplicate_audit.csv"
OUT_SHEET = "/home/stu1/research/isicdm/outputs/near_dup_review.jpg"


def box_iou_norm(b1, b2):
    # b = (xc, yc, w, h)
    x1a, y1a, x2a, y2a = b1[0] - b1[2] / 2, b1[1] - b1[3] / 2, b1[0] + b1[2] / 2, b1[1] + b1[3] / 2
    x1b, y1b, x2b, y2b = b2[0] - b2[2] / 2, b2[1] - b2[3] / 2, b2[0] + b2[2] / 2, b2[1] + b2[3] / 2
    ix1, iy1 = max(x1a, x1b), max(y1a, y1b)
    ix2, iy2 = min(x2a, x2b), min(y2a, y2b)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, x2a - x1a) * max(0.0, y2a - y1a)
    area_b = max(0.0, x2b - x1b) * max(0.0, y2b - y1b)
    return inter / (area_a + area_b - inter + 1e-12)


def main():
    files = sorted(os.listdir(IMG_DIR))
    n = len(files)
    print(f"Auditing {n} images from {IMG_DIR}...")

    records = []
    inner_vecs = []
    inner_grays = []
    rgb_hashes = defaultdict(list)

    for idx, fn in enumerate(files):
        stem = os.path.splitext(fn)[0]
        im = Image.open(os.path.join(IMG_DIR, fn)).convert("RGB")
        w, h = im.size
        arr = np.array(im)
        md5 = hashlib.md5(arr.tobytes()).hexdigest()
        rgb_hashes[md5].append(idx)

        with open(os.path.join(LBL_DIR, stem + ".txt"), "r") as f:
            line = [l.strip() for l in f if l.strip()][0]
        parts = line.split()
        cls = int(parts[0])
        bbox = tuple(map(float, parts[1:5]))

        # Central ultrasound scan crop excluding top anonymization bar & side UI borders
        x1, x2 = int(round(0.15 * w)), int(round(0.85 * w))
        y1, y2 = int(round(0.15 * h)), int(round(0.85 * h))
        inner_im = im.crop((x1, y1, x2, y2)).convert("L").resize((64, 64), Image.BILINEAR)
        g = np.array(inner_im, dtype=np.float32)
        inner_grays.append(g)

        v = g.flatten()
        v = v - v.mean()
        v = v / (np.linalg.norm(v) + 1e-8)
        inner_vecs.append(v)

        records.append({
            "idx": idx,
            "filename": fn,
            "cls": cls,
            "w": w,
            "h": h,
            "md5": md5,
            "bbox": bbox,
        })

    # Exact RGB duplicates
    exact_groups = [sorted(v) for v in rgb_hashes.values() if len(v) > 1]
    print(f"\n=== Exact RGB Pixel-Hash Duplicate Groups: {len(exact_groups)} ({sum(len(g) for g in exact_groups)} imgs) ===")
    for g in exact_groups:
        print(" ", [(records[i]["filename"], records[i]["cls"], f"{records[i]['w']}x{records[i]['h']}") for i in g])

    # Pairwise inner-FOV cosine similarity
    V = np.stack(inner_vecs)  # (N, 4096)
    sim_mat = V @ V.T

    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            cos_sim = float(sim_mat[i, j])
            same_md5 = records[i]["md5"] == records[j]["md5"]
            if same_md5 or cos_sim >= 0.88:
                mad = float(np.mean(np.abs(inner_grays[i] - inner_grays[j])))
                biou = box_iou_norm(records[i]["bbox"], records[j]["bbox"])
                if same_md5 or cos_sim >= 0.90 or mad <= 10.0:
                    pairs.append({
                        "img1": records[i]["filename"],
                        "img2": records[j]["filename"],
                        "cls1": records[i]["cls"],
                        "cls2": records[j]["cls"],
                        "size1": f"{records[i]['w']}x{records[i]['h']}",
                        "size2": f"{records[j]['w']}x{records[j]['h']}",
                        "exact_rgb": int(same_md5),
                        "inner_cos": round(cos_sim, 5),
                        "inner_mad": round(mad, 3),
                        "box_iou": round(biou, 4),
                    })

    pairs.sort(key=lambda x: (-x["exact_rgb"], -x["inner_cos"], x["inner_mad"]))
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["img1", "img2", "cls1", "cls2", "size1", "size2", "exact_rgb", "inner_cos", "inner_mad", "box_iou"],
        )
        writer.writeheader()
        writer.writerows(pairs)

    print(f"\nSaved {len(pairs)} candidate pairs to {OUT_CSV}")
    print("\n=== Top 35 Candidate Duplicate / Near-Duplicate Pairs ===")
    for k, p in enumerate(pairs[:35]):
        print(
            f"{k+1:2d}. {p['img1']:20s} <-> {p['img2']:20s} | "
            f"cls={p['cls1']},{p['cls2']} | {p['size1']:9s}/{p['size2']:9s} | "
            f"exact={p['exact_rgb']} | cos={p['inner_cos']:.4f} | mad={p['inner_mad']:6.2f} | biou={p['box_iou']:.3f}"
        )

    # Render visual contact sheet for top non-exact pairs (up to 24 pairs) for manual inspection
    non_exact = [p for p in pairs if p["exact_rgb"] == 0][:24]
    if non_exact:
        tw, th = 280, 210
        cols = 2  # 2 pairs per row -> 4 thumbnails wide
        rows = (len(non_exact) + cols - 1) // cols
        header_h = 26
        cell_w = tw * 2 + 12
        cell_h = th + header_h + 8
        sheet = Image.new("RGB", (cols * cell_w + 12, rows * cell_h + 12), (25, 25, 25))
        draw = ImageDraw.Draw(sheet)

        for idx_p, p in enumerate(non_exact):
            r = idx_p // cols
            c = idx_p % cols
            ox = 6 + c * cell_w
            oy = 6 + r * cell_h
            title = f"#{idx_p+1} {p['img1']} vs {p['img2']} | cos={p['inner_cos']:.3f} mad={p['inner_mad']:.1f} biou={p['box_iou']:.2f}"
            draw.text((ox + 4, oy + 4), title, fill=(255, 230, 120))
            im1 = Image.open(os.path.join(IMG_DIR, p["img1"])).convert("RGB").resize((tw, th), Image.BILINEAR)
            im2 = Image.open(os.path.join(IMG_DIR, p["img2"])).convert("RGB").resize((tw, th), Image.BILINEAR)
            sheet.paste(im1, (ox, oy + header_h))
            sheet.paste(im2, (ox + tw + 4, oy + header_h))

        os.makedirs(os.path.dirname(OUT_SHEET), exist_ok=True)
        sheet.save(OUT_SHEET, quality=88)
        print(f"\nSaved visual review contact sheet ({len(non_exact)} non-exact pairs) to {OUT_SHEET}")


if __name__ == "__main__":
    main()
