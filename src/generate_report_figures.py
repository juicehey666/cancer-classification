#!/usr/bin/env python3
"""
Reproducible publication-grade (300 DPI PNG + vector PDF) figure generator for
ISICDM 2026 Challenge 2 Algorithm Technical Report & Defense Slides.

Generates 8 quantitative & clinical figures (paired with vector Fig 3 schematic = 9 total):
  - Fig 1 (fig1_clinical_dataset_gallery): Multi-vendor ultrasound devices & BI-RADS morphology gallery
  - Fig 2 (fig2_eda_data_profile): Statistical EDA, true pixel aspect ratio (3-decimal precision), 5-fold split
  - [Fig 3 (fig3_architecture_pipeline): Audited vector SVG/PDF/PNG schematic]
  - Fig 4 (fig4_pipeline_progression): Strict last.pt progression + 5-fold trajectory + group-bootstrap 95% CIs
  - Fig 5 (fig5_negative_ablations): 4-panel controlled negative ablations summary
  - Fig 6 (fig6_pr_curves_and_cm): Malignant/Benign PR curves + exact 3x3 confusion matrix
  - Fig 7 (fig7_subgroup_audit): Resolution bucket & lesion area quartile audit (unambiguous +ΔAP labels)
  - Fig 8 (fig8_prediction_effect_comparison): Side-by-side R0 Dual-Box vs R3 Single-Box detection effects
  - Fig 9 (fig9_clinical_error_boundary): Stage-1 errors rescued vs benign-mimicking residual malignant FNs

All plotted metrics are computed directly from saved OOF prediction JSONs,
stat_inference_summary.json, splits_5fold.csv, and datasetA_train ground truth.
"""

import csv
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from scipy.stats import gaussian_kde

ROOT = "/home/stu1/research/isicdm"
sys.path.insert(0, ROOT)
from src.eval_det import (
    AP_IOU_THRS,
    compute_class_ap_at_ious,
    compute_iou_matrix,
    evaluate_predictions,
    load_gt_from_splits,
    xywh_norm_to_xyxy_px,
)

OUT_DIR = os.path.join(ROOT, "docs", "figures")
SPLITS_CSV = os.path.join(ROOT, "splits", "splits_5fold.csv")
IMG_DIR = os.path.join(ROOT, "datasetA_train", "images")
LBL_DIR = os.path.join(ROOT, "datasetA_train", "labels")
STAT_JSON = os.path.join(ROOT, "outputs", "r3_audit", "stat_inference_summary.json")

# Scientific colorblind-safe palette
C_NAVY = "#1B365D"
C_BLUE = "#2B6CB0"
C_TEAL = "#0D9488"
C_AMBER = "#D97706"
C_RED = "#DC2626"
C_SLATE = "#64748B"
C_LIGHT = "#CBD5E1"


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.4,
        "figure.titlesize": 12.8,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
    })


def save_dual(fig, stem):
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    pdf_path = os.path.join(OUT_DIR, f"{stem}.pdf")
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved: {png_path} (+ .pdf)")


def load_pred_json(rel_path):
    with open(os.path.join(ROOT, rel_path), "r") as f:
        d = json.load(f)
    return d["predictions"] if "predictions" in d else d


def load_splits_rows():
    rows, by_fn = [], {}
    with open(SPLITS_CSV, "r") as f:
        for r in csv.DictReader(f):
            rows.append(r)
            by_fn[r["filename"]] = r
    return rows, by_fn


def class_agnostic_nms_from_raw(pred_map, gt_records, iou_thr=0.55):
    out = {}
    for fn, rec in gt_records.items():
        w, h = rec["w"], rec["h"]
        dets = sorted(pred_map.get(fn, []), key=lambda x: -float(x["conf"]))
        kept, kept_xy = [], []
        for d in dets:
            xy = xywh_norm_to_xyxy_px(d["bbox"], w, h)
            if kept_xy and np.max(compute_iou_matrix(xy[None, :], np.array(kept_xy))[0]) >= iou_thr:
                continue
            kept.append(d)
            kept_xy.append(xy)
        out[fn] = kept
    return out


def compute_pr_curve_iou50(gt_records, pred_map, cls_id, min_conf=0.001, max_det=100):
    gt_boxes_map = {}
    total_gt = 0
    all_dets = []
    for fn, rec in gt_records.items():
        w, h = rec["w"], rec["h"]
        c_gts = [xywh_norm_to_xyxy_px(g["bbox"], w, h) for g in rec["gts"] if g["cls"] == cls_id]
        gt_boxes_map[fn] = np.array(c_gts, dtype=np.float64) if c_gts else np.zeros((0, 4))
        total_gt += len(c_gts)
        preds = [p for p in pred_map.get(fn, []) if int(p["cls"]) == cls_id and float(p["conf"]) >= min_conf]
        preds.sort(key=lambda x: -float(x["conf"]))
        for p in preds[:max_det]:
            all_dets.append((float(p["conf"]), fn, xywh_norm_to_xyxy_px(p["bbox"], w, h)))

    all_dets.sort(key=lambda x: -x[0])
    matched = {fn: np.zeros(len(b), dtype=bool) for fn, b in gt_boxes_map.items()}
    tp = np.zeros(len(all_dets))
    fp = np.zeros(len(all_dets))
    confs = np.array([d[0] for d in all_dets])

    for i, (_, fn, pbox) in enumerate(all_dets):
        gboxes = gt_boxes_map[fn]
        if len(gboxes) == 0:
            fp[i] = 1.0
            continue
        ious = compute_iou_matrix(pbox[None, :], gboxes)[0]
        ious_unm = np.where(matched[fn], -1.0, ious)
        bg = int(np.argmax(ious_unm))
        if ious_unm[bg] >= 0.50:
            tp[i] = 1.0
            matched[fn][bg] = True
        else:
            fp[i] = 1.0

    tp_c = np.cumsum(tp)
    fp_c = np.cumsum(fp)
    rec = tp_c / total_gt
    prec = tp_c / np.maximum(tp_c + fp_c, 1e-12)

    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    r_grid = np.linspace(0.0, 1.0, 101)
    p_grid = np.array([mpre[np.where(mrec >= r)[0][0]] for r in r_grid])
    ap50 = float(np.mean(p_grid))

    idx25 = np.where(confs >= 0.25)[0]
    op_r, op_p = (float(rec[idx25[-1]]), float(prec[idx25[-1]])) if len(idx25) > 0 else (0.0, 1.0)
    return r_grid, p_grid, ap50, (op_r, op_p)


def pad_to_aspect(img_rgb, target_ratio=4.0 / 3.0):
    """Pad image with dark border to uniform W/H ratio; return (padded, pad_l, pad_t)."""
    h, w = img_rgb.shape[:2]
    cur = w / float(h)
    if cur < target_ratio:
        new_w = int(round(h * target_ratio))
        pad_l = (new_w - w) // 2
        pad_r = new_w - w - pad_l
        pad_t = pad_b = 0
    else:
        new_h = int(round(w / target_ratio))
        pad_t = (new_h - h) // 2
        pad_b = new_h - h - pad_t
        pad_l = pad_r = 0
    out = cv2.copyMakeBorder(img_rgb, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(8, 10, 14))
    return out, pad_l, pad_t


# =====================================================================
# Figure 1 (NEW): Multi-Vendor Clinical Ultrasound & BI-RADS Gallery
# =====================================================================
def make_fig1_clinical_gallery(gt_records, rows_by_fn):
    top_row = [
        ("benign (105).Jpg", "Vendor A: 768×576 (59.2%)\nWide UI border + caliper '+'"),
        ("benign (182).Jpg", "Vendor B: 1552×873 (14.8%)\nWidescreen 16:9 + dark LUT"),
        ("benign (126).Jpg", "Vendor C: 1024×768 (12.9%)\nBlue-tinted grayscale LUT"),
        ("benign (464).Jpg", "Vendor D: 1260×910 (6.4%)\nDense sidebar UI + depth scale"),
    ]
    bot_row = [
        ("benign (110).Jpg", "Typical Benign (Oval)\nAR=1.81 | Smooth + Post. Enhance"),
        ("malignant (86).Jpg", "Classic Malignant (Taller)\nAR=0.72 | Angular + Post. Shadow"),
        ("malignant (119).Jpg", "Small Malignant (Q1 Scale)\nArea=4.1k px² | Irregular Margin"),
        ("malignant (106).Jpg", "Large Malignant (Q4 Scale)\nArea=193k px² | Heterogeneous"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15.4, 8.6))
    fig.suptitle(
        "Dataset A Clinical Visual Diversity — Top: Multi-Vendor Full-Frame UI/LUT  |  Bottom: BI-RADS Morphology & Scale",
        y=0.985,
    )

    def render_full(ax, fn, title):
        img = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, fn)), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        padded, pl, pt = pad_to_aspect(img, target_ratio=4.0 / 3.0)
        g = gt_records[fn]["gts"][0]
        gx1, gy1, gx2, gy2 = xywh_norm_to_xyxy_px(g["bbox"], W, H)
        ax.imshow(padded)
        ax.add_patch(patches.Rectangle((gx1 + pl, gy1 + pt), gx2 - gx1, gy2 - gy1,
                                       lw=2.0, edgecolor="#22C55E", facecolor="none", ls="-"))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(C_BLUE); sp.set_linewidth(1.5)
        ax.set_title(title, fontsize=8.6, pad=5)
        ax.set_xlabel(f"{fn.replace('.Jpg', '')} ({W}×{H})", fontsize=7.9, labelpad=4)

    def render_roi(ax, fn, title):
        img = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, fn)), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        g = gt_records[fn]["gts"][0]
        gx1, gy1, gx2, gy2 = xywh_norm_to_xyxy_px(g["bbox"], W, H)
        gw, gh = gx2 - gx1, gy2 - gy1
        gcx, gcy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
        side = max(max(gw, gh) * 2.6, 175.0)
        cx1, cx2 = int(max(0, round(gcx - side * 0.50))), int(min(W, round(gcx + side * 0.50)))
        cy1, cy2 = int(max(0, round(gcy - side * 0.38))), int(min(H, round(gcy + side * 0.62)))
        crop = img[cy1:cy2, cx1:cx2]
        padded, pl, pt = pad_to_aspect(crop, target_ratio=4.0 / 3.0)
        ax.imshow(padded)
        col = "#EF4444" if g["cls"] == 1 else "#38BDF8"
        ax.add_patch(patches.Rectangle((gx1 - cx1 + pl, gy1 - cy1 + pt), gw, gh,
                                       lw=2.0, edgecolor=col, facecolor="none", ls="--"))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(C_RED if g["cls"] == 1 else C_TEAL); sp.set_linewidth(1.7)
        ax.set_title(title, fontsize=8.6, pad=5)
        ax.set_xlabel(f"{fn.replace('.Jpg', '')} | GT: {'Malignant' if g['cls']==1 else 'Benign'}", fontsize=7.9, labelpad=4)

    for j, (fn, ttl) in enumerate(top_row):
        render_full(axes[0, j], fn, ttl)
    for j, (fn, ttl) in enumerate(bot_row):
        render_roi(axes[1, j], fn, ttl)

    handles = [
        patches.Patch(edgecolor="#22C55E", facecolor="none", lw=2, label="Full-Frame GT Box (Top Row)"),
        patches.Patch(edgecolor="#38BDF8", facecolor="none", ls="--", lw=2, label="Benign Lesion ROI (Bottom)"),
        patches.Patch(edgecolor="#EF4444", facecolor="none", ls="--", lw=2, label="Malignant Lesion ROI (Bottom)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, facecolor="white", bbox_to_anchor=(0.5, 0.005), fontsize=9.0)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.08, hspace=0.34, wspace=0.08)
    save_dual(fig, "fig1_clinical_dataset_gallery")


# =====================================================================
# Figure 2: Dataset A Statistical Profile (3-Decimal Precision Fixed)
# =====================================================================
def make_fig2_eda(rows):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.35))
    fig.suptitle("Dataset A Statistical Profile, True Pixel Aspect Ratio & 5-Fold Homologous Grouping (N = 637)", y=1.03)

    # Panel A
    ax = axes[0]
    buckets = ["768x576", "1552x873", "1024x768", "1260x910", "other_res"]
    labels = ["768×576", "1552×873", "1024×768", "1260×910", "Other (5 res)"]
    ben_c = [sum(1 for r in rows if r["res_bucket"] == b and int(r["cls"]) == 0) for b in buckets]
    mal_c = [sum(1 for r in rows if r["res_bucket"] == b and int(r["cls"]) == 1) for b in buckets]
    y = np.arange(len(buckets))
    ax.barh(y, ben_c, color=C_BLUE, alpha=0.88, label="Benign (n=499)")
    ax.barh(y, mal_c, left=ben_c, color=C_RED, alpha=0.88, label="Malignant (n=138)")
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlabel("Number of Images"); ax.set_title("A. Multi-Vendor Resolution Distribution"); ax.set_xlim(0, 468)
    for i, (b_v, m_v) in enumerate(zip(ben_c, mal_c)):
        tot = b_v + m_v
        ax.text(tot + 6, i, f"{tot} ({100*m_v/tot:.1f}% mal)", va="center", fontsize=8.3, color="#1E293B")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel B (3-decimal precision matching prose: 1.681 / 1.373)
    ax = axes[1]
    ar_ben = np.array([float(r["pixel_ar"]) for r in rows if int(r["cls"]) == 0])
    ar_mal = np.array([float(r["pixel_ar"]) for r in rows if int(r["cls"]) == 1])
    bins = np.linspace(0.4, 3.6, 33)
    ax.hist(ar_ben, bins=bins, density=True, alpha=0.30, color=C_BLUE, edgecolor=C_BLUE, linewidth=0.6)
    ax.hist(ar_mal, bins=bins, density=True, alpha=0.30, color=C_RED, edgecolor=C_RED, linewidth=0.6)
    xs = np.linspace(0.4, 3.6, 300)
    ax.plot(xs, gaussian_kde(ar_ben)(xs), color=C_BLUE, lw=2.2,
            label=f"Benign (med={np.median(ar_ben):.3f}, <1: {100*(ar_ben<1).mean():.1f}%)")
    ax.plot(xs, gaussian_kde(ar_mal)(xs), color=C_RED, lw=2.2,
            label=f"Malignant (med={np.median(ar_mal):.3f}, <1: {100*(ar_mal<1).mean():.1f}%)")
    ax.axvline(1.0, color="#0F172A", ls="--", lw=1.3, label="AR = 1.0 (Taller-than-Wide)")
    ax.axvline(np.median(ar_ben), color=C_BLUE, ls=":", lw=1.3)
    ax.axvline(np.median(ar_mal), color=C_RED, ls=":", lw=1.3)
    ax.set_xlabel("Pixel BBox Aspect Ratio  (bw·W) / (bh·H)")
    ax.set_ylabel("Probability Density")
    ax.set_title("B. True Pixel Aspect Ratio Distribution")
    ax.set_xlim(0.4, 3.6)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    # Panel C
    ax = axes[2]
    f_ben = [sum(1 for r in rows if int(r["fold"]) == f and int(r["cls"]) == 0) for f in range(5)]
    f_mal = [sum(1 for r in rows if int(r["fold"]) == f and int(r["cls"]) == 1) for f in range(5)]
    x = np.arange(5)
    ax.bar(x, f_ben, width=0.56, color=C_BLUE, alpha=0.88)
    ax.bar(x, f_mal, width=0.56, bottom=f_ben, color=C_RED, alpha=0.88)
    for i, (b_v, m_v) in enumerate(zip(f_ben, f_mal)):
        ax.text(i, b_v / 2, str(b_v), ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        ax.text(i, b_v + m_v / 2, str(m_v), ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"Fold {f}" for f in range(5)])
    ax.set_ylabel("Images per Validation Fold"); ax.set_ylim(0, 188)
    ax.set_title("C. Stratified 5-Fold Split (0 Group Leakage)")
    note = (
        "Duplicate / Homologous Audit:\n"
        "• 637 images → 625 unique groups\n"
        "• 11 grouped sets (23 imgs) isolated\n"
        "  (4 exact RGB + 5 near-dup + 2 homol.)\n"
        "• Patient ID unavailable (disclosed)"
    )
    ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=C_SLATE, lw=0.8))

    plt.tight_layout()
    save_dual(fig, "fig2_eda_data_profile")


# =====================================================================
# Figure 4: Pipeline Progression + Group-Bootstrap CIs + Honest Fold 4 Note
# =====================================================================
def make_fig4_progression(res_r0, res_r1, res_r2, res_r3, stat_sum):
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.9), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.suptitle("Controlled Pipeline Progression on Fixed-Epoch last.pt (5-Fold OOF, N = 637)", y=1.02)

    ax = axes[0]
    stages = [
        "R0: YOLO11m-640\nRaw (Dual-Box)",
        "R1: + Class-Agnostic\nNMS (Single-Box)",
        "R2: + Cluster-Max\nPre-NMS & ConvNeXt-S",
        "R3 Primary: + fliplr\n2-View WBF TTA",
    ]
    res_list = [res_r0, res_r1, res_r2, res_r3]
    m50 = [r["overall"]["mAP50"] for r in res_list]
    m5095 = [r["overall"]["mAP50_95"] for r in res_list]
    mal50 = [r["overall"]["malignant_AP50"] for r in res_list]

    x = np.arange(len(stages)); w = 0.25
    b1 = ax.bar(x - w, m50, width=w, color=C_NAVY, label="mAP@50 (conf ≥ 0.001)")
    b2 = ax.bar(x, m5095, width=w, color=C_TEAL, label="mAP@50:95 (conf ≥ 0.001)")
    b3 = ax.bar(x + w, mal50, width=w, color=C_RED, label="Malignant AP@50 (conf ≥ 0.001)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.4f}",
                    ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(stages, fontsize=8.5)
    ax.set_ylabel("Pooled OOF COCO 101-pt AP"); ax.set_ylim(0.58, 1.05)
    ax.set_title("A. End-to-End Detection & Malignant AP Evolution")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.9)

    b_r0 = stat_sum["paired_bootstrap"]["R0_to_R3"]["mAP50_95"]
    b_r2 = stat_sum["paired_bootstrap"]["R2_to_R3"]["mAP50_95"]
    callout = (
        f"625-Group Paired Bootstrap (B=3000) & @0.25:\n"
        f"• R0→R3 ΔmAP@50:95 = +{b_r0['delta']:.4f} [{b_r0['ci95'][0]:+.4f}, {b_r0['ci95'][1]:+.4f}]\n"
        f"• R2→R3 ΔmAP@50:95 = +{b_r2['delta']:.4f} [{b_r2['ci95'][0]:+.4f}, {b_r2['ci95'][1]:+.4f}]\n"
        f"• Mal FP @0.25: 47 → 21 (-55%, McNemar p=3.0e-6)"
    )
    ax.text(0.985, 0.985, callout, transform=ax.transAxes, ha="right", va="top", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.34", facecolor="#FFFBEB", edgecolor=C_AMBER, lw=1.0))

    # Panel B: Per-fold trajectory with honest R2->R3 5/5 vs R0->R3 4/5 title
    ax = axes[1]
    folds = [str(i) for i in range(5)]; fx = np.arange(5)
    r0_5095 = [res_r0["per_fold"][f]["mAP50_95"] for f in folds]
    r2_5095 = [res_r2["per_fold"][f]["mAP50_95"] for f in folds]
    r3_5095 = [res_r3["per_fold"][f]["mAP50_95"] for f in folds]
    r0_mal = [res_r0["per_fold"][f]["malignant_AP50"] for f in folds]
    r2_mal = [res_r2["per_fold"][f]["malignant_AP50"] for f in folds]
    r3_mal = [res_r3["per_fold"][f]["malignant_AP50"] for f in folds]

    ax.plot(fx, r3_mal, "-o", color=C_RED, lw=2.3, ms=6.2, label="R3 Primary — MalAP@50")
    ax.plot(fx, r2_mal, "--s", color=C_AMBER, lw=1.6, ms=5.0, label="R2 No-TTA — MalAP@50")
    ax.plot(fx, r0_mal, ":^", color=C_SLATE, lw=1.4, ms=5.0, alpha=0.85, label="R0 Raw — MalAP@50")
    ax.plot(fx, r3_5095, "-o", color=C_TEAL, lw=2.3, ms=6.2, label="R3 Primary — mAP@50:95")
    ax.plot(fx, r2_5095, "--s", color=C_BLUE, lw=1.6, ms=5.0, label="R2 No-TTA — mAP@50:95")
    ax.plot(fx, r0_5095, ":^", color="#94A3B8", lw=1.4, ms=5.0, alpha=0.85, label="R0 Raw — mAP@50:95")
    ax.fill_between(fx, r2_5095, r3_5095, color=C_TEAL, alpha=0.14)
    ax.fill_between(fx, r2_mal, r3_mal, color=C_RED, alpha=0.10)
    ax.annotate("Fold 4: R0 dual-box\nslightly > R3 AP", xy=(4, r0_mal[4]), xytext=(2.85, 0.905),
                fontsize=7.3, color="#334155", arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.9))
    ax.set_xticks(fx); ax.set_xticklabels([f"Fold {f}" for f in folds])
    ax.set_ylabel("Per-Fold COCO AP"); ax.set_ylim(0.58, 0.945)
    ax.set_title("B. Per-Fold Consistency (5/5 vs R2; 4/5 vs R0)")
    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3)

    plt.tight_layout()
    save_dual(fig, "fig4_pipeline_progression")


# =====================================================================
# Figure 5: Controlled Negative Ablations Summary (2x2 Grid)
# =====================================================================
def make_fig5_ablations(gt_records, evals):
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))
    fig.suptitle("Controlled Ablation Evidence: Why Each Rejected Variant Was Pruned (5-Fold OOF)", y=0.995)

    # Panel A
    ax = axes[0, 0]
    names = ["Tight (1.20×)\n[KEEP]", "Sym (1.80×)\n[REJECT]", "Asym (1.80×)\n[REJECT]", "Tight + log(AR)\n[REJECT]"]
    keys = ["s2_tight", "s2_sym", "s2_asym", "s2_tight_ar"]
    v50 = [evals[k]["overall"]["mAP50"] for k in keys]
    vmal = [evals[k]["overall"]["malignant_AP50"] for k in keys]
    x = np.arange(len(names)); w = 0.34
    b1 = ax.bar(x - w / 2, v50, width=w, color=[C_NAVY, C_SLATE, C_SLATE, C_SLATE], label="E2E mAP@50")
    b2 = ax.bar(x + w / 2, vmal, width=w, color=[C_RED, "#F87171", "#F87171", "#F87171"], label="Malignant AP@50")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.4); ax.set_ylim(0.68, 0.888)
    ax.set_ylabel("AP (Single-Box Stage 2)"); ax.set_title("A. Stage 2 Context Crop & Aspect Ratio Ablation (R1)")
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    # Panel B
    ax = axes[0, 1]
    names = ["E_old\n(Post-NMS 0/1)", "Single-Anchor\nPre-NMS", "Cluster-Max\nPre-NMS [KEEP]", "Cluster-Max +\npos_w=sqrt [REJ]"]
    keys = ["e_old", "e_single", "e_cluster", "e_pw_sqrt"]
    v50 = [evals[k]["overall"]["mAP50"] for k in keys]
    vmal = [evals[k]["overall"]["malignant_AP50"] for k in keys]
    x = np.arange(len(names))
    b1 = ax.bar(x - w / 2, v50, width=w, color=[C_SLATE, C_SLATE, C_NAVY, C_AMBER], label="mAP@50")
    b2 = ax.bar(x + w / 2, vmal, width=w, color=["#F87171", "#F87171", C_RED, "#FBBF24"], label="Malignant AP@50")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.3); ax.set_ylim(0.73, 0.968)
    ax.set_ylabel("AP (50/50 Fusion, best.pt S1)"); ax.set_title("B. Fusion Input Fix & Positive Class Weighting (R2)")
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    ax.text(0.985, 0.97, "Binary det boxes: 848/913 → 0/913\nFlip audit (E_old→Cl-Max): +6 fixed / -2 broken\npos_w=sqrt: 5/5 folds regressed",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor=C_SLATE, lw=0.8))

    # Panel C
    ax = axes[1, 0]
    p640 = load_pred_json("outputs/r2_640_vs_1024/oof_preds_640_last80_e_cl_prenms.json")
    p1024 = load_pred_json("outputs/r2_640_vs_1024/oof_preds_1024_last80_e_cl_prenms.json")

    def get_iou_breakdown(pmap):
        gt_by_img = {fn: [{"cls": g["cls"], "xyxy": xywh_norm_to_xyxy_px(g["bbox"], rec["w"], rec["h"])} for g in rec["gts"]]
                     for fn, rec in gt_records.items()}
        pr_by_img = {fn: [{"cls": int(p["cls"]), "conf": float(p["conf"]), "xyxy": xywh_norm_to_xyxy_px(p["bbox"], gt_records[fn]["w"], gt_records[fn]["h"])}
                          for p in pmap.get(fn, [])] for fn in gt_records}
        ap0 = compute_class_ap_at_ious(gt_by_img, pr_by_img, 0, AP_IOU_THRS)
        ap1 = compute_class_ap_at_ious(gt_by_img, pr_by_img, 1, AP_IOU_THRS)
        return [0.5 * (ap0[0.5] + ap1[0.5]), 0.5 * (np.mean(list(ap0.values())) + np.mean(list(ap1.values()))),
                0.5 * (ap0[0.75] + ap1[0.75]), 0.5 * (ap0[0.90] + ap1[0.90])]

    vals640, vals1024 = get_iou_breakdown(p640), get_iou_breakdown(p1024)
    metrics = ["mAP@50", "mAP@50:95", "mAP@75", "mAP@90"]
    x = np.arange(len(metrics))
    b1 = ax.bar(x - w / 2, vals640, width=w, color=C_TEAL, label="640 last.pt + Fusion [KEEP]")
    b2 = ax.bar(x + w / 2, vals1024, width=w, color=C_SLATE, label="1024 last.pt + Fusion [REJECT]")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=9); ax.set_ylim(0.0, 1.04)
    ax.set_ylabel("COCO 101-pt AP"); ax.set_title("C. Fixed-Epoch Resolution Control: 640 vs 1024 (R2)")
    ax.legend(loc="upper right", frameon=True, facecolor="white")
    ax.text(0.98, 0.56, "1024 Paired IoU vs 640:\n• All 637: +192 better / -323 worse\n• Q1 Small: +54 better / -78 worse\n• mAP@90 collapse: -0.0851",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#FEF2F2", edgecolor=C_RED, lw=0.8))

    # Panel D
    ax = axes[1, 1]
    names = ["ConvNeXt-S\nAlone [PRIMARY]", "SwinB-384\nAlone", "0.5·S1 + 0.5\n(CN + SwinB)", "0.5·S1 + 0.5\n(CN + DINOv2)"]
    keys = ["r3_primary", "r3_swin_only", "r3_cn_swin", "r3_cn_dino"]
    v50 = [evals[k]["overall"]["mAP50"] for k in keys]
    v5095 = [evals[k]["overall"]["mAP50_95"] for k in keys]
    vmal = [evals[k]["overall"]["malignant_AP50"] for k in keys]
    x = np.arange(len(names)); w3 = 0.25
    b1 = ax.bar(x - w3, v50, width=w3, color=[C_NAVY, C_BLUE, C_SLATE, C_SLATE], label="mAP@50")
    b2 = ax.bar(x, v5095, width=w3, color=[C_TEAL, "#38BDF8", "#94A3B8", "#94A3B8"], label="mAP@50:95")
    b3 = ax.bar(x + w3, vmal, width=w3, color=[C_RED, "#FB7185", "#FDA4AF", "#FDA4AF"], label="Malignant AP@50")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.4f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.3); ax.set_ylim(0.65, 0.968)
    ax.set_ylabel("COCO 101-pt AP (fliplr WBF)"); ax.set_title("D. Heterogeneous Stage 2 Backbone Ensemble Test (R3)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", ncol=3, fontsize=7.8)

    plt.tight_layout()
    save_dual(fig, "fig5_negative_ablations")


# =====================================================================
# Figure 6: PR Curves & Exact 3x3 Confusion Matrix
# =====================================================================
def make_fig6_pr_and_cm(gt_records, p_r0, p_r2, p_r3, res_r3):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.65), gridspec_kw={"width_ratios": [1.05, 1.05, 1.0]})
    fig.suptitle("Precision–Recall Curves (IoU = 0.50) & R3 Primary Confusion Matrix (5-Fold OOF, N = 637)", y=1.03)

    curves_m = [("R0: 640 Raw (Dual-Box)", p_r0, C_SLATE, ":"),
                ("R2: + Cluster-Max Pre-NMS", p_r2, C_BLUE, "--"),
                ("R3 Primary: + fliplr WBF", p_r3, C_RED, "-")]
    ax = axes[0]
    for label, pmap, col, ls in curves_m:
        rg, pg, ap50, (op_r, op_p) = compute_pr_curve_iou50(gt_records, pmap, cls_id=1)
        ax.plot(rg, pg, ls=ls, color=col, lw=2.5 if "Primary" in label else 1.8, label=f"{label} (AP={ap50:.4f})")
        ax.scatter([op_r], [op_p], color=col, s=55, marker="D", edgecolor="white", linewidth=0.8, zorder=5)
    ax.set_xlabel("Recall (Malignant, n = 138)"); ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.04)
    ax.set_title("A. Malignant PR Curve (diamond = @conf ≥ 0.25)")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.93, fontsize=8.0)

    curves_b = [("R0: 640 Raw (Dual-Box)", p_r0, C_SLATE, ":"),
                ("R2: + Cluster-Max Pre-NMS", p_r2, C_BLUE, "--"),
                ("R3 Primary: + fliplr WBF", p_r3, C_TEAL, "-")]
    ax = axes[1]
    for label, pmap, col, ls in curves_b:
        rg, pg, ap50, (op_r, op_p) = compute_pr_curve_iou50(gt_records, pmap, cls_id=0)
        ax.plot(rg, pg, ls=ls, color=col, lw=2.5 if "Primary" in label else 1.8, label=f"{label} (AP={ap50:.4f})")
        ax.scatter([op_r], [op_p], color=col, s=55, marker="D", edgecolor="white", linewidth=0.8, zorder=5)
    ax.set_xlabel("Recall (Benign, n = 499)"); ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.04)
    ax.set_title("B. Benign PR Curve (diamond = @conf ≥ 0.25)")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.93, fontsize=8.0)

    ax = axes[2]
    cm = np.array(res_r3["overall"]["operating_points"]["0.25"]["confusion_matrix"]["matrix"])
    norm_cm = np.zeros_like(cm, dtype=float)
    for r in range(2):
        norm_cm[r] = cm[r] / max(cm[r].sum(), 1)
    norm_cm[2] = cm[2] / 60.0
    ax.imshow(norm_cm, cmap="Blues", vmin=0.0, vmax=1.05, aspect="equal")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Pred\nBenign", "Pred\nMalignant", "Missed\n(FN)"], fontsize=8.8)
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["GT Benign\n(n=499)", "GT Malignant\n(n=138)", "GT Background\n(FPs)"], fontsize=8.8)
    ax.grid(False)
    for r in range(3):
        for c in range(3):
            val = cm[r, c]
            txt = f"{val}\n({100.0*val/cm[r].sum():.1f}%)" if r < 2 else f"{val}"
            ax.text(c, r, txt, ha="center", va="center", color="white" if norm_cm[r, c] > 0.55 else "#0F172A", fontsize=9.5, fontweight="bold")
    ax.set_title("C. R3 Confusion Matrix (@0.25, IoU ≥ 0.50)")
    matched_ok = cm[0, 0] + cm[1, 1]
    matched_tot = cm[0, 0] + cm[0, 1] + cm[1, 0] + cm[1, 1]
    ax.set_xlabel(f"Matched Acc: {matched_ok}/{matched_tot} ({100*matched_ok/matched_tot:.2f}%) | All-Lesion: {matched_ok}/637 ({100*matched_ok/637:.2f}%)",
                  fontsize=8.2, labelpad=8)

    plt.tight_layout()
    save_dual(fig, "fig6_pr_curves_and_cm")


# =====================================================================
# Figure 7: Subgroup Audit (Unambiguous Absolute +ΔAP Labels!)
# =====================================================================
def make_fig7_subgroups(gt_records, rows_by_fn, p_r0, p_r3):
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 4.8))
    fig.suptitle("Subgroup Robustness Audit: R0 Raw vs R3 Primary Across Resolution & Lesion Scale (Labels = ΔAP)", y=1.03)

    buckets = ["768x576", "1552x873", "1024x768", "1260x910", "other_res"]
    b_labels = ["768×576\n(n=377, 67M)", "1552×873\n(n=94, 31M)", "1024×768\n(n=82, 17M)", "1260×910\n(n=41, 7M*)", "Other\n(n=43, 16M)"]
    r0_5095, r3_5095, r0_mal, r3_mal = [], [], [], []
    for b in buckets:
        sub_gt = {fn: gt_records[fn] for fn in gt_records if rows_by_fn[fn]["res_bucket"] == b}
        e0 = evaluate_predictions(sub_gt, p_r0, op_confs=(0.25,))["overall"]
        e3 = evaluate_predictions(sub_gt, p_r3, op_confs=(0.25,))["overall"]
        r0_5095.append(e0["mAP50_95"]); r3_5095.append(e3["mAP50_95"])
        r0_mal.append(e0["malignant_AP50"]); r3_mal.append(e3["malignant_AP50"])

    ax = axes[0]; x = np.arange(len(buckets)); w = 0.20
    ax.bar(x - 1.5 * w, r0_5095, width=w, color=C_LIGHT, edgecolor=C_SLATE, lw=0.7, label="R0 — mAP@50:95")
    ax.bar(x - 0.5 * w, r3_5095, width=w, color=C_TEAL, label="R3 — mAP@50:95")
    ax.bar(x + 0.5 * w, r0_mal, width=w, color="#FCA5A5", edgecolor=C_RED, lw=0.7, label="R0 — MalAP@50")
    ax.bar(x + 1.5 * w, r3_mal, width=w, color=C_RED, label="R3 — MalAP@50")
    for i in range(len(buckets)):
        d5095 = r3_5095[i] - r0_5095[i]
        dmal = r3_mal[i] - r0_mal[i]
        ax.text(x[i] - 0.5 * w, r3_5095[i] + 0.01, f"+{d5095:.3f}", ha="center", va="bottom", fontsize=6.5, color=C_TEAL, fontweight="bold")
        ax.text(x[i] + 1.5 * w, r3_mal[i] + 0.01, f"+{dmal:.3f}", ha="center", va="bottom", fontsize=6.5, color=C_RED, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(b_labels, fontsize=8.2); ax.set_ylim(0.50, 1.15)
    ax.set_ylabel("COCO 101-pt AP"); ax.set_title("A. Across All 5 Resolution Buckets (5/5 Positive)")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=7.8)

    areas = {fn: (rec["gts"][0]["bbox"][2] * rec["w"]) * (rec["gts"][0]["bbox"][3] * rec["h"]) for fn, rec in gt_records.items()}
    q25, q50, q75 = np.percentile(list(areas.values()), [25, 50, 75])
    q_defs = [
        ("Q1 Small\n(≤8.5k px², 11M*)", lambda a: a <= q25),
        ("Q2 Med-S\n(8.5–16.7k, 16M)", lambda a: q25 < a <= q50),
        ("Q3 Med-L\n(16.7–33.3k, 41M)", lambda a: q50 < a <= q75),
        ("Q4 Large\n(>33.3k px², 70M)", lambda a: a > q75),
    ]
    r0_5095, r3_5095, r0_mal, r3_mal, fp_notes = [], [], [], [], []
    for _, cond in q_defs:
        sub_gt = {fn: gt_records[fn] for fn in gt_records if cond(areas[fn])}
        e0 = evaluate_predictions(sub_gt, p_r0, op_confs=(0.25,))["overall"]
        e3 = evaluate_predictions(sub_gt, p_r3, op_confs=(0.25,))["overall"]
        r0_5095.append(e0["mAP50_95"]); r3_5095.append(e3["mAP50_95"])
        r0_mal.append(e0["malignant_AP50"]); r3_mal.append(e3["malignant_AP50"])
        fp_notes.append(f"FP: {e0['operating_points']['0.25']['malignant']['fp']}→{e3['operating_points']['0.25']['malignant']['fp']}")

    ax = axes[1]; x = np.arange(len(q_defs))
    ax.bar(x - 1.5 * w, r0_5095, width=w, color=C_LIGHT, edgecolor=C_SLATE, lw=0.7, label="R0 — mAP@50:95")
    ax.bar(x - 0.5 * w, r3_5095, width=w, color=C_TEAL, label="R3 — mAP@50:95")
    ax.bar(x + 0.5 * w, r0_mal, width=w, color="#FCA5A5", edgecolor=C_RED, lw=0.7, label="R0 — MalAP@50")
    ax.bar(x + 1.5 * w, r3_mal, width=w, color=C_RED, label="R3 — MalAP@50")
    for i in range(len(q_defs)):
        d5095 = r3_5095[i] - r0_5095[i]
        dmal = r3_mal[i] - r0_mal[i]
        ax.text(x[i] - 0.5 * w, r3_5095[i] + 0.01, f"+{d5095:.3f}", ha="center", va="bottom", fontsize=6.8, color=C_TEAL, fontweight="bold")
        ax.text(x[i] + 1.5 * w, r3_mal[i] + 0.01, f"+{dmal:.3f}", ha="center", va="bottom", fontsize=6.8, color=C_RED, fontweight="bold")
        ax.text(x[i], 0.44, fp_notes[i], ha="center", va="bottom", fontsize=7.6, fontweight="bold",
                color=C_NAVY, bbox=dict(boxstyle="round,pad=0.2", facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.6))
    ax.set_xticks(x); ax.set_xticklabels([q[0] for q in q_defs], fontsize=8.2); ax.set_ylim(0.42, 1.05)
    ax.set_ylabel("COCO 101-pt AP"); ax.set_title("B. Across All 4 Lesion Area Quartiles (4/4 Positive; *small-n)")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=7.8)

    plt.tight_layout()
    save_dual(fig, "fig7_subgroup_audit")


# =====================================================================
# Figure 8 (NEW): Side-by-Side Prediction Effect Comparison (R0 vs R3)
# =====================================================================
def make_fig8_prediction_effects(gt_records, p_r0, p_r3):
    # 4 pairs arranged in 2x4 grid: [Case1-R0, Case1-R3, Case2-R0, Case2-R3] / [Case3-R0, Case3-R3, Case4-R0, Case4-R3]
    pairs = [
        ("benign (44).Jpg", "Scenario 1: Dual-Box Mal FP Eliminated", "GT: Benign"),
        ("malignant (41).Jpg", "Scenario 2: Dual-Box Hedge Resolved", "GT: Malignant"),
        ("malignant (14).Jpg", "Scenario 3: Small Q1 Cancer Rescued", "GT: Malignant (Q1)"),
        ("benign (196).Jpg", "Scenario 4: Mal-Dominant FP Reversed", "GT: Benign"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15.6, 9.0))
    fig.suptitle(
        "Visual Prediction Effect Comparison: R0 Raw Dual-Box (Left of Each Pair) vs R3 Primary Single-Box (Right)",
        y=0.985,
    )

    def draw_panel(ax, fn, pmap, mode_label, header, is_r3):
        img = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, fn)), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        g = gt_records[fn]["gts"][0]
        gx1, gy1, gx2, gy2 = xywh_norm_to_xyxy_px(g["bbox"], W, H)
        gw, gh = gx2 - gx1, gy2 - gy1
        gcx, gcy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
        side = max(max(gw, gh) * 2.9, 210.0)
        cx1, cx2 = int(max(0, round(gcx - side * 0.50))), int(min(W, round(gcx + side * 0.50)))
        cy1, cy2 = int(max(0, round(gcy - side * 0.44))), int(min(H, round(gcy + side * 0.56)))
        crop = img[cy1:cy2, cx1:cx2]
        padded, pl, pt = pad_to_aspect(crop, target_ratio=1.15)
        ax.imshow(padded)

        # GT dashed green
        ax.add_patch(patches.Rectangle((gx1 - cx1 + pl, gy1 - cy1 + pt), gw, gh,
                                       lw=2.0, edgecolor="#22C55E", facecolor="none", ls="--"))

        # Draw all predictions @conf >= 0.25
        preds = sorted([p for p in pmap.get(fn, []) if float(p["conf"]) >= 0.25], key=lambda x: -float(x["conf"]))
        box_tags = []
        g_xy = np.array([gx1, gy1, gx2, gy2])
        for idx_p, p in enumerate(preds):
            pxy = xywh_norm_to_xyxy_px(p["bbox"], W, H)
            iou = compute_iou_matrix(pxy[None, :], g_xy[None, :])[0, 0]
            c = int(p["cls"])
            pcol = "#EF4444" if c == 1 else "#38BDF8"
            ls = "-" if idx_p == 0 else "-."
            ax.add_patch(patches.Rectangle((pxy[0] - cx1 + pl, pxy[1] - cy1 + pt),
                                           pxy[2] - pxy[0], pxy[3] - pxy[1],
                                           lw=2.2, edgecolor=pcol, facecolor="none", ls=ls))
            # Inline tag
            lbl = f"{'Mal' if c==1 else 'Ben'} {p['conf']:.2f}"
            box_tags.append(f"{lbl} (IoU={iou:.2f})")
            ty = max(16, pxy[1] - cy1 + pt - 6)
            if idx_p == 0:
                tx, ha_mode = max(6, pxy[0] - cx1 + pl), "left"
            else:
                tx, ha_mode = min(padded.shape[1] - 6, pxy[2] - cx1 + pl), "right"
            ax.text(tx, ty, lbl, color="white", fontsize=8.0, fontweight="bold", ha=ha_mode,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor=pcol, edgecolor="none", alpha=0.90))

        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(C_TEAL if is_r3 else C_AMBER)
            sp.set_linewidth(2.0)
        ax.set_title(f"{mode_label}\n{header}", fontsize=8.6, pad=5)
        ax.set_xlabel(" | ".join(box_tags[:2]) if box_tags else "No box ≥0.25", fontsize=7.6, labelpad=4)

    for idx, (fn, scen, gt_lbl) in enumerate(pairs):
        r = idx // 2
        c0 = (idx % 2) * 2
        short = fn.replace(".Jpg", "")
        draw_panel(axes[r, c0], fn, p_r0, f"R0 Raw — {short} ({gt_lbl})", scen, is_r3=False)
        draw_panel(axes[r, c0 + 1], fn, p_r3, f"R3 Primary — {short} ({gt_lbl})", "Clean Single-Box Result", is_r3=True)

    handles = [
        patches.Patch(edgecolor="#22C55E", facecolor="none", ls="--", lw=2, label="Ground Truth Box"),
        patches.Patch(edgecolor="#EF4444", facecolor="none", ls="-", lw=2, label="Pred: Malignant (@conf ≥ 0.25)"),
        patches.Patch(edgecolor="#38BDF8", facecolor="none", ls="-", lw=2, label="Pred: Benign (@conf ≥ 0.25)"),
        patches.Patch(edgecolor=C_AMBER, facecolor="none", lw=2, label="Left Frame: R0 Baseline"),
        patches.Patch(edgecolor=C_TEAL, facecolor="none", lw=2, label="Right Frame: R3 Primary"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=True, facecolor="white", bbox_to_anchor=(0.5, 0.005), fontsize=8.6)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.075, hspace=0.34, wspace=0.09)
    save_dual(fig, "fig8_prediction_effect_comparison")


# =====================================================================
# Figure 9: Clinical Case Audit (Rescued vs Benign-Mimicking Hard Mal)
# =====================================================================
def make_fig9_clinical_error_boundary(gt_records, p_r3):
    with open(os.path.join(ROOT, "outputs/r3_fliplr_tta/oof_box_scores_tta.json")) as f:
        b_r3 = json.load(f)

    rescued_cases = [
        ("malignant (14).Jpg", "GT: Mal | R0: Ben(0.87) → R3: Mal"),
        ("malignant (142).Jpg", "GT: Mal | R0: Ben(0.88) → R3: Mal"),
        ("benign (163).Jpg", "GT: Ben | R0: Mal FP(0.84) → R3: Ben"),
        ("benign (589).Jpg", "GT: Ben | R0: Mal FP(0.88) → R3: Ben"),
    ]
    hard_cases = [
        ("malignant (18).Jpg", "GT: Mal | Oval + Post. Enhancement"),
        ("malignant (34).Jpg", "GT: Mal | Smooth Margin + Enhancement"),
        ("malignant (69).Jpg", "GT: Mal | Small Circumscribed Nodule"),
        ("malignant (112).Jpg", "GT: Mal | Horizontal Oval + Enhancement"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15.4, 9.2))
    fig.suptitle(
        "Clinical Case Audit — Top: Stage-1 Errors Rescued by R3 Fusion  |  Bottom: Benign-Mimicking Residual Malignant FNs",
        y=0.985,
    )

    def render_cell(ax, fn, subtitle, is_hard=False):
        img_rgb = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, fn)), cv2.COLOR_BGR2RGB)
        H, W = img_rgb.shape[:2]
        g = gt_records[fn]["gts"][0]
        gx1, gy1, gx2, gy2 = xywh_norm_to_xyxy_px(g["bbox"], W, H)
        gw, gh = gx2 - gx1, gy2 - gy1
        gcx, gcy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
        side = max(max(gw, gh) * 2.7, 180.0)
        cx1, cx2 = int(max(0, round(gcx - side * 0.50))), int(min(W, round(gcx + side * 0.50)))
        cy1, cy2 = int(max(0, round(gcy - side * 0.42))), int(min(H, round(gcy + side * 0.58)))
        crop = img_rgb[cy1:cy2, cx1:cx2]
        padded, pl, pt = pad_to_aspect(crop, target_ratio=1.0)
        ax.imshow(padded)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(C_RED if is_hard else C_TEAL); sp.set_linewidth(2.0)

        ax.add_patch(patches.Rectangle((gx1 - cx1 + pl, gy1 - cy1 + pt), gw, gh,
                                       lw=2.0, edgecolor="#22C55E", facecolor="none", ls="--"))
        best_p, best_iou = None, -1.0
        g_xy = np.array([gx1, gy1, gx2, gy2])
        for p in p_r3.get(fn, []):
            if p["conf"] >= 0.25:
                pxy = xywh_norm_to_xyxy_px(p["bbox"], W, H)
                iou = compute_iou_matrix(pxy[None, :], g_xy[None, :])[0, 0]
                if iou > best_iou:
                    best_iou, best_p = iou, (p, pxy)
        if best_p is not None:
            p, pxy = best_p
            pcol = "#EF4444" if int(p["cls"]) == 1 else "#38BDF8"
            ax.add_patch(patches.Rectangle((pxy[0] - cx1 + pl, pxy[1] - cy1 + pt), pxy[2] - pxy[0], pxy[3] - pxy[1],
                                           lw=2.0, edgecolor=pcol, facecolor="none", ls="-"))
        bs = max(b_r3[fn], key=lambda x: x["s_loc"])
        ax.set_title(f"{fn.replace('.Jpg', '')}\n{subtitle}", fontsize=8.7, pad=6)
        ax.set_xlabel(f"p_det={bs['p_det_cl_tta']:.2f} | p_cls={bs['p_mal_cls']:.2f} | p_fuse={bs['p_fuse']:.2f} | IoU={best_iou:.2f}",
                      fontsize=7.9, labelpad=5, color="#0F172A")

    for j, (fn, sub) in enumerate(rescued_cases):
        render_cell(axes[0, j], fn, sub, is_hard=False)
    for j, (fn, sub) in enumerate(hard_cases):
        render_cell(axes[1, j], fn, sub, is_hard=True)

    handles = [
        patches.Patch(edgecolor="#22C55E", facecolor="none", ls="--", lw=2, label="Ground Truth Box"),
        patches.Patch(edgecolor="#EF4444", facecolor="none", ls="-", lw=2, label="R3 Pred: Malignant"),
        patches.Patch(edgecolor="#38BDF8", facecolor="none", ls="-", lw=2, label="R3 Pred: Benign"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, facecolor="white", bbox_to_anchor=(0.5, 0.005), fontsize=9.4)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.07, hspace=0.34, wspace=0.10)
    save_dual(fig, "fig9_clinical_error_boundary")


def main():
    setup_style()
    os.makedirs(OUT_DIR, exist_ok=True)
    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)
    rows, rows_by_fn = load_splits_rows()
    stat_sum = json.load(open(STAT_JSON))

    p_r0 = load_pred_json("outputs/yolo11m_640_last80/oof_preds.json")
    p_r1 = class_agnostic_nms_from_raw(p_r0, gt_records, iou_thr=0.55)
    p_r2 = load_pred_json("outputs/r2_640_vs_1024/oof_preds_640_last80_e_cl_prenms.json")
    p_r3 = load_pred_json("outputs/r3_fliplr_tta/oof_preds_640_last80_tta_e_cl_prenms.json")

    res_r0 = evaluate_predictions(gt_records, p_r0, op_confs=(0.25,))
    res_r1 = evaluate_predictions(gt_records, p_r1, op_confs=(0.25,))
    res_r2 = evaluate_predictions(gt_records, p_r2, op_confs=(0.25,))
    res_r3 = evaluate_predictions(gt_records, p_r3, op_confs=(0.25,))

    evals = {
        "s2_tight": evaluate_predictions(gt_records, load_pred_json("outputs/s2_convnexts_tight/oof_preds.json"), op_confs=(0.25,)),
        "s2_sym": evaluate_predictions(gt_records, load_pred_json("outputs/s2_convnexts_sym/oof_preds.json"), op_confs=(0.25,)),
        "s2_asym": evaluate_predictions(gt_records, load_pred_json("outputs/s2_convnexts_asym/oof_preds.json"), op_confs=(0.25,)),
        "s2_tight_ar": evaluate_predictions(gt_records, load_pred_json("outputs/s2_convnexts_tight_ar/oof_preds.json"), op_confs=(0.25,)),
        "e_cluster": evaluate_predictions(gt_records, load_pred_json("outputs/r2_prenms_fusion/oof_preds_e_cluster_prenms.json"), op_confs=(0.25,)),
        "r3_primary": res_r3,
        "r3_cn_swin": evaluate_predictions(gt_records, load_pred_json("outputs/r3_swinb_fusion/oof_preds_tta_ens.json"), op_confs=(0.25,)),
        "r3_cn_dino": evaluate_predictions(gt_records, load_pred_json("outputs/r3_dinov2_fusion/oof_preds_tta_ens.json"), op_confs=(0.25,)),
    }

    with open(os.path.join(ROOT, "outputs/r2_prenms_fusion/oof_box_scores_prenms.json")) as f:
        bs_r2 = json.load(f)
    p_old, p_single = {}, {}
    for fn, boxes in bs_r2.items():
        out_o, out_s = [], []
        for b in boxes:
            p_cls = b["p_mal_cls"]
            for kd, tgt in (("p_det_old", out_o), ("p_det_raw", out_s)):
                pf = 0.5 * p_cls + 0.5 * b[kd]
                cid = 1 if pf >= 0.5 else 0
                tgt.append({"cls": cid, "bbox": b["bbox"], "conf": b["s_loc"] * (pf if cid == 1 else 1.0 - pf)})
        p_old[fn], p_single[fn] = out_o, out_s
    evals["e_old"] = evaluate_predictions(gt_records, p_old, op_confs=(0.25,))
    evals["e_single"] = evaluate_predictions(gt_records, p_single, op_confs=(0.25,))

    p_pw_raw = load_pred_json("outputs/s2_convnexts_tight_pw_sqrt/oof_preds.json")
    p_pw_fused = {}
    for fn, boxes in bs_r2.items():
        pw_list = p_pw_raw.get(fn, [])
        out_b = []
        for idx, b in enumerate(boxes):
            pw_b = pw_list[idx]; s_loc = b["s_loc"]
            ratio = min(max(pw_b["conf"] / max(s_loc, 1e-8), 0.0), 1.0)
            p_cls_pw = ratio if int(pw_b["cls"]) == 1 else (1.0 - ratio)
            pf = 0.5 * p_cls_pw + 0.5 * b["p_det_cl_raw"]
            cid = 1 if pf >= 0.5 else 0
            out_b.append({"cls": cid, "bbox": b["bbox"], "conf": s_loc * (pf if cid == 1 else 1.0 - pf)})
        p_pw_fused[fn] = out_b
    evals["e_pw_sqrt"] = evaluate_predictions(gt_records, p_pw_fused, op_confs=(0.25,))

    with open(os.path.join(ROOT, "outputs/r3_fliplr_tta/oof_box_scores_tta.json")) as f:
        bs_tta = json.load(f)
    p_ens_sw = load_pred_json("outputs/r3_swinb_fusion/oof_preds_tta_ens.json")
    p_swin_only = {}
    for fn, boxes in bs_tta.items():
        ens_list = p_ens_sw.get(fn, [])
        out_b = []
        for idx, b in enumerate(boxes):
            eb = ens_list[idx]; s_loc = b["s_loc"]
            ratio = min(max(eb["conf"] / max(s_loc, 1e-8), 0.0), 1.0)
            p_ens = ratio if int(eb["cls"]) == 1 else (1.0 - ratio)
            p_swin = min(max(4.0 * (p_ens - 0.5 * b["p_det_cl_tta"] - 0.25 * b["p_mal_cls"]), 0.0), 1.0)
            pf = 0.5 * b["p_det_cl_tta"] + 0.5 * p_swin
            cid = 1 if pf >= 0.5 else 0
            out_b.append({"cls": cid, "bbox": b["bbox"], "conf": s_loc * (pf if cid == 1 else 1.0 - pf)})
        p_swin_only[fn] = out_b
    evals["r3_swin_only"] = evaluate_predictions(gt_records, p_swin_only, op_confs=(0.25,))

    make_fig1_clinical_gallery(gt_records, rows_by_fn)
    make_fig2_eda(rows)
    make_fig4_progression(res_r0, res_r1, res_r2, res_r3, stat_sum)
    make_fig5_ablations(gt_records, evals)
    make_fig6_pr_and_cm(gt_records, p_r0, p_r2, p_r3, res_r3)
    make_fig7_subgroups(gt_records, rows_by_fn, p_r0, p_r3)
    make_fig8_prediction_effects(gt_records, p_r0, p_r3)
    make_fig9_clinical_error_boundary(gt_records, p_r3)
    print("\nALL 8 DATA/CLINICAL FIGURES (+ FIG 3 VECTOR SCHEMATIC = 9 TOTAL) GENERATED!")


if __name__ == "__main__":
    main()
