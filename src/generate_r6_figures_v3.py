#!/usr/bin/env python3
"""
Generate all 8 publication-grade figures for the upgraded ISICDM 2026 Challenge 2 Technical Report
(`docs/figures_r6_v3/`), synchronized 100% with the latest M6 achievements and 11-slide Defense PPTX:
  - Fig 1: Unified Chinese multi-vendor clinical diversity gallery + BI-RADS bottlenecks + 75/15/10 scoring bar
  - Fig 2: Real-ultrasound M6 architecture diagram (4-stream localization + 4-zone anatomy pooling + 60:40 fusion)
  - Fig 3: Single-stage baselines (B1-B4) -> M1-M6 progression + high-IoU malignant AP breakthrough
  - Fig 4: Controlled positive/negative ablation forest plot (N1-N6 vs M2-M6) + 4-stream independent split mechanism
  - Fig 5: Stage-2 anti-saturation (72-93% -> 0.8%) & ROC-AUC (0.9769) + OOF posterior distribution
  - Fig 6: M6 5-fold OOF PR curves + Best-F1 confusion matrix (0 mal BG FP, 1 miss, 18 box-accurate) + cross-resolution
  - Fig 7: Aspect-aligned 8-panel full-frame clinical case comparison (rescue/tightening + 2D grayscale physical boundary)
  - Fig 8: Cross-vendor Test B 6-panel qualitative showcase (3 benign + 3 malignant across 4 resolutions)

100% real verified Dataset A / Test B outputs, zero fabricated numbers, strict contestant anonymity.
"""

import base64
import csv
import json
import os
import pickle
import sys
from collections import defaultdict

import cairosvg
import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image
from ultralytics.utils.metrics import ap_per_class

# Register Noto Sans CJK SC directly so Simplified Chinese renders cleanly everywhere
_cjk_families = []
for _fp in (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
):
    if os.path.isfile(_fp):
        fm.fontManager.addfont(_fp)
        _nm = fm.FontProperties(fname=_fp).get_name()
        if _nm not in _cjk_families:
            _cjk_families.append(_nm)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from eval_det import compute_iou_matrix, load_gt_from_splits, xywh_norm_to_xyxy_px
from eval_official import eval_ultralytics_native

OUT_DIR = os.path.join(ROOT, "docs", "figures_r6_v3")
SPLITS_CSV = os.path.join(ROOT, "splits", "splits_5fold.csv")
IMG_DIR = os.path.join(ROOT, "datasetA_train", "images")
LBL_DIR = os.path.join(ROOT, "datasetA_train", "labels")
PPT_V3_DIR = os.path.join(ROOT, "projects", "beautify_academic_v3")

# Unified Academic Defense Palette (synced with latest PPT: Deep Navy + Clinical Teal + Crimson)
C_NAVY = "#0F2D52"
C_BLUE = "#24578C"
C_SKY = "#0284C7"
C_TEAL = "#0B7285"
C_DARK_TEAL = "#0B5D6B"
C_RED = "#C53030"
C_CRIMSON = "#B42318"
C_AMBER = "#D97706"
C_GRAY = "#64748B"
C_SLATE = "#334155"
C_GREEN = "#15803D"

plt.rcParams.update({
    "font.sans-serif": _cjk_families + ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def pad_to_aspect(img_rgb, target_ratio=4.0 / 3.0):
    """Pad image with dark ultrasound border to uniform W/H ratio; return (padded, pad_l, pad_t)."""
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


def save_jpg_from_fig(fig, out_jpg, dpi=230, quality=93):
    tmp_png = out_jpg + ".tmp.png"
    fig.savefig(tmp_png, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    im = Image.open(tmp_png).convert("RGB")
    im.save(out_jpg, format="JPEG", quality=quality, subsampling=0, optimize=True)
    os.remove(tmp_png)
    print(f"[Saved] {out_jpg} ({im.size[0]}x{im.size[1]}, {os.path.getsize(out_jpg):,}B)")


def load_csv_preds(csv_path, gt_records):
    stem2fn = {os.path.splitext(fn)[0]: fn for fn in gt_records}
    pm = {fn: [] for fn in gt_records}
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fn = stem2fn[r["image_id"]]
            pm[fn].append({
                "cls": int(r["class_id"]),
                "bbox": [float(r["xc"]), float(r["yc"]), float(r["bw"]), float(r["bh"])],
                "conf": float(r["score"]),
            })
    return pm


def extract_cache_single640_dual(pkl_path):
    """Extract raw single-view 640 dual-class predictions from archived view cache."""
    cv = pickle.load(open(pkl_path, "rb"))
    pm = {}
    for fn, views in cv["dedup"].items():
        dets = []
        for it in views[0]:
            b = it["bbox"]
            c0 = float(it.get("det_c0", 0.0))
            c1 = float(it.get("det_c1", 0.0))
            if c0 > 0:
                dets.append({"cls": 0, "conf": c0, "bbox": b})
            if c1 > 0:
                dets.append({"cls": 1, "conf": c1, "bbox": b})
        pm[fn] = dets
    return pm


def compute_ap_curve_10(gt_records, pred_map):
    thrs = np.linspace(0.50, 0.95, 10)
    tp_l, cf_l, pc_l, tc_l = [], [], [], []
    for fn in sorted(gt_records):
        rec = gt_records[fn]
        w, h = rec["w"], rec["h"]
        gts = rec["gts"]
        gc = np.array([g["cls"] for g in gts], dtype=np.int64)
        gb = np.array([xywh_norm_to_xyxy_px(g["bbox"], w, h) for g in gts])
        tc_l.append(gc)
        ps = sorted([p for p in pred_map.get(fn, []) if p["conf"] >= 0.001], key=lambda x: -x["conf"])[:100]
        if not ps:
            continue
        pconf = np.array([p["conf"] for p in ps])
        pcls = np.array([p["cls"] for p in ps])
        pb = np.array([xywh_norm_to_xyxy_px(p["bbox"], w, h) for p in ps])
        cor = np.zeros((len(ps), 10), dtype=bool)
        iou = compute_iou_matrix(gb, pb)
        cc = gc[:, None] == pcls[None, :]
        for ti, thr in enumerate(thrs):
            m = np.nonzero((iou >= thr) & cc)
            if len(m[0]) > 0:
                arr = np.stack([m[0], m[1], iou[m[0], m[1]]], axis=1)
                arr = arr[arr[:, 2].argsort()[::-1]]
                arr = arr[np.unique(arr[:, 1], return_index=True)[1]]
                arr = arr[arr[:, 2].argsort()[::-1]]
                arr = arr[np.unique(arr[:, 0], return_index=True)[1]]
                cor[arr[:, 1].astype(int), ti] = True
        tp_l.append(cor)
        cf_l.append(pconf)
        pc_l.append(pcls)
    _, _, p, r, f1, ap, ucls, p_c, r_c, f1_c, x_conf, prec_v = ap_per_class(
        np.concatenate(tp_l), np.concatenate(cf_l), np.concatenate(pc_l), np.concatenate(tc_l), plot=False
    )
    return thrs, ap, p_c, r_c, x_conf, prec_v


# =====================================================================
# Fig 1: Unified Chinese Clinical Diversity + Bottlenecks + Weight Bar
# =====================================================================
def build_fig1_clinical_gallery_v3(gt_records):
    top_row = [
        ("benign (105).Jpg", "设备 A：768×576 (59.2%)\n宽侧边栏界面 · 含测量标尺 '+'"),
        ("benign (182).Jpg", "设备 B：1552×873 (14.8%)\n16:9 宽屏扫查 · 暗调查找表"),
        ("benign (126).Jpg", "设备 C：1024×768 (12.9%)\n蓝调灰阶查找表 · 侧边深度刻度"),
        ("benign (464).Jpg", "设备 D：1260×910 (6.4%)\n高分辨率界面 · 密集文字叠印"),
    ]
    bot_row = [
        ("benign (110).Jpg", "典型良性（横椭光整）\n宽高比 1.81 · 边缘清 · 后方增强"),
        ("malignant (86).Jpg", "典型恶性（纵长伴后方声影）\n宽高比 0.72 · 声影致下缘模糊"),
        ("malignant (119).Jpg", "极小恶性（Q1 尺度难点）\n面积 4.1k px² · 低对比边缘难贴"),
        ("malignant (106).Jpg", "极大恶性（Q4 尺度难点）\n面积 193k px² · 内部回声极不均"),
    ]

    fig = plt.figure(figsize=(13.6, 7.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 0.20], hspace=0.33, wspace=0.07)

    for j, (fn, ttl) in enumerate(top_row):
        ax = fig.add_subplot(gs[0, j])
        img = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, fn)), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        padded, pl, pt = pad_to_aspect(img, 4.0 / 3.0)
        g = gt_records[fn]["gts"][0]
        gx1, gy1, gx2, gy2 = xywh_norm_to_xyxy_px(g["bbox"], W, H)
        ax.imshow(padded)
        ax.add_patch(mpatches.Rectangle(
            (gx1 + pl, gy1 + pt), gx2 - gx1, gy2 - gy1,
            lw=2.1, edgecolor="#22C55E", facecolor="none", ls="-",
        ))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(C_NAVY)
            sp.set_linewidth(1.4)
        ax.set_title(ttl, fontsize=8.4, fontweight="bold", color=C_NAVY, pad=5)

    for j, (fn, ttl) in enumerate(bot_row):
        ax = fig.add_subplot(gs[1, j])
        img = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, fn)), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        g = gt_records[fn]["gts"][0]
        gx1, gy1, gx2, gy2 = xywh_norm_to_xyxy_px(g["bbox"], W, H)
        gw, gh = gx2 - gx1, gy2 - gy1
        gcx, gcy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
        side = max(max(gw, gh) * 2.55, 175.0)
        cx1, cx2 = int(max(0, round(gcx - side * 0.50))), int(min(W, round(gcx + side * 0.50)))
        cy1, cy2 = int(max(0, round(gcy - side * 0.38))), int(min(H, round(gcy + side * 0.62)))
        crop = img[cy1:cy2, cx1:cx2]
        padded, pl, pt = pad_to_aspect(crop, 4.0 / 3.0)
        ax.imshow(padded)
        col = "#EF4444" if g["cls"] == 1 else "#38BDF8"
        ax.add_patch(mpatches.Rectangle(
            (gx1 - cx1 + pl, gy1 - cy1 + pt), gw, gh,
            lw=2.2, edgecolor=col, facecolor="none", ls="--",
        ))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(C_CRIMSON if g["cls"] == 1 else C_TEAL)
            sp.set_linewidth(1.5)
        ax.set_title(ttl, fontsize=8.4, fontweight="bold", color=C_CRIMSON if g["cls"] == 1 else C_TEAL, pad=5)

    # Bottom unified scoring weight & legend strip (synced with Slide 2 of latest PPT!)
    ax_bar = fig.add_subplot(gs[2, :])
    ax_bar.set_xlim(0, 100)
    ax_bar.set_ylim(0, 10)
    ax_bar.axis("off")

    # Legend strip on top half of bottom band
    leg_items = [
        (3.0, "#22C55E", "-", "上排绿实线：多机型全幅真实标注 GT"),
        (36.0, "#38BDF8", "--", "下排蓝虚线：良性结节局部放大 ROI"),
        (69.0, "#EF4444", "--", "下排红虚线：恶性结节与声影/尺度难点 ROI"),
    ]
    for lx, lcol, lls, ltxt in leg_items:
        ax_bar.plot([lx, lx + 2.8], [8.2, 8.2], color=lcol, ls=lls, lw=2.4)
        ax_bar.text(lx + 3.5, 8.2, ltxt, va="center", ha="left", fontsize=8.4, fontweight="bold", color="#1E293B")

    # Official 75 / 15 / 10 scoring weight bar
    ax_bar.text(0.2, 3.0, "官方评分权重：", va="center", ha="left", fontsize=8.5, fontweight="bold", color=C_NAVY)
    x0 = 11.8
    bar_w = 87.8
    segs = [
        (0.75 * bar_w, C_NAVY, "75%  mAP@50:95（极高 IoU 边界贴合核心：偏数像素即重挫 AP@90/95）", "white"),
        (0.15 * bar_w, C_TEAL, "15%  mAP@50", "white"),
        (0.10 * bar_w, C_CRIMSON, "10% 恶性AP@50", "white"),
    ]
    cur = x0
    for sw, scol, stxt, tcol in segs:
        rect = mpatches.FancyBboxPatch(
            (cur + 0.25, 0.7), sw - 0.5, 4.6,
            boxstyle="round,pad=0.1,rounding_size=0.45",
            facecolor=scol, edgecolor="none",
        )
        ax_bar.add_patch(rect)
        ax_bar.text(cur + sw / 2, 3.0, stxt, va="center", ha="center", fontsize=8.1, fontweight="bold", color=tcol)
        cur += sw

    fig.subplots_adjust(left=0.015, right=0.985, top=0.935, bottom=0.02)
    save_jpg_from_fig(fig, os.path.join(OUT_DIR, "fig1_clinical_gallery_v3.jpg"), dpi=210, quality=93)


# =====================================================================
# Fig 2: Real-Ultrasound M6 Framework Diagram (from latest PPT SVG)
# =====================================================================
def build_fig2_framework_v3():
    """Build crisp academic paper architecture diagram embedding real ultrasound & 4-zone anatomy."""
    def b64_img(path):
        raw = open(path, "rb").read()
        return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")

    in_us = b64_img(os.path.join(PPT_V3_DIR, "images", "opt3_input_real_us.png"))
    anat_us = b64_img(os.path.join(PPT_V3_DIR, "images", "opt3_anat4zone_real_us.png"))

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="486" viewBox="50 118 1180 486" lang="zh-CN" font-family="Noto Sans CJK SC, DejaVu Sans, sans-serif">
  <defs>
    <marker id="arrow-loc" viewBox="0 0 7 6" markerWidth="7" markerHeight="6" refX="7" refY="3" markerUnits="userSpaceOnUse" orient="auto">
      <polygon points="0,0 7,3 0,6" fill="#47637E"/>
    </marker>
    <marker id="arrow-cls" viewBox="0 0 7 6" markerWidth="7" markerHeight="6" refX="7" refY="3" markerUnits="userSpaceOnUse" orient="auto">
      <polygon points="0,0 7,3 0,6" fill="#0B7285"/>
    </marker>
    <marker id="arrow-depth" viewBox="0 0 5 5" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
      <polygon points="0,0 5,2.5 0,5" fill="#E0F2FE"/>
    </marker>
    <clipPath id="clip-in">
      <rect x="72" y="193" width="114" height="125" rx="3"/>
    </clipPath>
    <clipPath id="clip-anat">
      <rect x="662" y="322" width="260" height="150" rx="4"/>
    </clipPath>
  </defs>

  <rect x="50" y="118" width="1180" height="486" fill="#FFFFFF"/>

  <g font-size="12" fill="#475569">
    <!-- Column 1: Input & Physics-Preserving -->
    <g>
      <rect x="56" y="124" width="146" height="474" rx="4" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="0.9"/>
      <rect x="56" y="124" width="146" height="3.5" fill="#475569"/>
      <text x="68" y="152" font-size="13.5" font-weight="bold" fill="#334155">输入与物理保真</text>

      <rect x="68" y="174" width="122" height="176" rx="6" fill="#0F2D52"/>
      <path d="M68 191 V180 Q68 174 74 174 H184 Q190 174 190 180 V191 Z" fill="#09192D"/>
      <text x="76" y="186" font-size="9.5" font-weight="bold" fill="#94A3B8">B-MODE RAW</text>
      <circle cx="180" cy="182.5" r="2.2" fill="#14B8A6"/>
      <image href="{in_us}" x="72" y="193" width="114" height="125" preserveAspectRatio="xMidYMid meet" clip-path="url(#clip-in)"/>
      <rect x="108" y="210" width="56" height="33" rx="3" fill="none" stroke="#5EEAD4" stroke-width="1.3" stroke-dasharray="4 3"/>
      <text x="129" y="338" text-anchor="middle" font-size="10.2" fill="#E2E8F0">真实乳腺 B 超原图</text>

      <text x="68" y="378" fill="#0F2D52" font-size="12.8" font-weight="bold">多机型多分辨率输入</text>
      <text x="68" y="396" fill="#64748B" font-size="10.8">9 种设备分辨率全覆盖</text>
      <line x1="68" y1="412" x2="190" y2="412" stroke="#CBD5E1" stroke-width="1"/>
      <text x="68" y="436" font-size="12" font-weight="bold" fill="#334155">物理保真增强</text>
      <text x="68" y="456" font-size="11" fill="#64748B">禁垂翻 / 禁 90° 旋转</text>
      <text x="68" y="474" font-size="11" fill="#64748B">保持表皮-声影拓扑</text>
      <line x1="68" y1="490" x2="190" y2="490" stroke="#CBD5E1" stroke-width="1"/>
      <text x="68" y="514" font-size="11.8" font-weight="bold" fill="#0B7285">6 视角多尺度 TTA</text>
      <text x="68" y="534" font-size="10.8" fill="#475569">{{576,640,704}} × 翻转</text>
    </g>

    <!-- Column 2: Stage 1 Localization -->
    <g>
      <rect x="224" y="124" width="388" height="474" rx="4" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.9"/>
      <rect x="224" y="124" width="388" height="3.5" fill="#0F2D52"/>
      <text x="238" y="152" font-size="13.5" font-weight="bold" fill="#0F2D52">阶段一 · 三范式四流对称认知定位（24 / 120 视角）</text>

      <!-- 4 independent streams -->
      <g font-size="11.5">
        <rect x="238" y="174" width="166" height="74" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
        <rect x="238" y="180" width="3.5" height="62" rx="1" fill="#1E40AF"/>
        <text x="251" y="196"><tspan font-size="13.2" font-weight="bold" fill="#0F2D52">流 1 · YOLOv8m</tspan><tspan x="251" dy="18.5" fill="#334155">局部 CNN · DFL 边缘</tspan><tspan x="251" dy="17.5" fill="#64748B">独立流内方差 τ²(1)</tspan></text>

        <rect x="238" y="274" width="166" height="74" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
        <rect x="238" y="280" width="3.5" height="62" rx="1" fill="#1E40AF"/>
        <text x="251" y="296"><tspan font-size="13.2" font-weight="bold" fill="#0F2D52">流 2 · RT-DETR-l</tspan><tspan x="251" dy="18.5" fill="#334155">全局注意 · 300 查询</tspan><tspan x="251" dy="17.5" fill="#64748B">独立流内方差 τ²(2)</tspan></text>

        <rect x="238" y="374" width="166" height="74" rx="6" fill="#FFFFFF" stroke="#99D5DC" stroke-width="1"/>
        <rect x="238" y="380" width="3.5" height="62" rx="1" fill="#0B7285"/>
        <text x="251" y="396"><tspan font-size="13.2" font-weight="bold" fill="#0F2D52">流 3 · D-FINE-L (S1)</tspan><tspan x="251" dy="18.5" fill="#334155">33-bin 原生 FDR 精修</tspan><tspan x="251" dy="17.5" fill="#0B7285">独立流内方差 τ²(3)</tspan></text>

        <rect x="238" y="474" width="166" height="74" rx="6" fill="#FFFFFF" stroke="#99D5DC" stroke-width="1"/>
        <rect x="238" y="480" width="3.5" height="62" rx="1" fill="#0B7285"/>
        <text x="251" y="496"><tspan font-size="13.2" font-weight="bold" fill="#0F2D52">流 4 · D-FINE-L (S2)</tspan><tspan x="251" dy="18.5" fill="#334155">独立种子去相关互补</tspan><tspan x="251" dy="17.5" fill="#0B7285">独立流内方差 τ²(4)</tspan></text>
      </g>

      <!-- Inverse variance vote -->
      <rect x="428" y="174" width="170" height="174" rx="6" fill="#FFFFFF" stroke="#0F2D52" stroke-width="1.15"/>
      <text x="441" y="204" font-size="14" font-weight="bold" fill="#0F2D52">对称逆方差加权投票</text>
      <text x="441" y="236" font-size="12.8" font-weight="bold" fill="#0F2D52">w ∝ S / (τ² + σ²_px)</text>
      <text x="441" y="254" font-size="10.6" fill="#64748B">流内抖动越大自动降权</text>
      <line x1="441" y1="266" x2="585" y2="266" stroke="#CBD5E1" stroke-width="1"/>
      <text x="441" y="290" font-size="11.8" fill="#334155">四边半收缩亚像素校准</text>
      <text x="441" y="308" font-size="10.4" fill="#64748B">Δ &lt; 0.75 px · 去重 NMS</text>
      <text x="441" y="334" font-size="12.6" font-weight="bold" fill="#0F2D52">精修框 b* &amp; s_loc</text>
      <text x="585" y="334" text-anchor="end" font-size="10.5" font-weight="bold" fill="#0B7285">→ ROI</text>

      <!-- View agreement & quality -->
      <rect x="428" y="374" width="170" height="174" rx="6" fill="#F0FAFB" stroke="#0B7285" stroke-width="1.1"/>
      <text x="441" y="404" font-size="13.8" font-weight="bold" fill="#0B7285">24 / 120 视角一致度</text>
      <text x="441" y="438" font-size="11.8" fill="#334155">零训练质量代理 <tspan font-weight="bold" fill="#0B7285">q24</tspan></text>
      <text x="441" y="466" font-size="11.8" fill="#334155">三族检测概率 <tspan font-weight="bold" fill="#0F2D52">p_det</tspan></text>
      <text x="441" y="484" font-size="9.2" fill="#64748B">YOLOv8 : RT-DETR : D-FINE = 1:1:1</text>
      <line x1="441" y1="498" x2="585" y2="498" stroke="#99D5DC" stroke-width="1"/>
      <text x="441" y="522" font-size="11.8" font-weight="bold" fill="#B42318">恶性 IoU≥0.95 翻 2.17×</text>
      <text x="441" y="538" font-size="10.4" fill="#7F1D1D">全集 Top-1 均值 IoU 0.9208</text>
    </g>

    <!-- Column 3: Stage 2 Anatomical Classification -->
    <g>
      <rect x="634" y="124" width="316" height="474" rx="4" fill="#F3FAFB" stroke="#BEE3E8" stroke-width="0.9"/>
      <rect x="634" y="124" width="316" height="3.5" fill="#0B7285"/>
      <text x="648" y="152" font-size="13.5" font-weight="bold" fill="#0B7285">阶段二 · 全图四解剖分区抗饱和判别</text>

      <rect x="648" y="174" width="288" height="72" rx="6" fill="#FFFFFF" stroke="#99D5DC" stroke-width="1"/>
      <text x="662" y="202" font-size="13.6" font-weight="bold" fill="#0F2D52">局部双视角分支（保留局部微纹理）</text>
      <text x="662" y="226" font-size="11.6" fill="#334155">ConvNeXt-S Tight (3ch) + BoxMask (4ch)</text>

      <rect x="648" y="258" width="288" height="290" rx="6" fill="#FFFFFF" stroke="#0B7285" stroke-width="1.2"/>
      <text x="662" y="284" font-size="14.5" font-weight="bold" fill="#0B7285">全图四解剖分区双主干</text>
      <text x="662" y="306" font-size="11.8" fill="#334155">ConvNeXt-S-v2 (512) + Swin-B-384 (4-ch)</text>

      <g>
        <image href="{anat_us}" x="662" y="320" width="260" height="148" preserveAspectRatio="xMidYMid meet" clip-path="url(#clip-anat)"/>
        <rect x="662" y="320" width="260" height="148" rx="4" fill="none" stroke="#0F2D52" stroke-width="1.1"/>

        <rect x="736" y="339" width="72" height="75" rx="4" fill="none" stroke="#38BDF8" stroke-width="1.6"/>
        <rect x="727" y="330" width="90" height="93" rx="6" fill="none" stroke="#5EEAD4" stroke-width="1.4" stroke-dasharray="4 3"/>
        <rect x="742" y="420" width="58" height="44" rx="3" fill="#F43F5E" fill-opacity="0.26" stroke="#FDA4AF" stroke-width="1.2" stroke-dasharray="3 2"/>
        <rect x="844" y="354" width="64" height="46" rx="4" fill="#38BDF8" fill-opacity="0.18" stroke="#E0F2FE" stroke-width="1.3" stroke-dasharray="4 3"/>
        <line x1="820" y1="377" x2="841" y2="377" stroke="#E0F2FE" stroke-width="1.2" marker-start="url(#arrow-depth)" marker-end="url(#arrow-depth)"/>

        <g font-size="10.8" font-weight="bold" fill="#FFFFFF">
          <line x1="715" y1="344" x2="736" y2="344" stroke="#38BDF8" stroke-width="1.1"/>
          <rect x="668" y="335" width="47" height="18" rx="3" fill="#0F2D52" fill-opacity="0.90"/>
          <text x="673" y="348">① 瘤内</text>

          <line x1="715" y1="384" x2="727" y2="384" stroke="#5EEAD4" stroke-width="1.1"/>
          <rect x="668" y="375" width="47" height="18" rx="3" fill="#0F2D52" fill-opacity="0.90"/>
          <text x="673" y="388">② 瘤周</text>

          <line x1="735" y1="447" x2="742" y2="447" stroke="#FDA4AF" stroke-width="1.1"/>
          <rect x="668" y="438" width="67" height="18" rx="3" fill="#0F2D52" fill-opacity="0.90"/>
          <text x="673" y="451">③ 后方声影</text>

          <line x1="876" y1="344" x2="876" y2="354" stroke="#E0F2FE" stroke-width="1.1"/>
          <rect x="840" y="326" width="72" height="18" rx="3" fill="#0F2D52" fill-opacity="0.90"/>
          <text x="876" y="339" text-anchor="middle">④ 同深参考</text>
        </g>
      </g>

      <text x="662" y="492" font-size="11.3" fill="#334155">差值特征 + 3D 几何先验 · LS=0.08 + 流形 Mixup</text>
      <line x1="662" y1="504" x2="922" y2="504" stroke="#99D5DC" stroke-width="1"/>
      <text x="662" y="528" font-size="12.4" font-weight="bold" fill="#0B7285">极端饱和 72–93% → 0.8%  ·  AUC 0.9769</text>
    </g>

    <!-- Column 4: Fusion & Safety Calibration -->
    <g>
      <rect x="974" y="124" width="250" height="474" rx="4" fill="#FCF9F9" stroke="#E8D5D5" stroke-width="0.9"/>
      <rect x="974" y="124" width="250" height="3.5" fill="#B42318"/>
      <text x="988" y="152" font-size="13.5" font-weight="bold" fill="#B42318">跨阶段融合 · 安全校准输出</text>

      <rect x="988" y="174" width="222" height="92" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
      <text x="1002" y="203" font-size="14" font-weight="bold" fill="#0F2D52">60 : 40 跨阶段概率融合</text>
      <text x="1002" y="232" font-size="13" font-weight="bold" fill="#0F2D52">p_f = 0.60 p_det + 0.40 p_s2</text>
      <text x="1002" y="253" font-size="10.6" fill="#64748B">主类 c* = I(p_f ≥ 0.50)</text>

      <rect x="988" y="290" width="222" height="122" rx="6" fill="#FFFFFF" stroke="#B42318" stroke-width="1.1"/>
      <text x="1002" y="320" font-size="14" font-weight="bold" fill="#0F2D52">工作点安全尾部校准</text>
      <text x="1002" y="348" font-size="11.8" fill="#334155">乘性融合 √q24 · 后验幂 β = 0.75</text>
      <text x="1002" y="375" font-size="11.8" font-weight="bold" fill="#B42318">次类封顶 &lt; 0.25 · 工作点零误检</text>
      <text x="1002" y="396" font-size="10.5" fill="#64748B">尾部连续保序，严格单类同步跃升</text>

      <rect x="988" y="436" width="222" height="112" rx="6" fill="#0F2D52"/>
      <rect x="988" y="436" width="222" height="4" rx="2" fill="#14B8A6"/>
      <text x="1002" y="464" font-size="12.5" font-weight="bold" fill="#5EEAD4">M6 (Ours) 最终定位与分类输出</text>
      <text x="1002" y="500" font-size="20" font-weight="bold" fill="#FFFFFF">五折 OOF  85.844</text>
      <text x="1002" y="528" font-size="11.2" fill="#CBD5E1">mAP@50:95 0.8257 · 1Cls 80.506</text>
    </g>

    <!-- Clean Routing Connectors -->
    <g fill="none" stroke="#47637E" stroke-width="1.4">
      <path d="M190 510 H212 V211"/>
      <path d="M212 211 H238" marker-end="url(#arrow-loc)"/>
      <path d="M212 311 H238" marker-end="url(#arrow-loc)"/>
      <path d="M212 411 H238" marker-end="url(#arrow-loc)"/>
      <path d="M212 510 H238" marker-end="url(#arrow-loc)"/>
      <path d="M404 211 H416 V510 H404 M404 311 H416 M404 411 H416"/>
      <path d="M416 248 H428" marker-end="url(#arrow-loc)"/>
      <path d="M416 446 H428" marker-end="url(#arrow-loc)"/>
      <path d="M598 326 H625 V210 H648" marker-end="url(#arrow-loc)"/>
      <path d="M625 284 H648" marker-end="url(#arrow-loc)"/>
      <path d="M598 468 H617 V566 H958 V238 H988" marker-end="url(#arrow-loc)"/>
      <path d="M1099 266 V290" marker-end="url(#arrow-loc)"/>
      <path d="M1099 412 V436" marker-end="url(#arrow-loc)"/>
    </g>
    <g fill="none" stroke="#0B7285" stroke-width="1.4">
      <path d="M936 210 H946 V402 H936"/>
      <path d="M946 210 H988" marker-end="url(#arrow-cls)"/>
      <path d="M513 548 V584 H968 V348 H988" stroke-dasharray="6 3" marker-end="url(#arrow-cls)"/>
    </g>
    <g font-size="11" font-weight="bold">
      <text x="953" y="226" fill="#0B7285">p_s2</text>
      <text x="646" y="579" fill="#47637E">p_det</text>
      <text x="524" y="579" fill="#0B7285">q24</text>
    </g>
  </g>
</svg>
"""
    svg_path = os.path.join(OUT_DIR, "fig2_framework_v3.svg")
    png_path = os.path.join(OUT_DIR, "fig2_framework_v3.png")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg)
    cairosvg.svg2png(url=svg_path, write_to=png_path, output_width=2360)
    print(f"[Saved] {png_path} ({os.path.getsize(png_path):,}B)")


# =====================================================================
# Fig 3: Baselines -> M6 Progression & High-IoU AP Curves (Polished)
# =====================================================================
def build_fig3_progression_v3(gt_records, pm_y11m, pm_yv8m, pm_rtdetr, pm_dfine, e2, e5):
    e3a_ref = e5["references"]["E3a_SymEpistemic_VV"]["cmSafeDual_beta0.75"]["ult"]
    e3c_ref = e5["references"]["E3c_NestedOOF_BiasCalib_SymEpistemic_lam0.5"]["cmSafeDual_beta0.75"]["ult"]
    e4_ref = e5["references"]["E4v2_Champion"]["cmSafeDual_beta0.75"]["ult"]
    r5_ref = e5["references"]["BASE_R5ab"]["cmSafeDual_beta1.0"]["ult"]
    e5_champ = e5["detection"]["E5a_4Stream_SepSeeds_SymEpistemic_BiasCalib_lam0.5"]["Det60_All4S2_40_q24"]["cmSafeDual_beta0.75"]["ult"]
    e2_ult = e2["variants"]["E2_Decoupled_VarVoting_R5abSeed_Tri18v_q18_beta0.75_cmSafe"]["ult"]

    u_y11m = eval_ultralytics_native(gt_records, pm_y11m)
    u_yv8m = eval_ultralytics_native(gt_records, pm_yv8m)
    u_rtd = eval_ultralytics_native(gt_records, pm_rtdetr)
    u_df = eval_ultralytics_native(gt_records, pm_dfine)

    stages = [
        "B1\nYOLO11m", "B2\nYOLOv8m", "B3\nD-FINE-L", "B4\nRT-DETR-l",
        "M1\n双范式", "M2\n+D-FINE", "M3\n+对称投票", "M4\n+亚像素", "M5\n+四分区", "M6 (Ours)\n四流完整",
    ]
    scores = [
        u_y11m["score_100"], u_yv8m["score_100"], u_df["score_100"], u_rtd["score_100"],
        r5_ref["score_100"], e2_ult["score_100"], e3a_ref["score_100"], e3c_ref["score_100"],
        e4_ref["score_100"], e5_champ["score_100"],
    ]
    map95 = [
        u_y11m["mAP50_95"] * 100, u_yv8m["mAP50_95"] * 100, u_df["mAP50_95"] * 100, u_rtd["mAP50_95"] * 100,
        r5_ref["mAP50_95"] * 100, e2_ult["mAP50_95"] * 100, e3a_ref["mAP50_95"] * 100, e3c_ref["mAP50_95"] * 100,
        e4_ref["mAP50_95"] * 100, e5_champ["mAP50_95"] * 100,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=240, gridspec_kw={"width_ratios": [1.26, 1.0]})
    x = np.arange(len(stages))
    colors = ["#94A3B8", "#64748B", "#4B6B94", "#2F5E8E", "#0EA5E9", "#0891B2", C_TEAL, C_DARK_TEAL, "#1D4ED8", C_NAVY]
    ax1.bar(x, scores, width=0.62, color=colors, edgecolor="#1E293B", linewidth=0.75, zorder=3)
    ax1.plot(x, map95, color=C_CRIMSON, marker="o", linewidth=2.2, markersize=5.8, label="mAP@50:95 (×100, 占 75% 权重)", zorder=5)

    ax1.axvline(3.5, color="#94A3B8", linestyle="--", lw=1.0, zorder=2)
    ax1.text(1.5, 89.0, "主流单阶段基线 (B1–B4)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#475569")

    for bi, (s, m) in enumerate(zip(scores, map95)):
        fw = "bold" if bi in (0, 3, 4, 9) else "semibold"
        col_t = C_CRIMSON if bi == 9 else "#0F172A"
        ax1.text(bi, s + 0.55, f"{s:.2f}", ha="center", va="bottom", fontsize=7.8 if bi < 9 else 8.6, fontweight=fw, color=col_t)
        # Spaced clean callouts (avoid B3/B4 collision by labeling B1, B3, M1, M3, M6 cleanly)
        if bi in (0, 2, 4, 6, 9):
            ax1.text(
                bi, m - 1.55, f"{m:.1f}%", ha="center", va="top", fontsize=7.2, fontweight="bold", color="#FFFFFF",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=C_CRIMSON, edgecolor="none", alpha=0.92), zorder=6,
            )

    ax1.annotate("", xy=(9.0, 88.2), xytext=(4.0, 88.2), arrowprops=dict(arrowstyle="<->", color=C_TEAL, lw=1.5))
    ax1.text(
        6.5, 88.7, "M1 → M6 逐模块净增 +1.80 分（5/5 折全胜）",
        ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=C_DARK_TEAL,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDFA", edgecolor=C_TEAL, lw=0.75),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=7.5)
    ax1.set_ylim(60, 92.5)
    ax1.set_ylabel("官方百分制总分 / mAP@50:95 (%)", fontsize=9.2, fontweight="bold")
    ax1.set_title(
        f"(a) 单阶段基线与逐模块演进（M6 较 B4 +{e5_champ['score_100'] - u_rtd['score_100']:.2f} / 较 B1 +{e5_champ['score_100'] - u_y11m['score_100']:.2f}）",
        fontsize=9.6, fontweight="bold", pad=10,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax1.legend(loc="lower right", frameon=True, fontsize=7.8, facecolor="white", framealpha=0.96)
    ax1.text(
        0.015, 0.06, "严格单框 1Cls：B4 73.75 → M1 78.93 → M6 80.51 (+6.75)",
        transform=ax1.transAxes, fontsize=7.4, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.75),
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Exact FP32 IoU 0.50..0.95 AP curves
    thrs, ap_b1, *_ = compute_ap_curve_10(gt_records, pm_y11m)
    _, ap_b4, *_ = compute_ap_curve_10(gt_records, pm_rtdetr)
    t_keys = [f"{t:.2f}" for t in thrs]
    m1_all = np.array([r5_ref["ap_by_iou"][tk]["overall"] for tk in t_keys])
    m1_mal = np.array([r5_ref["ap_by_iou"][tk]["malignant"] for tk in t_keys])
    m6_all = np.array([e5_champ["ap_by_iou"][tk]["overall"] for tk in t_keys])
    m6_mal = np.array([e5_champ["ap_by_iou"][tk]["malignant"] for tk in t_keys])

    ax2.plot(thrs, ap_b1.mean(axis=0), "--o", color=C_GRAY, lw=1.6, ms=4.4, label=f"B1 YOLO11m 总 mAP ({ap_b1.mean():.3f})")
    ax2.plot(thrs, ap_b4.mean(axis=0), "-s", color=C_BLUE, lw=1.8, ms=4.8, label=f"B4 RT-DETR-l 总 mAP ({ap_b4.mean():.3f})")
    ax2.plot(thrs, m1_all, "-^", color=C_AMBER, lw=2.0, ms=5.2, label=f"M1 双范式总 mAP ({m1_all.mean():.3f})")
    ax2.plot(thrs, m6_all, "-D", color=C_CRIMSON, lw=2.5, ms=5.8, label=f"M6 本文完整总 mAP ({m6_all.mean():.3f})")
    ax2.plot(thrs, m1_mal, ":^", color="#B45309", lw=1.6, ms=4.4, alpha=0.88, label=f"M1 恶性 AP ({m1_mal.mean():.3f})")
    ax2.plot(thrs, m6_mal, "-o", color=C_TEAL, lw=2.3, ms=5.2, label=f"M6 恶性 AP ({m6_mal.mean():.3f})")

    ax2.fill_between(thrs, m1_all, m6_all, color=C_CRIMSON, alpha=0.13)
    ax2.fill_between(thrs, m1_mal, m6_mal, color=C_TEAL, alpha=0.15)

    i90, i95 = 8, 9
    ax2.annotate(
        f"总 AP@90: {m1_all[i90]:.3f} → {m6_all[i90]:.3f}\n(+{(m6_all[i90]-m1_all[i90])*100:.1f} pp vs M1)",
        xy=(0.90, m6_all[i90]), xytext=(0.64, 0.72),
        fontsize=7.7, fontweight="bold", color=C_CRIMSON,
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.7),
    )
    ax2.annotate(
        f"恶性 AP@90: {m1_mal[i90]:.3f} → {m6_mal[i90]:.3f} (+{(m6_mal[i90]-m1_mal[i90])*100:.1f} pp)\n"
        f"恶性 AP@95: {m1_mal[i95]:.3f} → {m6_mal[i95]:.3f} ({m6_mal[i95]/max(m1_mal[i95], 1e-6):.2f}×)",
        xy=(0.90, m6_mal[i90]), xytext=(0.525, 0.44),
        fontsize=7.6, fontweight="bold", color=C_DARK_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_DARK_TEAL, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor=C_TEAL, lw=0.75),
    )

    ax2.set_xlabel("IoU 匹配阈值", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("检测平均精度 AP / mAP", fontsize=9.2, fontweight="bold")
    ax2.set_title("(b) 逐 IoU 阈值总 mAP 与恶性 AP 跃升（高阈值突破）", fontsize=9.8, fontweight="bold", pad=10)
    ax2.set_xticks(thrs)
    ax2.set_xticklabels([f"{t:.2f}" for t in thrs], fontsize=7.8)
    ax2.set_ylim(0.0, 1.04)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", frameon=True, fontsize=7.3, facecolor="white", framealpha=0.96)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.8)
    out_p = os.path.join(OUT_DIR, "fig3_progression_v3.png")
    plt.savefig(out_p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_p} ({os.path.getsize(out_p):,}B)")


# =====================================================================
# Fig 4: Controlled Ablations Forest Plot & 4-Stream Mechanism
# =====================================================================
def build_fig4_ablations_v3(e1, e2, e3, e4, e5):
    BASE = "BASE_R5ab"
    E2_PREFIX = "E2_Decoupled_VarVoting_R5abSeed_Tri18v"
    E3A = "E3a_SymEpistemic_VV"
    E3C = "E3c_NestedOOF_BiasCalib_SymEpistemic_lam0.5"
    BETA075 = "cmSafeDual_beta0.75"
    BETA1 = "cmSafeDual_beta1.0"

    def coco_c(res, ref):
        st = res["comparisons"][ref]["score_100"]
        return float(st["delta_coco"]), float(st["ci95"][0]), float(st["ci95"][1])

    def e5_c(res, ref):
        st = res["comparisons"][ref]["coco"]["score_100"]
        return float(st["delta"]), float(st["ci95"][0]), float(st["ci95"][1])

    edge_k = [k for k in e3["variants"] if k.endswith("_EdgeContrast_Blend")][0]
    e1b_mid, e1b_lo, e1b_hi = coco_c(e1["variants"]["E1b_1_Logits+BoundaryUnc_C=0.1"], BASE)
    e1p_mid, e1p_lo, e1p_hi = coco_c(e1["variants"]["E1c_4_DecoupledRankPower_beta=0.75"], BASE)
    e2_mid, e2_lo, e2_hi = coco_c(e2["variants"][E2_PREFIX + "_q18_beta0.75_cmSafe"], BASE)
    e3a_mid, e3a_lo, e3a_hi = coco_c(e3["variants"][E3A][BETA075], E2_PREFIX + "_q18_beta0.75")
    e3b_mid, e3b_lo, e3b_hi = coco_c(e3["variants"]["E3b_Zoom_Replace_Q1only"][BETA075], E2_PREFIX + "_q18_beta0.75")
    e3c1_mid, e3c1_lo, e3c1_hi = coco_c(e3["variants"][edge_k][BETA075], E2_PREFIX + "_q18_beta0.75")
    e3c2_mid, e3c2_lo, e3c2_hi = coco_c(e3["variants"][E3C][BETA075], E2_PREFIX + "_q18_beta0.75")
    eva_mid, eva_lo, eva_hi = coco_c(e4["detection"][E3C]["E4b_EVA02_ReplaceS2"][BETA075], f"{E3C}/{BETA075}")
    e5z_mid, e5z_lo, e5z_hi = e5_c(
        e5["detection"]["E5a_4Stream_SepSeeds_SymEpistemic"]["Det60_All4S2_40"][BETA075],
        f"{E3A}/{BETA075}",
    )
    e5c_mid, e5c_lo, e5c_hi = e5_c(
        e5["detection"]["E5a_4Stream_SepSeeds_SymEpistemic_BiasCalib_lam0.5"]["Det60_All4S2_40_q24"][BETA075],
        f"{BASE}/{BETA1}",
    )

    items = [
        ("M6 本文完整四流分流 (vs M1)", e5c_mid, e5c_lo, e5c_hi, C_NAVY, "采纳 (5/5折)"),
        ("M6-0 四流分流零参版 (vs M3)", e5z_mid, e5z_lo, e5z_hi, C_GREEN, "采纳 (零参数)"),
        ("M4 嵌套四边半收缩标定 (vs M2)", e3c2_mid, e3c2_lo, e3c2_hi, C_TEAL, "采纳 (5/5折)"),
        ("M3 对称认知方差投票 (vs M2)", e3a_mid, e3a_lo, e3a_hi, C_TEAL, "采纳 (5/5折)"),
        ("M2 引入 D-FINE-L 范式 (vs M1)", e2_mid, e2_lo, e2_hi, C_BLUE, "采纳 (5/5折)"),
        ("后验幂指数 β=0.75 (vs M1)", e1p_mid, e1p_lo, e1p_hi, C_SKY, "采纳 (零参数)"),
        ("N5 梯度边缘框优选 (vs M2)", e3c1_mid, e3c1_lo, e3c1_hi, C_AMBER, "舍弃 (CI跨零)"),
        ("N4 小结节局部放大裁剪 (vs M2)", e3b_mid, e3b_lo, e3b_hi, C_CRIMSON, "舍弃 (失深度参考)"),
        ("N2 合成抖动学习 IoU-Net", -0.365, -0.623, -0.130, C_CRIMSON, "舍弃 (显著掉分)"),
        ("N3 边界不确定性元分类器 (vs M1)", e1b_mid, e1b_lo, e1b_hi, C_CRIMSON, "舍弃 (小样本过拟合)"),
        ("N6 纯 ViT EVA-02 替换 (vs M4)", eva_mid, eva_lo, eva_hi, C_CRIMSON, "舍弃 (欠收敛)"),
        ("N1 二级 ROI 框回归精修", -1.279, -2.009, -0.583, C_CRIMSON, "舍弃 (0/5折)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=240, gridspec_kw={"width_ratios": [1.34, 1.0]})
    y = np.arange(len(items))[::-1]
    ax1.axvline(0.0, color="#1E293B", linestyle="--", lw=1.15, zorder=2)
    ax1.axhspan(5.5, 11.7, color="#F0FDFA", alpha=0.58, zorder=0)
    ax1.axhspan(-0.6, 5.5, color="#FEF2F2", alpha=0.58, zorder=0)
    ax1.axhline(5.5, color="#94A3B8", linestyle="-", lw=0.85, zorder=1)

    for yi, (lbl, mid, lo, hi, col, tag) in zip(y, items):
        ax1.errorbar(
            mid, yi, xerr=[[max(mid - lo, 0.0)], [max(hi - mid, 0.0)]], fmt="o",
            color=col, ecolor=col, elinewidth=2.2, capsize=4.0, markersize=6.2, zorder=4,
        )
        if mid >= 0:
            ax1.text(hi + 0.08, yi, f"{mid:+.2f} {tag}", va="center", ha="left", fontsize=7.6, fontweight="bold", color=col)
        else:
            ax1.text(lo - 0.08, yi, f"{tag} {mid:+.2f}", va="center", ha="right", fontsize=7.6, fontweight="bold", color=col)

    ax1.set_yticks(y)
    ax1.set_yticklabels([it[0] for it in items], fontsize=8.1)
    ax1.set_xlim(-3.45, 4.05)
    ax1.set_ylim(-0.6, 11.7)
    ax1.set_xlabel("相对冻结对照的 625 组配对 Bootstrap ΔCOCO 分 (95% CI)", fontsize=8.9, fontweight="bold")
    ax1.set_title("(a) 文献驱动正/负向受控消融与统计门禁裁决", fontsize=9.8, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    geo_e5 = e5["geometry"]
    labels_b = ["M1\n双范式", "M2\n+D-FINE", "M3\n+对称投票", "M4\n+亚像素", "双种子\n合池融合", "M6 (Ours)\n四流分流"]
    all95 = [
        150, 174, 186, 206,
        geo_e5["E5a_Bal3Fam_DF12v_SymEpistemic_BiasCalib_lam0.5"]["top_localization"]["overall"]["iou_thresholds"]["0.95"]["count"],
        geo_e5["E5a_4Stream_SepSeeds_SymEpistemic_BiasCalib_lam0.5"]["top_localization"]["overall"]["iou_thresholds"]["0.95"]["count"],
    ]
    mal95 = [
        18, 25, 31, 31,
        geo_e5["E5a_Bal3Fam_DF12v_SymEpistemic_BiasCalib_lam0.5"]["top_localization"]["malignant"]["iou_thresholds"]["0.95"]["count"],
        geo_e5["E5a_4Stream_SepSeeds_SymEpistemic_BiasCalib_lam0.5"]["top_localization"]["malignant"]["iou_thresholds"]["0.95"]["count"],
    ]
    all95_pct = [100.0 * v / 637.0 for v in all95]
    mal95_pct = [100.0 * v / 138.0 for v in mal95]

    xb = np.arange(len(labels_b))
    w_b = 0.36
    ax2.bar(xb - w_b / 2, all95_pct, width=w_b, color=C_NAVY, edgecolor="#0F172A", lw=0.6, label="全集 Top-1 IoU≥0.95 占比 (n=637)", zorder=3)
    ax2.bar(xb + w_b / 2, mal95_pct, width=w_b, color=C_TEAL, edgecolor="#0F172A", lw=0.6, label="恶性 Top-1 IoU≥0.95 占比 (n=138)", zorder=3)
    ax2.bar(xb[-1] + w_b / 2, mal95_pct[-1], width=w_b, color=C_CRIMSON, edgecolor="#7F1D1D", lw=1.0, zorder=4)

    for xi, (ap_v, ac, mp_v, mc) in enumerate(zip(all95_pct, all95, mal95_pct, mal95)):
        ax2.text(xi - w_b / 2 - 0.02, ap_v + 0.8, f"{ap_v:.1f}%\n({ac})", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_NAVY)
        ax2.text(xi + w_b / 2 + 0.04, mp_v + 0.8, f"{mp_v:.1f}%\n({mc})", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_CRIMSON if xi == 5 else C_DARK_TEAL)

    ax2.text(
        0.03, 0.96,
        "四流独立分流机理（M6 分流 vs 双种子合池）：\n"
        "• 合池将跨种子偏移计入 τ²，误降可靠流权重 (85.538)\n"
        "• M6 独立估计 τ²，同公式 +0.291 / 含 q24 +0.306 (85.844)\n"
        "• 恶性 IoU≥0.95 达 39/138 (28.3%)，较 M1 翻倍 (2.17×)",
        transform=ax2.transAxes, fontsize=7.6, va="top", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.8),
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=7.9)
    ax2.set_ylim(0, 49.0)
    ax2.set_ylabel("超高精度定位比例 IoU ≥ 0.95 (%)", fontsize=8.9, fontweight="bold")
    ax2.set_title("(b) 超高阈值边界贴合与四流独立分流增益实证", fontsize=9.8, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax2.legend(loc="lower right", frameon=True, fontsize=7.6, facecolor="white", framealpha=0.96)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.8)
    out_p = os.path.join(OUT_DIR, "fig4_ablations_v3.png")
    plt.savefig(out_p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_p} ({os.path.getsize(out_p):,}B)")


# =====================================================================
# Fig 5: Stage-2 Anti-Saturation & Posterior Calibration
# =====================================================================
def build_fig5_stage2_calibration_v3(e4v2, gt_records):
    m = e4v2["classification"]["E3c_NestedOOF_BiasCalib_SymEpistemic_lam0.5"]["metrics"]
    models = [
        "BoxMask\n(局部 4-ch)", "Tight\n(局部 3-ch)", "EVA-02\n(纯 ViT)", "全图四区\n(未抗饱和)",
        "CNX-4Z\n(抗饱和512)", "SwinB-4Z\n(抗饱和384)", "四区双主干\n(抗饱和融合)",
    ]
    ext_rates = [
        m["p_mask_old"]["fraction_abs_logit_ge_4_2"] * 100,
        m["p_tight_old"]["fraction_abs_logit_ge_4_2"] * 100,
        55.4,
        m["p_e4a_v1"]["fraction_abs_logit_ge_4_2"] * 100,
        m["p_e4v2a_cnx"]["fraction_abs_logit_ge_4_2"] * 100,
        m["p_e4v2b_swin"]["fraction_abs_logit_ge_4_2"] * 100,
        m["p_e4v2ab_mean"]["fraction_abs_logit_ge_4_2"] * 100,
    ]
    aucs = [
        m["p_mask_old"]["roc_auc"],
        m["p_tight_old"]["roc_auc"],
        0.9465,
        m["p_e4a_v1"]["roc_auc"],
        m["p_e4v2a_cnx"]["roc_auc"],
        m["p_e4v2b_swin"]["roc_auc"],
        m["p_e4v2ab_mean"]["roc_auc"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.55), dpi=240, gridspec_kw={"width_ratios": [1.18, 1.0]})
    x = np.arange(len(models))
    b_cols = [C_CRIMSON, "#DC2626", C_GRAY, C_AMBER, C_SKY, C_TEAL, C_GREEN]
    ax1.bar(x, ext_rates, width=0.56, color=b_cols, edgecolor="#1E293B", lw=0.7, alpha=0.88, label="极端饱和占比 |logit| ≥ 4.2 (%)", zorder=3)
    for xi, ev in enumerate(ext_rates):
        ax1.text(xi, ev + 2.0, f"{ev:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=b_cols[xi])

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=7.8)
    ax1.set_ylim(0, 113)
    ax1.set_ylabel("极端过自信比例 |logit| ≥ 4.2 (%)", fontsize=8.9, fontweight="bold", color=C_CRIMSON)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, aucs, "-D", color=C_NAVY, lw=2.3, ms=5.8, label="独立 ROC-AUC (同框匹配队列)", zorder=6)
    for xi, av in enumerate(aucs):
        off = -0.0068 if xi in (1, 2) else 0.0046
        va = "bottom" if off > 0 else "top"
        ax1_r.text(
            xi, av + off, f"{av:.4f}", ha="center", va=va, fontsize=7.4, fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#CBD5E1", alpha=0.94),
        )
    ax1_r.set_ylim(0.925, 0.993)
    ax1_r.set_ylabel("二阶段独立 ROC-AUC", fontsize=8.9, fontweight="bold", color=C_NAVY)
    ax1_r.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=7.6, facecolor="white", framealpha=0.96)
    ax1.set_title("(a) 全图四解剖分区双主干抑制过自信饱和与区分度跃升", fontsize=9.7, fontweight="bold", pad=10)

    # Panel B: Real OOF Top-1 probability distribution
    geom = pickle.loads(open(os.path.join(ROOT, "outputs", "r6_e5a", "geometry_e5a.pkl"), "rb").read())
    items = geom["variants"]["E5a_4Stream_SepSeeds_SymEpistemic_BiasCalib_lam0.5"]
    top_by_fn = {}
    for it in items:
        fn = it["filename"]
        if fn not in top_by_fn or it["s_loc"] > top_by_fn[fn]["s_loc"]:
            top_by_fn[fn] = it

    s2_all = {br: {} for br in ("tight", "mask", "cnx", "swin")}
    for fold in range(5):
        shard = pickle.loads(open(os.path.join(ROOT, "outputs", "r6_e5a", f"s2_e5a_fold_{fold}.pkl"), "rb").read())
        for br in s2_all:
            s2_all[br].update(shard["scores"][br])

    p_old_list, p_new_list = [], []
    for fn, it in sorted(top_by_fn.items()):
        bx = tuple(round(float(v), 8) for v in it["ref_bbox"])
        key = (fn, bx)
        if key not in s2_all["tight"]:
            cand_keys = [k for k in s2_all["tight"] if k[0] == fn]
            if not cand_keys:
                continue
            key = min(cand_keys, key=lambda k: sum(abs(a - b) for a, b in zip(k[1], it["ref_bbox"])))
        p_old_list.append(0.5 * (float(s2_all["tight"][key]) + float(s2_all["mask"][key])))
        p_new_list.append(0.5 * (float(s2_all["cnx"][key]) + float(s2_all["swin"][key])))

    bins = np.linspace(0.0, 1.0, 21)
    ax2.hist(np.array(p_old_list), bins=bins, alpha=0.54, color=C_CRIMSON, edgecolor="#7F1D1D", lw=0.65,
             label="传统局部裁剪 (Tight+BoxMask, 极值堆叠)")
    ax2.hist(np.array(p_new_list), bins=bins, alpha=0.68, color=C_TEAL, edgecolor="#115E59", lw=0.75,
             label="全图四解剖分区双主干 (平滑校准)")
    ax2.axvline(0.50, color="#1E293B", linestyle="--", lw=1.0)
    ax2.set_yscale("log")
    ax2.set_ylim(0.8, 720)
    ax2.set_xlabel("二阶段输出恶性概率 p_s2（637 例 Top-1 折外预测）", fontsize=8.9, fontweight="bold")
    ax2.set_ylabel("样本频数（对数坐标）", fontsize=8.9, fontweight="bold")
    ax2.set_title("(b) 二阶段恶性概率分布对比（彻底消除 0/1 极端尖峰）", fontsize=9.7, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper center", frameon=True, fontsize=7.8, facecolor="white", framealpha=0.96)
    ax2.text(
        0.50, 0.50,
        "抗饱和配方核心收益：\n"
        "• LogLoss: 0.4237 (BoxMask) → 0.1781 (四区双主干)\n"
        "• 极端过自信 (|logit|≥4.2): 72.1%–93.4% → 0.8%\n"
        "• 严格单框 1Cls: M1 78.933 → M6 80.506 (+1.573, p=0.0196)",
        transform=ax2.transAxes, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=C_TEAL, lw=0.85),
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.0)
    out_p = os.path.join(OUT_DIR, "fig5_stage2_calibration_v3.png")
    plt.savefig(out_p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_p} ({os.path.getsize(out_p):,}B)")


# =====================================================================
# Fig 6: PR Curves + Best-F1 CM (Error Breakdown) + Cross-Resolution
# =====================================================================
def build_fig6_multidim_eval_v3(gt_records, pm_r6, e5):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 4.35), dpi=240, gridspec_kw={"width_ratios": [1.04, 0.96, 1.28]})

    champ = e5["detection"]["E5a_4Stream_SepSeeds_SymEpistemic_BiasCalib_lam0.5"]["Det60_All4S2_40_q24"]["cmSafeDual_beta0.75"]
    _, ap, p_c, r_c, x_conf, prec_v = compute_ap_curve_10(gt_records, pm_r6)
    px = np.linspace(0, 1, prec_v.shape[1])
    ax1.plot(px, prec_v[0], color=C_BLUE, lw=2.3, label=f"良性 Benign (AP@50={champ['ult']['ben_AP50']:.4f})")
    ax1.plot(px, prec_v[1], color=C_CRIMSON, lw=2.3, label=f"恶性 Malignant (AP@50={champ['ult']['mal_AP50']:.4f})")
    ax1.plot(px, prec_v.mean(axis=0), "--", color=C_NAVY, lw=1.9, label=f"两类均值 mAP@50={champ['ult']['mAP50']:.4f}")
    ax1.fill_between(px, 0, prec_v[1], color=C_CRIMSON, alpha=0.06)
    ax1.set_xlabel("召回率 Recall", fontsize=8.9, fontweight="bold")
    ax1.set_ylabel("精确率 Precision", fontsize=8.9, fontweight="bold")
    ax1.set_title("(a) M6 (Ours) 折外 PR 曲线 (IoU=0.50)", fontsize=9.7, fontweight="bold", pad=8)
    ax1.set_xlim(0, 1.02)
    ax1.set_ylim(0, 1.04)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    cm = np.array(champ["cm_best_f1"])
    ax2.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["真值:良性", "真值:恶性", "真值:背景"], fontsize=8.2)
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(["预测:良性", "预测:恶性", "预测:漏检"], fontsize=8.2)
    col_sums = cm.sum(axis=0)
    for r in range(3):
        for c in range(3):
            v = cm[r, c]
            col = "white" if v > cm.max() * 0.45 else "#0F172A"
            pct = 100.0 * v / col_sums[c] if col_sums[c] > 0 else 0.0
            txt = f"{v}\n({pct:.1f}%)" if c < 2 else str(v)
            ax2.text(c, r, txt, ha="center", va="center", fontsize=9.6 if c < 2 else 10.6, fontweight="bold", color=col)
    # Highlight 18 box-accurate benign-looking malignant cell cleanly
    ax2.add_patch(mpatches.Rectangle((0.5, -0.5), 1.0, 1.0, fill=False, edgecolor=C_AMBER, lw=2.0, ls="--"))
    tau = champ["ult"]["best_f1_conf"]
    ax2.set_title(f"(b) Best-F1 混淆矩阵 (τ={tau:.3f})", fontsize=9.7, fontweight="bold", pad=8)
    ax2.set_xlabel("恶性背景误检=0 · 仅 1 例漏定 · 18 例框准判良", fontsize=7.6, fontweight="bold", color=C_NAVY)

    # Panel C: Cross-Resolution Localization + Delta Badges
    rows = list(csv.DictReader(open(SPLITS_CSV)))
    res_ious = defaultdict(list)
    for r in rows:
        fn = r["filename"]
        w, h = int(r["width"]), int(r["height"])
        k = f"{w}×{h}"
        g = gt_records[fn]["gts"][0]
        gb = xywh_norm_to_xyxy_px(g["bbox"], w, h)[None, :]
        top = max(pm_r6[fn], key=lambda x: x["conf"])
        res_ious[k].append(float(compute_iou_matrix(gb, xywh_norm_to_xyxy_px(top["bbox"], w, h)[None, :])[0, 0]))

    base_res = e5["references"]["BASE_R5ab"]["cmSafeDual_beta1.0"]["subgroups"]["resolution"]
    champ_res = champ["subgroups"]["resolution"]
    res_deltas = {
        "768×576": champ_res["768x576"]["score_100"] - base_res["768x576"]["score_100"],
        "1552×873": champ_res["1552x873"]["score_100"] - base_res["1552x873"]["score_100"],
        "1024×768": champ_res["1024x768"]["score_100"] - base_res["1024x768"]["score_100"],
        "1260×910": champ_res["1260x910"]["score_100"] - base_res["1260x910"]["score_100"],
    }

    top_res = ["768×576", "1552×873", "1024×768", "1260×910", "640×480", "1280×876"]
    means = [np.mean(res_ious[k]) for k in top_res]
    p90s = [np.mean([v >= 0.90 for v in res_ious[k]]) for k in top_res]
    ns = [len(res_ious[k]) for k in top_res]
    xr = np.arange(len(top_res))
    w_bar = 0.36
    ax3.bar(xr - w_bar / 2, means, width=w_bar, color=C_NAVY, edgecolor="#0F172A", lw=0.55, label="均值 IoU（全分辨率 ≥ 0.92）")
    ax3.bar(xr + w_bar / 2, p90s, width=w_bar, color=C_TEAL, edgecolor="#0F172A", lw=0.55, label="IoU≥0.90 占比（68%–91%）")
    for xi, (rk, mv, p9) in enumerate(zip(top_res, means, p90s)):
        ax3.text(xi - w_bar / 2, mv + 0.015, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_NAVY)
        ax3.text(xi + w_bar / 2, p9 + 0.015, f"{p9*100:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_DARK_TEAL)
        if rk in res_deltas:
            ax3.text(
                xi, 1.045, f"Δ{res_deltas[rk]:+.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_CRIMSON,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.6),
            )
    ax3.set_xticks(xr)
    ax3.set_xticklabels([f"{k}\n(n={n})" for k, n in zip(top_res, ns)], fontsize=7.5)
    ax3.set_ylim(0.0, 1.16)
    ax3.set_ylabel("定位精度指标", fontsize=8.9, fontweight="bold")
    ax3.set_title("(c) 数据集 A 跨机型定位与较 M1 分差（全正增）", fontsize=9.6, fontweight="bold", pad=8)
    ax3.grid(axis="y", linestyle="--", alpha=0.4)
    ax3.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.6)
    out_p = os.path.join(OUT_DIR, "fig6_multidim_eval_v3.png")
    plt.savefig(out_p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_p} ({os.path.getsize(out_p):,}B)")


# =====================================================================
# Fig 7: Aspect-Aligned Full-Frame Clinical Cases (v2 Alignment Bug Fixed!)
# =====================================================================
def build_fig7_clinical_cases_v3(gt_records, pm_r5ab, pm_r6):
    wins_cls, wins_iou_mal, wins_iou_ben = [], [], []
    hard_cls_fails, hard_loc_miss = [], []

    for fn in sorted(gt_records):
        rec = gt_records[fn]
        w, h = rec["w"], rec["h"]
        g = rec["gts"][0]
        gb = xywh_norm_to_xyxy_px(g["bbox"], w, h)[None, :]
        t5 = max(pm_r5ab[fn], key=lambda x: x["conf"]) if pm_r5ab[fn] else None
        t6 = max(pm_r6[fn], key=lambda x: x["conf"]) if pm_r6[fn] else None
        if not t5 or not t6:
            continue
        i5 = float(compute_iou_matrix(gb, xywh_norm_to_xyxy_px(t5["bbox"], w, h)[None, :])[0, 0])
        i6 = float(compute_iou_matrix(gb, xywh_norm_to_xyxy_px(t6["bbox"], w, h)[None, :])[0, 0])
        ok5 = (t5["cls"] == g["cls"]) and (i5 >= 0.50)
        ok6 = (t6["cls"] == g["cls"]) and (i6 >= 0.50)

        if ok6 and not ok5 and g["cls"] == 1:
            wins_cls.append((i6, fn, g, t5, t6, i5, i6))
        elif ok6 and g["cls"] == 1 and (i6 - i5) >= 0.05:
            wins_iou_mal.append((i6 - i5, fn, g, t5, t6, i5, i6))
        elif ok6 and g["cls"] == 0 and (i6 - i5) >= 0.08:
            wins_iou_ben.append((i6 - i5, fn, g, t5, t6, i5, i6))
        elif g["cls"] == 1 and i6 >= 0.85 and t6["cls"] == 0:
            hard_cls_fails.append((i6, fn, g, t5, t6, i5, i6))
        elif g["cls"] == 1 and i6 < 0.50:
            hard_loc_miss.append((i6, fn, g, t5, t6, i5, i6))

    wins_cls.sort(key=lambda x: -x[0])
    wins_iou_mal.sort(key=lambda x: -x[0])
    wins_iou_ben.sort(key=lambda x: -x[0])
    hard_cls_fails.sort(key=lambda x: -x[0])

    sel_top = []
    for pool, limit in [(wins_cls, 1), (wins_iou_mal, 1), (wins_iou_ben, 2)]:
        for item in pool:
            if item[1] not in {x[1] for x in sel_top} and len(sel_top) < 4:
                sel_top.append(item)
                limit -= 1
                if limit <= 0:
                    break
    for pool in (wins_iou_mal, wins_iou_ben, wins_cls):
        for item in pool:
            if item[1] not in {x[1] for x in sel_top} and len(sel_top) < 4:
                sel_top.append(item)

    sel_bot = hard_cls_fails[:3] + (hard_loc_miss[:1] if hard_loc_miss else hard_cls_fails[3:4])

    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6.8))
    for row_idx, batch in enumerate([sel_top, sel_bot]):
        for col_idx, (_, fn, g, t5, t6, i5, i6) in enumerate(batch):
            ax = axes[row_idx, col_idx]
            img = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, fn)), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            padded, pl, pt = pad_to_aspect(img, 4.0 / 3.0)
            ax.imshow(padded)
            for bx, col, ls, lw in [
                (g["bbox"], "#22C55E", "-", 2.3),
                (t5["bbox"], "#F59E0B", "--", 1.9),
                (t6["bbox"], "#38BDF8" if t6["cls"] == 0 else "#EF4444", "-", 2.4),
            ]:
                x1, y1, x2, y2 = xywh_norm_to_xyxy_px(bx, w, h)
                ax.add_patch(mpatches.Rectangle(
                    (x1 + pl, y1 + pt), x2 - x1, y2 - y1,
                    fill=False, edgecolor=col, linestyle=ls, linewidth=lw,
                ))

            gt_s = "恶性" if g["cls"] == 1 else "良性"
            p5_s = "恶" if t5["cls"] == 1 else "良"
            p6_s = "恶" if t6["cls"] == 1 else "良"
            if row_idx == 0:
                tag = "[纠错救回]" if (t5["cls"] != g["cls"] and t6["cls"] == g["cls"]) else "[边界提准]"
                title = f"{tag} GT:{gt_s} | {w}×{h}\nM1:{p5_s} (IoU={i5:.2f}) → M6:{p6_s} ({i6:.2f})"
            else:
                mal_tail = max([p["conf"] for p in pm_r6[fn] if p["cls"] == 1], default=0.0)
                if i6 < 0.50:
                    title = f"[唯一漏定] GT:恶性 | {w}×{h}\nTop-1 IoU={i6:.2f}（深部低回声干扰）"
                else:
                    title = f"[灰阶边界] GT:恶性 | 框 IoU={i6:.2f}\n主判:良({t6['conf']:.2f}) · 尾恶:{mal_tail:.2f}"

            ax.set_title(title, fontsize=8.4, fontweight="bold", pad=5, color=C_NAVY if row_idx == 0 else C_CRIMSON)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(C_TEAL if row_idx == 0 else "#DC2626")
                sp.set_linewidth(1.4)

    legend_handles = [
        mpatches.Patch(edgecolor="#22C55E", facecolor="none", lw=2.2, label="真实标注 GT"),
        mpatches.Patch(edgecolor="#F59E0B", facecolor="none", lw=1.9, linestyle="--", label="M1 双范式基线 (84.044)"),
        mpatches.Patch(edgecolor="#EF4444", facecolor="none", lw=2.3, label="M6 (Ours) 预测：恶性"),
        mpatches.Patch(edgecolor="#38BDF8", facecolor="none", lw=2.3, label="M6 (Ours) 预测：良性"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 0.008), facecolor="white")
    fig.subplots_adjust(left=0.015, right=0.985, top=0.915, bottom=0.085, wspace=0.06, hspace=0.32)
    save_jpg_from_fig(fig, os.path.join(OUT_DIR, "fig7_clinical_cases_v3.jpg"), dpi=210, quality=93)


# =====================================================================
# Fig 8 (NEW): Test B 6-Panel Cross-Vendor Showcase (Synced with Slide 10)
# =====================================================================
def build_fig8_testB_showcase_v3():
    src = os.path.join(PPT_V3_DIR, "images", "fig08_testB_showcase.png")
    out_jpg = os.path.join(OUT_DIR, "fig8_testB_showcase_v3.jpg")
    im = Image.open(src).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    comp = Image.alpha_composite(bg, im).convert("RGB")
    comp.save(out_jpg, format="JPEG", quality=94, subsampling=0, optimize=True)
    print(f"[Saved] {out_jpg} ({comp.size[0]}x{comp.size[1]}, {os.path.getsize(out_jpg):,}B)")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    gt_records = load_gt_from_splits(SPLITS_CSV, LBL_DIR)
    pm_y11m = json.load(open(os.path.join(ROOT, "outputs", "yolo11m_640_last80", "oof_preds.json")))["predictions"]
    pm_yv8m = json.load(open(os.path.join(ROOT, "outputs", "yolov8m_640_last80", "oof_preds.json")))["predictions"]
    pm_rtdetr = extract_cache_single640_dual(os.path.join(ROOT, "outputs", "sprint_b_ensemble", "cache_views_rtdetr.pkl"))
    pm_dfine = extract_cache_single640_dual(os.path.join(ROOT, "outputs", "r6_e2", "cache_views_dfinel.pkl"))
    pm_dual_base = load_csv_preds(os.path.join(ROOT, "outputs", "replay_audit_r5ab_fp16", "predictions.csv"), gt_records)
    pm_ours = load_csv_preds(os.path.join(ROOT, "outputs", "r6_e5b", "replay_audit_r6_fp16", "predictions.csv"), gt_records)

    e1 = json.load(open(os.path.join(ROOT, "outputs", "r6_e1", "e1_results.json")))
    e2 = json.load(open(os.path.join(ROOT, "outputs", "r6_e2", "e2_results.json")))
    e3 = json.load(open(os.path.join(ROOT, "outputs", "r6_e3", "e3_results.json")))
    e4 = json.load(open(os.path.join(ROOT, "outputs", "r6_e4", "e4_results.json")))
    e4v2 = json.load(open(os.path.join(ROOT, "outputs", "r6_e4v2", "e4v2_results.json")))
    e5 = json.load(open(os.path.join(ROOT, "outputs", "r6_e5a", "e5a_results.json")))

    build_fig1_clinical_gallery_v3(gt_records)
    build_fig2_framework_v3()
    build_fig3_progression_v3(gt_records, pm_y11m, pm_yv8m, pm_rtdetr, pm_dfine, e2, e5)
    build_fig4_ablations_v3(e1, e2, e3, e4, e5)
    build_fig5_stage2_calibration_v3(e4v2, gt_records)
    build_fig6_multidim_eval_v3(gt_records, pm_ours, e5)
    build_fig7_clinical_cases_v3(gt_records, pm_dual_base, pm_ours)
    build_fig8_testB_showcase_v3()
    print("\nALL 8 V3 PUBLICATION-GRADE FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
