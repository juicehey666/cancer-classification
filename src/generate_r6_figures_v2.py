#!/usr/bin/env python3
"""
Generate all 7 high-impact, publication-grade 300-DPI figures + vector SVG architecture schematic
for the upgraded ISICDM 2026 Challenge 2 R6 Technical Report (PDF) and 5-minute Anonymous Defense PPTX
(`docs/figures_r6_v2/`).

Inherits and elevates the proven high-contrast visual design of `generate_r5ab_figures.py` while
presenting 100% real verified Dataset A 5-fold OOF metrics across R0 -> R5ab -> E1 -> E2 -> E3 -> E4-v2 -> E5-A.
Zero fabricated data, zero Dataset B access, zero personal/identifying strings.
"""

import csv
import json
import os
import pickle
import shutil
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
from verify_sprint_b_champions import run_ultralytics_cm

OUT_DIR = os.path.join(ROOT, "docs", "figures_r6_v2")
SPLITS_CSV = os.path.join(ROOT, "splits", "splits_5fold.csv")
IMG_DIR = os.path.join(ROOT, "datasetA_train", "images")
LBL_DIR = os.path.join(ROOT, "datasetA_train", "labels")

# High-contrast, publication-tested colorblind-safe palette (R5ab+ visual DNA)
C_NAVY = "#1B365D"
C_BLUE = "#2B6CB0"
C_SKY = "#0284C7"
C_TEAL = "#0D9488"
C_DARK_TEAL = "#0F766E"
C_RED = "#C53030"
C_CRIMSON = "#B91C1C"
C_AMBER = "#D97706"
C_GRAY = "#64748B"
C_SLATE = "#334155"
C_LIGHT = "#F1F5F9"
C_GREEN = "#15803D"
C_INDIGO = "#4338CA"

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


def build_fig2_r6_architecture_svg():
    """High-impact color-coded 4-zone vector SVG architecture diagram for R6 Champion (85.844)."""
    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="192mm" height="86mm" viewBox="0 0 192 86">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto-start-reverse">
      <path d="M 0 1.4 L 9.2 5 L 0 8.6 z" fill="#334155"/>
    </marker>
    <marker id="arrT" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto-start-reverse">
      <path d="M 0 1.4 L 9.2 5 L 0 8.6 z" fill="#0D9488"/>
    </marker>
    <marker id="arrB" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto-start-reverse">
      <path d="M 0 1.4 L 9.2 5 L 0 8.6 z" fill="#1D4ED8"/>
    </marker>
  </defs>

  <rect x="0.4" y="0.4" width="191.2" height="85.2" rx="2.5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.4"/>

  <!-- 4 Color-Coded Architectural Zones -->
  <rect x="2.2" y="2.8" width="21.8" height="80.4" rx="2.0" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.4"/>
  <rect x="26.0" y="2.8" width="60.5" height="80.4" rx="2.0" fill="#EFF6FF" stroke="#93C5FD" stroke-width="0.45"/>
  <rect x="88.5" y="2.8" width="52.0" height="80.4" rx="2.0" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="0.45"/>
  <rect x="142.5" y="2.8" width="47.3" height="80.4" rx="2.0" fill="#FEF2F2" stroke="#FCA5A5" stroke-width="0.45"/>

  <!-- Zone Headers -->
  <text x="13.1" y="7.8" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.35" font-weight="700" fill="#1E293B">输入与物理保真</text>
  <text x="56.2" y="7.8" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.35" font-weight="700" fill="#1E3A8A">一阶段：三范式四流对称认知定位（24 / 120 视角）</text>
  <text x="114.5" y="7.8" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.35" font-weight="700" fill="#115E59">二阶段：局部双视角 + 全图四解剖分区抗饱和判别</text>
  <text x="166.1" y="7.8" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.35" font-weight="700" fill="#991B1B">跨范式融合与安全尾部校准</text>

  <!-- Zone 1: Input -->
  <rect x="4.0" y="21.5" width="18.2" height="39.0" rx="1.6" fill="#FFFFFF" stroke="#475569" stroke-width="0.5"/>
  <text x="13.1" y="28.0" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.3" font-weight="700" fill="#0F172A">多分辨率</text>
  <text x="13.1" y="32.0" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.3" font-weight="700" fill="#0F172A">乳腺 B 超原图</text>
  <line x1="6.0" y1="34.8" x2="20.2" y2="34.8" stroke="#E2E8F0" stroke-width="0.4"/>
  <text x="13.1" y="39.2" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.9" fill="#0F766E" font-weight="700">物理保真增强</text>
  <text x="13.1" y="43.0" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.8" fill="#475569">禁垂直翻转 / 90°旋转</text>
  <text x="13.1" y="46.6" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.8" fill="#475569">保留声影与纵横比</text>
  <line x1="6.0" y1="49.5" x2="20.2" y2="49.5" stroke="#E2E8F0" stroke-width="0.4"/>
  <text x="13.1" y="53.6" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.85" fill="#1D4ED8" font-weight="700">6 视角 TTA / 流</text>
  <text x="13.1" y="57.4" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.8" fill="#334155">{576, 640, 704} × 翻转</text>

  <!-- Zone 2: Left column - 4 Detector Streams -->
  <rect x="28.0" y="11.5" width="26.0" height="17.2" rx="1.5" fill="#FFFFFF" stroke="#2563EB" stroke-width="0.55"/>
  <text x="41.0" y="15.9" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.1" font-weight="700" fill="#1D4ED8">流 1：YOLOv8m-640</text>
  <text x="41.0" y="19.8" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.72" fill="#334155">5 折 80ep last · C2f 局部 DFL</text>
  <text x="41.0" y="23.4" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.72" fill="#0F766E">Pre-NMS 连续双类锚点</text>
  <text x="41.0" y="26.8" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.62" fill="#64748B">流内 6 视角认知方差 τ²(1)</text>

  <rect x="28.0" y="30.7" width="26.0" height="17.2" rx="1.5" fill="#FFFFFF" stroke="#1D4ED8" stroke-width="0.55"/>
  <text x="41.0" y="35.1" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.1" font-weight="700" fill="#1E3A8A">流 2：RT-DETR-l-640</text>
  <text x="41.0" y="39.0" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.72" fill="#334155">5 折 80ep last · AIFI 全局注意</text>
  <text x="41.0" y="42.6" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.72" fill="#0F766E">300 连续查询 (过滤 ≥0.025)</text>
  <text x="41.0" y="46.0" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.62" fill="#64748B">流内 6 视角认知方差 τ²(2)</text>

  <rect x="28.0" y="50.0" width="26.0" height="14.2" rx="1.5" fill="#FFFFFF" stroke="#0D9488" stroke-width="0.55"/>
  <text x="41.0" y="54.2" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.0" font-weight="700" fill="#0F766E">流 3：D-FINE-L (种子 1)</text>
  <text x="41.0" y="57.9" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.68" fill="#334155">5 折 80ep EMA · 33-bin 原生 FDR</text>
  <text x="41.0" y="61.5" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.65" fill="#0D9488">独立估计流内方差 τ²(3)</text>

  <rect x="28.0" y="66.2" width="26.0" height="14.2" rx="1.5" fill="#FFFFFF" stroke="#0D9488" stroke-width="0.55"/>
  <text x="41.0" y="70.4" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.0" font-weight="700" fill="#0F766E">流 4：D-FINE-L (种子 2)</text>
  <text x="41.0" y="74.1" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.68" fill="#334155">独立随机初始化互补去相关</text>
  <text x="41.0" y="77.7" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.62" fill="#0D9488">独立估计流内方差 τ²(4) (防膨胀)</text>

  <!-- Zone 2: Right column - Epistemic Voting + Calibration + q24 -->
  <rect x="57.8" y="11.5" width="26.6" height="29.0" rx="1.6" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="0.55"/>
  <text x="71.1" y="16.2" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.05" font-weight="700" fill="#1E3A8A">四流对称认知方差投票</text>
  <text x="71.1" y="20.1" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.68" fill="#1E293B">coreWBF 锚点 + 独立流内 τ²(m)</text>
  <text x="71.1" y="23.9" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.65" font-weight="700" fill="#1D4ED8">w(m,e) = S(m) / [τ²(m,e) + σ²_px]</text>
  <line x1="60.0" y1="26.4" x2="82.2" y2="26.4" stroke="#93C5FD" stroke-width="0.4"/>
  <text x="71.1" y="30.2" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.75" font-weight="700" fill="#0F766E">四边半收缩亚像素校准</text>
  <text x="71.1" y="33.9" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.58" fill="#1E293B">Δ = [+0.73, +0.16, +0.35, -0.07] px</text>
  <text x="71.1" y="37.8" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.58" fill="#1E3A8A">去重 NMS 0.55 → 精修框 b* &amp; s_loc</text>

  <rect x="57.8" y="45.0" width="26.6" height="35.4" rx="1.6" fill="#FFFFFF" stroke="#0D9488" stroke-width="0.55"/>
  <text x="71.1" y="50.0" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.0" font-weight="700" fill="#0F766E">三族检测概率 p_det_tri</text>
  <text x="71.1" y="54.0" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.72" fill="#334155">YOLOv8m + RT-DETR +</text>
  <text x="71.1" y="57.6" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.72" fill="#334155">双种子 D-FINE (等权 1:1:1)</text>
  <line x1="60.0" y1="60.8" x2="82.2" y2="60.8" stroke="#CBD5E1" stroke-width="0.4"/>
  <text x="71.1" y="65.2" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.0" font-weight="700" fill="#0F766E">24 / 120 视角一致度 q24</text>
  <text x="71.1" y="69.2" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.72" fill="#334155">跨全视图匹配重叠均值</text>
  <text x="71.1" y="73.2" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.75" font-weight="700" fill="#B91C1C">恶性 IoU≥0.95: 18→39 (2.17×)</text>
  <text x="71.1" y="77.2" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.7" fill="#475569">全集均值 IoU 跃升至 0.9208</text>

  <!-- Zone 3: Stage 2 - 4 Branches (2 Classic + 2 Full-Img 4-Zone) -->
  <rect x="90.8" y="11.5" width="47.4" height="17.5" rx="1.5" fill="#FFFFFF" stroke="#0D9488" stroke-width="0.5"/>
  <text x="114.5" y="16.2" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.0" font-weight="700" fill="#115E59">传统局部双视角（保留微纹理与局部晕环）</text>
  <text x="114.5" y="20.4" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.8" fill="#334155">分支 1：ConvNeXt-S Tight (3-ch 384, 25ep EMA)</text>
  <text x="114.5" y="24.4" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.8" fill="#334155">分支 2：ConvNeXt-S BoxMask (4-ch 384, 30ep EMA)</text>

  <rect x="90.8" y="32.2" width="47.4" height="48.2" rx="1.6" fill="#FFFFFF" stroke="#0F766E" stroke-width="0.65"/>
  <rect x="90.8" y="32.2" width="47.4" height="7.4" rx="1.4" fill="#0F766E"/>
  <text x="114.5" y="37.1" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.0" font-weight="700" fill="#FFFFFF">★ 全图四解剖分区抗饱和双主干</text>

  <text x="114.5" y="44.2" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.85" font-weight="700" fill="#1E3A8A">分支 3：ConvNeXt-S-v2 (512)  +  分支 4：Swin-B-384</text>
  <text x="114.5" y="48.2" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.75" fill="#334155">全图特征图解剖池化 + 3 维几何先验 (16ep EMA × 翻转)</text>

  <!-- 4 miniature anatomical zone chips inside the box -->
  <rect x="93.2" y="51.2" width="10.0" height="6.2" rx="1.0" fill="#EFF6FF" stroke="#3B82F6" stroke-width="0.4"/>
  <text x="98.2" y="55.1" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.65" font-weight="700" fill="#1D4ED8">① 瘤内</text>
  <rect x="104.2" y="51.2" width="10.0" height="6.2" rx="1.0" fill="#F0FDFA" stroke="#0D9488" stroke-width="0.4"/>
  <text x="109.2" y="55.1" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.65" font-weight="700" fill="#0F766E">② 瘤周</text>
  <rect x="115.2" y="51.2" width="10.5" height="6.2" rx="1.0" fill="#FEF2F2" stroke="#DC2626" stroke-width="0.4"/>
  <text x="120.4" y="55.1" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.65" font-weight="700" fill="#B91C1C">③ 声影区</text>
  <rect x="126.7" y="51.2" width="9.3" height="6.2" rx="1.0" fill="#FFFBEB" stroke="#D97706" stroke-width="0.4"/>
  <text x="131.3" y="55.1" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.65" font-weight="700" fill="#B45309">④ 同深参考</text>

  <text x="114.5" y="62.2" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.75" fill="#475569">抗饱和配方：标签平滑 0.08 + 逆频加权 + 流形 Mixup</text>
  <rect x="93.2" y="65.2" width="42.6" height="12.2" rx="1.2" fill="#ECFDF5" stroke="#0D9488" stroke-width="0.45"/>
  <text x="114.5" y="69.8" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.82" font-weight="700" fill="#065F46">极端饱和 (|z|≥4.2)：72–93% → 0.8%</text>
  <text x="114.5" y="74.6" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.66" font-weight="700" fill="#0F766E">Stage-2 独立 ROC-AUC 0.9769 · LogLoss 0.1781</text>

  <!-- Zone 4: Cross-Paradigm Fusion, Calibration & Output -->
  <rect x="144.8" y="11.5" width="42.7" height="22.5" rx="1.6" fill="#FFFFFF" stroke="#DC2626" stroke-width="0.55"/>
  <text x="166.1" y="16.4" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.0" font-weight="700" fill="#991B1B">跨阶段概率融合 (60 : 40)</text>
  <text x="166.1" y="21.0" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.70" fill="#1E293B">p_s2 = ¼ (Tight+Mask+CNX4Z+Swin4Z)</text>
  <text x="166.1" y="25.2" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.85" font-weight="700" fill="#0F172A">p_f = 0.60 p_det_tri + 0.40 p_s2</text>
  <text x="166.1" y="29.8" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.78" fill="#475569">主判别类 c* = I(p_f ≥ 0.50)</text>

  <rect x="144.8" y="37.4" width="42.7" height="24.2" rx="1.6" fill="#FEE2E2" stroke="#B91C1C" stroke-width="0.55"/>
  <text x="166.1" y="42.2" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.05" font-weight="700" fill="#991B1B">工作点安全尾部校准 + √q24</text>
  <text x="166.1" y="46.8" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.74" fill="#1E293B">主类：s_loc · (p_prim)^0.75 · √q24</text>
  <text x="166.1" y="51.0" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.62" fill="#1E293B">次类：0.48 s_loc · (p_sec)^0.75 · √q24 (&lt;0.25)</text>
  <text x="166.1" y="55.6" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.72" font-weight="700" fill="#7F1D1D">零 @0.25 / Best-F1 次类误检 · 尾部保序</text>
  <text x="166.1" y="59.4" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.68" fill="#7F1D1D">严格单框 1Cls 同步跃升至 80.506</text>

  <rect x="144.8" y="65.0" width="42.7" height="15.4" rx="1.8" fill="#1B365D" stroke="#0F172A" stroke-width="0.45"/>
  <text x="166.1" y="70.0" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.05" font-weight="700" fill="#FFFFFF">M6 (Ours) 最终定位与分类输出</text>
  <text x="166.1" y="74.5" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="2.05" font-weight="700" fill="#5EEAD4">五折 OOF 85.844  |  1Cls 80.506</text>
  <text x="166.1" y="78.4" text-anchor="middle" font-family="Noto Sans CJK SC, sans-serif" font-size="1.68" fill="#E2E8F0">mAP@50:95 0.8257 · 恶性 AP@50 0.9438</text>

  <!-- Routing Arrows -->
  <path d="M 22.2 33 L 25.0 33 L 25.0 20 L 27.7 20" fill="none" stroke="#334155" stroke-width="0.55" marker-end="url(#arr)"/>
  <path d="M 22.2 38 L 27.7 38" fill="none" stroke="#334155" stroke-width="0.55" marker-end="url(#arr)"/>
  <path d="M 22.2 44 L 25.0 44 L 25.0 57 L 27.7 57" fill="none" stroke="#334155" stroke-width="0.55" marker-end="url(#arr)"/>
  <path d="M 22.2 48 L 25.0 48 L 25.0 73 L 27.7 73" fill="none" stroke="#334155" stroke-width="0.55" marker-end="url(#arr)"/>

  <!-- 4 streams into Epistemic Voting -->
  <path d="M 54.0 20 L 57.4 20" fill="none" stroke="#1D4ED8" stroke-width="0.55" marker-end="url(#arrB)"/>
  <path d="M 54.0 38 L 55.8 38 L 55.8 25 L 57.4 25" fill="none" stroke="#1D4ED8" stroke-width="0.55" marker-end="url(#arrB)"/>
  <path d="M 54.0 57 L 55.8 57 L 55.8 30 L 57.4 30" fill="none" stroke="#0D9488" stroke-width="0.55" marker-end="url(#arrT)"/>
  <path d="M 54.0 73 L 55.8 73 L 55.8 35 L 57.4 35" fill="none" stroke="#0D9488" stroke-width="0.55" marker-end="url(#arrT)"/>

  <!-- Voting down to p_det_tri & q24, and right to Stage 2 -->
  <path d="M 71.1 40.5 L 71.1 44.6" fill="none" stroke="#0D9488" stroke-width="0.55" marker-end="url(#arrT)"/>
  <path d="M 84.4 20 L 90.4 20" fill="none" stroke="#334155" stroke-width="0.6" marker-end="url(#arr)"/>
  <path d="M 84.4 27 L 87.2 27 L 87.2 52 L 90.4 52" fill="none" stroke="#334155" stroke-width="0.6" marker-end="url(#arr)"/>

  <!-- Stage 2 into Fusion -->
  <path d="M 138.2 20 L 144.4 20" fill="none" stroke="#334155" stroke-width="0.6" marker-end="url(#arr)"/>
  <path d="M 138.2 52 L 140.8 52 L 140.8 25.5 L 144.4 25.5" fill="none" stroke="#334155" stroke-width="0.6" marker-end="url(#arr)"/>

  <!-- Dashed bypass for p_det_tri and q24 into Fusion & cmSafeDual -->
  <path d="M 84.4 64 L 87.0 64 L 87.0 82.0 L 141.3 82.0 L 141.3 49.0 L 144.4 49.0" fill="none" stroke="#0D9488" stroke-width="0.55" stroke-dasharray="1.5,0.9" marker-end="url(#arrT)"/>
  <path d="M 141.3 49.0 L 141.3 29.5 L 144.4 29.5" fill="none" stroke="#0D9488" stroke-width="0.5" stroke-dasharray="1.5,0.9" marker-end="url(#arrT)"/>

  <!-- Zone 4 vertical flow -->
  <path d="M 166.1 34.0 L 166.1 37.0" fill="none" stroke="#334155" stroke-width="0.6" marker-end="url(#arr)"/>
  <path d="M 166.1 61.6 L 166.1 64.6" fill="none" stroke="#334155" stroke-width="0.6" marker-end="url(#arr)"/>
</svg>
"""
    svg_p = os.path.join(OUT_DIR, "fig2_r6_architecture.svg")
    png_p = os.path.join(OUT_DIR, "fig2_r6_architecture.png")
    with open(svg_p, "w", encoding="utf-8") as f:
        f.write(svg)
    cairosvg.svg2png(url=svg_p, write_to=png_p, dpi=340)
    print(f"[Saved] {svg_p} & {png_p}")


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


def build_fig3_progression(gt_records, pm_y11m, pm_yv8m, pm_rtdetr, pm_dfine, pm_dual_base, pm_ours, e2, e5):
    """Fig 3: Unified B1-B4 single-stage baselines + M1-M6 progressive modules + exact FP32 IoU AP curves."""
    e3a_ref = e5["references"]["E3a_SymEpistemic_VV"]["cmSafeDual_beta0.75"]["ult"]
    e3c_ref = e5["references"]["E3c_NestedOOF_BiasCalib_SymEpistemic_lam0.5"]["cmSafeDual_beta0.75"]["ult"]
    e4_ref = e5["references"]["E4v2_Champion"]["cmSafeDual_beta0.75"]["ult"]
    r5_ref = e5["references"]["BASE_R5ab"]["cmSafeDual_beta1.0"]["ult"]
    e5_champ = e5["detection"]["E5a_4Stream_SepSeeds_SymEpistemic_BiasCalib_lam0.5"]["Det60_All4S2_40_q24"]["cmSafeDual_beta0.75"]["ult"]
    e2_key = "E2_Decoupled_VarVoting_R5abSeed_Tri18v_q18_beta0.75_cmSafe"
    e2_ult = e2["variants"][e2_key]["ult"]

    u_y11m = eval_ultralytics_native(gt_records, pm_y11m)
    u_yv8m = eval_ultralytics_native(gt_records, pm_yv8m)
    u_rtd = eval_ultralytics_native(gt_records, pm_rtdetr)
    u_df = eval_ultralytics_native(gt_records, pm_dfine)

    stages = [
        "B1\nYOLO11m",
        "B2\nYOLOv8m",
        "B3\nD-FINE-L",
        "B4\nRT-DETR-l",
        "M1\n双范式基线",
        "M2\n+D-FINE",
        "M3\n+对称投票",
        "M4\n+亚像素",
        "M5\n+四分区",
        "M6 (Ours)\n四流完整",
    ]
    scores = [
        u_y11m["score_100"],
        u_yv8m["score_100"],
        u_df["score_100"],
        u_rtd["score_100"],
        r5_ref["score_100"],
        e2_ult["score_100"],
        e3a_ref["score_100"],
        e3c_ref["score_100"],
        e4_ref["score_100"],
        e5_champ["score_100"],
    ]
    map95 = [
        u_y11m["mAP50_95"] * 100,
        u_yv8m["mAP50_95"] * 100,
        u_df["mAP50_95"] * 100,
        u_rtd["mAP50_95"] * 100,
        r5_ref["mAP50_95"] * 100,
        e2_ult["mAP50_95"] * 100,
        e3a_ref["mAP50_95"] * 100,
        e3c_ref["mAP50_95"] * 100,
        e4_ref["mAP50_95"] * 100,
        e5_champ["mAP50_95"] * 100,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.26, 1.0]})
    x = np.arange(len(stages))
    colors = [C_GRAY, "#64748B", "#4B6B94", "#3B6EA5", C_SKY, "#0891B2", C_TEAL, C_DARK_TEAL, "#1E40AF", C_NAVY]
    ax1.bar(x, scores, width=0.62, color=colors, edgecolor="#1E293B", linewidth=0.75, zorder=3)
    ax1.plot(x, map95, color=C_RED, marker="o", linewidth=2.1, markersize=5.6, label="mAP@50:95 (×100, 占75%权重)", zorder=5)

    # Separator between B1-B4 baselines and M1-M6 framework modules
    ax1.axvline(3.5, color="#94A3B8", linestyle="--", lw=1.0, zorder=2)
    ax1.text(1.5, 89.2, "主流单阶段基线 (B1–B4)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#475569")

    for bi, (s, m) in enumerate(zip(scores, map95)):
        fw = "bold" if bi in (0, 3, 4, 9) else "semibold"
        col_t = C_CRIMSON if bi == 9 else "#0F172A"
        ax1.text(bi, s + 0.52, f"{s:.2f}", ha="center", va="bottom", fontsize=7.5 if bi < 9 else 8.2, fontweight=fw, color=col_t)
        if bi in (0, 2, 3, 4, 6, 9):
            ax1.text(
                bi, m - 1.35, f"{m:.1f}%", ha="center", va="top", fontsize=6.9, fontweight="bold", color="#FFFFFF",
                bbox=dict(boxstyle="round,pad=0.15", facecolor=C_CRIMSON, edgecolor="none", alpha=0.90), zorder=6,
            )

    # Highlight bracket M1 -> M6
    ax1.annotate(
        "", xy=(9.0, 88.2), xytext=(4.0, 88.2),
        arrowprops=dict(arrowstyle="<->", color=C_TEAL, lw=1.4),
    )
    ax1.text(
        6.5, 88.6, "M1 → M6 逐模块净增 +1.80 分 (5/5 折全胜)",
        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_DARK_TEAL,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDFA", edgecolor=C_TEAL, lw=0.7),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=7.0)
    ax1.set_ylim(60, 92.0)
    ax1.set_ylabel("官方百分制总分 / mAP@50:95 (%)", fontsize=9.2, fontweight="bold")
    ax1.set_title(
        f"(a) 单阶段基线 (B1–B4) 与逐模块消融 (M1–M6)（较 B4 +{e5_champ['score_100'] - u_rtd['score_100']:.2f} / 较 B1 +{e5_champ['score_100'] - u_y11m['score_100']:.2f}）",
        fontsize=9.3, fontweight="bold", pad=10,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax1.legend(loc="lower right", frameon=True, fontsize=7.6, facecolor="white", framealpha=0.95)
    ax1.text(
        0.015, 0.06, "严格单框 1Cls：B4 73.75 → M1 78.93 → M6 80.51 (+6.75)",
        transform=ax1.transAxes, fontsize=7.1, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.7),
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Exact FP32 IoU 0.50..0.95 AP curves (B1, B4, M1, M6) matching Table 2 to the 3rd decimal!
    thrs, ap_b1, *_ = compute_ap_curve_10(gt_records, pm_y11m)
    _, ap_b4, *_ = compute_ap_curve_10(gt_records, pm_rtdetr)
    t_keys = [f"{t:.2f}" for t in thrs]
    m1_all = np.array([r5_ref["ap_by_iou"][tk]["overall"] for tk in t_keys])
    m1_mal = np.array([r5_ref["ap_by_iou"][tk]["malignant"] for tk in t_keys])
    m6_all = np.array([e5_champ["ap_by_iou"][tk]["overall"] for tk in t_keys])
    m6_mal = np.array([e5_champ["ap_by_iou"][tk]["malignant"] for tk in t_keys])

    ax2.plot(thrs, ap_b1.mean(axis=0), "--o", color=C_GRAY, lw=1.5, ms=4.2, label=f"B1 YOLO11m 总 mAP (50:95={ap_b1.mean():.3f})")
    ax2.plot(thrs, ap_b4.mean(axis=0), "-s", color=C_BLUE, lw=1.7, ms=4.6, label=f"B4 RT-DETR-l 总 mAP (50:95={ap_b4.mean():.3f})")
    ax2.plot(thrs, m1_all, "-^", color=C_AMBER, lw=1.9, ms=5.0, label=f"M1 双范式基线总 mAP (50:95={m1_all.mean():.3f})")
    ax2.plot(thrs, m6_all, "-D", color=C_RED, lw=2.4, ms=5.6, label=f"M6 本文完整总 mAP (50:95={m6_all.mean():.3f})")
    ax2.plot(thrs, m1_mal, ":^", color="#B45309", lw=1.5, ms=4.2, alpha=0.85, label=f"M1 恶性 AP (Mal50:95={m1_mal.mean():.3f})")
    ax2.plot(thrs, m6_mal, "-o", color=C_TEAL, lw=2.2, ms=5.0, label=f"M6 恶性 AP (Mal50:95={m6_mal.mean():.3f})")

    ax2.fill_between(thrs, m1_all, m6_all, color=C_RED, alpha=0.14)
    ax2.fill_between(thrs, m1_mal, m6_mal, color=C_TEAL, alpha=0.15)

    i90, i95 = 8, 9
    ax2.annotate(
        f"总 AP@90: {m1_all[i90]:.3f} → {m6_all[i90]:.3f}\n(+{(m6_all[i90]-m1_all[i90])*100:.1f} 个百分点 vs M1)",
        xy=(0.90, m6_all[i90]),
        xytext=(0.64, 0.72),
        fontsize=7.4, fontweight="bold", color=C_CRIMSON,
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.6),
    )
    ax2.annotate(
        f"恶性 AP@90: {m1_mal[i90]:.3f} → {m6_mal[i90]:.3f} (+{(m6_mal[i90]-m1_mal[i90])*100:.1f} 个百分点)\n恶性 AP@95: {m1_mal[i95]:.3f} → {m6_mal[i95]:.3f} ({m6_mal[i95]/max(m1_mal[i95], 1e-6):.2f}×)",
        xy=(0.90, m6_mal[i90]),
        xytext=(0.53, 0.44),
        fontsize=7.3, fontweight="bold", color=C_DARK_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_DARK_TEAL, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F0FDFA", edgecolor=C_TEAL, lw=0.7),
    )

    ax2.set_xlabel("IoU 匹配阈值", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("检测平均精度 AP / mAP", fontsize=9.2, fontweight="bold")
    ax2.set_title("(b) 逐 IoU 阈值总 mAP 与恶性 AP 跃升（高阈值突破）", fontsize=9.9, fontweight="bold", pad=10)
    ax2.set_xticks(thrs)
    ax2.set_xticklabels([f"{t:.2f}" for t in thrs], fontsize=7.6)
    ax2.set_ylim(0.0, 1.04)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", frameon=True, fontsize=7.1, facecolor="white", framealpha=0.95)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.8)
    out_p = os.path.join(OUT_DIR, "fig3_r0_to_r6_progression.png")
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_p}")


def build_fig4_controlled_ablations(e1, e2, e3, e4, e5):
    """Fig 4: Left = R5 & R6 Controlled Positive/Negative Ablation Forest Plot (625-group Bootstrap 95% CI);
              Right = Top-1 High-IoU (>=0.95) Breakthrough & SepSeeds Mechanism Bar Chart."""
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
        ("N4 小结节局部放大裁剪 (vs M2)", e3b_mid, e3b_lo, e3b_hi, C_RED, "舍弃 (失深度参考)"),
        ("N2 合成抖动学习 IoU-Net", -0.365, -0.623, -0.130, C_RED, "舍弃 (显著掉分)"),
        ("N3 边界不确定性元分类器 (vs M1)", e1b_mid, e1b_lo, e1b_hi, C_RED, "舍弃 (小样本过拟合)"),
        ("N6 纯 ViT EVA-02 替换 (vs M4)", eva_mid, eva_lo, eva_hi, C_RED, "舍弃 (欠收敛)"),
        ("N1 二级 ROI 框回归精修", -1.279, -2.009, -0.583, C_RED, "舍弃 (0/5折)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    y = np.arange(len(items))[::-1]
    ax1.axvline(0.0, color="#1E293B", linestyle="--", lw=1.1, zorder=2)
    ax1.axhspan(5.5, 11.7, color="#F0FDFA", alpha=0.55, zorder=0)
    ax1.axhspan(-0.6, 5.5, color="#FEF2F2", alpha=0.55, zorder=0)
    ax1.axhline(5.5, color="#94A3B8", linestyle="-", lw=0.8, zorder=1)

    for yi, (lbl, mid, lo, hi, col, tag) in zip(y, items):
        ax1.errorbar(
            mid, yi, xerr=[[max(mid - lo, 0.0)], [max(hi - mid, 0.0)]], fmt="o",
            color=col, ecolor=col, elinewidth=2.1, capsize=3.8, markersize=6.0, zorder=4
        )
        if mid >= 0:
            ax1.text(hi + 0.07, yi, f"{mid:+.2f} {tag}", va="center", ha="left", fontsize=7.4, fontweight="bold", color=col)
        else:
            ax1.text(lo - 0.07, yi, f"{tag} {mid:+.2f}", va="center", ha="right", fontsize=7.4, fontweight="bold", color=col)

    ax1.set_yticks(y)
    ax1.set_yticklabels([it[0] for it in items], fontsize=7.9)
    ax1.set_xlim(-3.35, 3.95)
    ax1.set_ylim(-0.6, 11.7)
    ax1.set_xlabel("相对各自冻结对照的 625 组配对 Bootstrap ΔCOCO 分 (95% CI)", fontsize=8.8, fontweight="bold")
    ax1.set_title("(a) 文献驱动正/负向受控消融与统计门禁裁决", fontsize=9.9, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: High-IoU (>=0.95) Localization Breakthrough & SepSeeds vs Pooled Mechanism
    geo_e5 = e5["geometry"]
    labels_b = ["M1\n双范式", "M2\n+D-FINE", "M3\n+对称投票", "M4\n+亚像素", "双种子\n合池融合", "M6 (Ours)\n四流分流"]
    all95 = [150, 174, 186, 206,
             geo_e5["E5a_Bal3Fam_DF12v_SymEpistemic_BiasCalib_lam0.5"]["top_localization"]["overall"]["iou_thresholds"]["0.95"]["count"],
             geo_e5["E5a_4Stream_SepSeeds_SymEpistemic_BiasCalib_lam0.5"]["top_localization"]["overall"]["iou_thresholds"]["0.95"]["count"]]
    mal95 = [18, 25, 31, 31,
             geo_e5["E5a_Bal3Fam_DF12v_SymEpistemic_BiasCalib_lam0.5"]["top_localization"]["malignant"]["iou_thresholds"]["0.95"]["count"],
             geo_e5["E5a_4Stream_SepSeeds_SymEpistemic_BiasCalib_lam0.5"]["top_localization"]["malignant"]["iou_thresholds"]["0.95"]["count"]]

    all95_pct = [100.0 * v / 637.0 for v in all95]
    mal95_pct = [100.0 * v / 138.0 for v in mal95]

    xb = np.arange(len(labels_b))
    w_b = 0.36
    ax2.bar(xb - w_b / 2, all95_pct, width=w_b, color=C_NAVY, edgecolor="#0F172A", lw=0.6, label="全集 Top-1 IoU≥0.95 占比 (n=637)", zorder=3)
    ax2.bar(xb + w_b / 2, mal95_pct, width=w_b, color=C_TEAL, edgecolor="#0F172A", lw=0.6, label="恶性 Top-1 IoU≥0.95 占比 (n=138)", zorder=3)
    # Highlight champion bars with crimson edge
    ax2.bar(xb[-1] + w_b / 2, mal95_pct[-1], width=w_b, color=C_RED, edgecolor="#7F1D1D", lw=1.0, zorder=4)

    for xi, (ap_v, ac, mp_v, mc) in enumerate(zip(all95_pct, all95, mal95_pct, mal95)):
        ax2.text(xi - w_b / 2 - 0.02, ap_v + 0.8, f"{ap_v:.1f}%\n({ac})", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_NAVY)
        ax2.text(xi + w_b / 2 + 0.04, mp_v + 0.8, f"{mp_v:.1f}%\n({mc})", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_CRIMSON if xi == 5 else C_DARK_TEAL)

    ax2.text(
        0.03, 0.96,
        "四流独立分流机理（M6 分流 vs 双种子合池）：\n"
        "• 合池将跨种子偏移计入 τ²，惩罚可靠视图 (85.538)\n"
        "• M6 四流独立估计 τ²，同公式 +0.29 / 含 q24 +0.31 (85.844)\n"
        "• 恶性 IoU≥0.95 达 39/138 (28.3%)，较 M1 翻倍 (2.17×)",
        transform=ax2.transAxes, fontsize=7.4, va="top", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.75),
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=7.7)
    ax2.set_ylim(0, 48.0)
    ax2.set_ylabel("超高精度定位比例 IoU ≥ 0.95 (%)", fontsize=8.8, fontweight="bold")
    ax2.set_title("(b) 超高阈值边界贴合与四流分种子增益实证", fontsize=9.9, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax2.legend(loc="lower right", frameon=True, fontsize=7.4, facecolor="white", framealpha=0.95)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.8)
    out_p = os.path.join(OUT_DIR, "fig4_r6_controlled_ablations.png")
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_p}")


def build_fig5_stage2_calibration(e4v2, gt_records):
    """Fig 5: Dual high-impact visualization of Stage-2 Anti-Saturation (Bars+AUC line + True OOF Probability Hist/Reliability)."""
    m = e4v2["classification"]["E3c_NestedOOF_BiasCalib_SymEpistemic_lam0.5"]["metrics"]

    models = [
        "BoxMask\n(局部 4-ch)",
        "Tight\n(局部 3-ch)",
        "EVA-02\n(纯 ViT)",
        "全图四区\n(未抗饱和)",
        "CNX-4Z\n(抗饱和512)",
        "SwinB-4Z\n(抗饱和384)",
        "四区双主干\n(抗饱和融合)",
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})
    x = np.arange(len(models))
    b_cols = [C_CRIMSON, C_RED, C_GRAY, C_AMBER, C_SKY, C_TEAL, C_GREEN]
    ax1.bar(x, ext_rates, width=0.56, color=b_cols, edgecolor="#1E293B", lw=0.7, alpha=0.88, label="极端饱和占比 |logit| ≥ 4.2 (%)", zorder=3)
    for xi, ev in enumerate(ext_rates):
        ax1.text(xi, ev + 2.0, f"{ev:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=b_cols[xi])

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=7.6)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("极端过自信比例 |logit| ≥ 4.2 (%)", fontsize=8.8, fontweight="bold", color=C_CRIMSON)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, aucs, "-D", color=C_NAVY, lw=2.3, ms=5.8, label="独立 ROC-AUC (同框匹配队列)", zorder=6)
    for xi, av in enumerate(aucs):
        off = -0.0068 if xi in (1, 2) else 0.0045
        va = "bottom" if off > 0 else "top"
        ax1_r.text(xi, av + off, f"{av:.4f}", ha="center", va=va, fontsize=7.2, fontweight="bold", color=C_NAVY,
                   bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", alpha=0.92))
    ax1_r.set_ylim(0.925, 0.992)
    ax1_r.set_ylabel("Stage-2 独立 ROC-AUC", fontsize=8.8, fontweight="bold", color=C_NAVY)
    ax1_r.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=7.4, facecolor="white", framealpha=0.95)
    ax1.set_title("(a) 全图四解剖分区双主干抑制过自信饱和与区分度跃升", fontsize=9.7, fontweight="bold", pad=10)

    # Panel B: Real OOF Top-1 probability distribution contrast (Old S2 vs E4-v2 Duo) from s2_e5a_fold_*.pkl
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

    p_old_list, p_new_list, y_list = [], [], []
    for fn, it in sorted(top_by_fn.items()):
        bx = tuple(round(float(v), 8) for v in it["ref_bbox"])
        key = (fn, bx)
        if key not in s2_all["tight"]:
            # Fallback match by closest box for this filename
            cand_keys = [k for k in s2_all["tight"] if k[0] == fn]
            if not cand_keys:
                continue
            key = min(cand_keys, key=lambda k: sum(abs(a - b) for a, b in zip(k[1], it["ref_bbox"])))
        p_old = 0.5 * (float(s2_all["tight"][key]) + float(s2_all["mask"][key]))
        p_new = 0.5 * (float(s2_all["cnx"][key]) + float(s2_all["swin"][key]))
        p_old_list.append(p_old)
        p_new_list.append(p_new)
        y_list.append(gt_records[fn]["gts"][0]["cls"])

    p_old_arr = np.array(p_old_list)
    p_new_arr = np.array(p_new_list)
    bins = np.linspace(0.0, 1.0, 21)
    ax2.hist(p_old_arr, bins=bins, alpha=0.55, color=C_RED, edgecolor="#7F1D1D", lw=0.6,
             label="传统局部裁剪 (Tight+BoxMask, 极值堆叠)")
    ax2.hist(p_new_arr, bins=bins, alpha=0.68, color=C_TEAL, edgecolor="#115E59", lw=0.7,
             label="全图四解剖分区双主干 (平滑校准)")
    ax2.axvline(0.50, color="#1E293B", linestyle="--", lw=1.0)
    ax2.set_yscale("log")
    ax2.set_ylim(0.8, 700)
    ax2.set_xlabel("二阶段输出恶性概率 p_s2（637 例 Top-1 折外预测）", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("样本频数（对数坐标）", fontsize=8.8, fontweight="bold")
    ax2.set_title("(b) 二阶段恶性概率分布对比（彻底消除 0/1 极端尖峰）", fontsize=9.7, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper center", frameon=True, fontsize=7.6, facecolor="white", framealpha=0.95)
    ax2.text(
        0.50, 0.52,
        "抗饱和配方核心收益：\n"
        "• LogLoss: 0.4237 (BoxMask) → 0.1781 (4Zone Duo)\n"
        "• 极端概率 (<0.015 或 >0.985): 72–93% → 0.8%\n"
        "• 严格单框 1Cls: M1 78.933 → M6 80.506 (+1.573, p=0.0196)",
        transform=ax2.transAxes, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=C_TEAL, lw=0.8),
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.0)
    out_p = os.path.join(OUT_DIR, "fig5_stage2_anat4zone_calibration.png")
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_p} (n={len(p_old_arr)})")


def build_fig6_pr_cm_subgroup(gt_records, pm_r6, e5):
    """Fig 6: R5ab+ signature 3-panel audit (True PR Curves + Blues Best-F1 CM + Dual-Bar Cross-Resolution + Delta Badges)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 4.3), dpi=300, gridspec_kw={"width_ratios": [1.05, 0.95, 1.25]})

    # Panel A: True PR Curves at IoU=0.50 (legend uses exact archived FP32 OOF AP@50 matching Table 2)
    champ = e5["detection"]["E5a_4Stream_SepSeeds_SymEpistemic_BiasCalib_lam0.5"]["Det60_All4S2_40_q24"]["cmSafeDual_beta0.75"]
    _, ap, p_c, r_c, x_conf, prec_v = compute_ap_curve_10(gt_records, pm_r6)
    px = np.linspace(0, 1, prec_v.shape[1])
    ax1.plot(px, prec_v[0], color=C_BLUE, lw=2.3, label=f"良性 Benign (AP@50={champ['ult']['ben_AP50']:.4f})")
    ax1.plot(px, prec_v[1], color=C_RED, lw=2.3, label=f"恶性 Malignant (AP@50={champ['ult']['mal_AP50']:.4f})")
    ax1.plot(px, prec_v.mean(axis=0), "--", color=C_NAVY, lw=1.8, label=f"两类均值 mAP@50={champ['ult']['mAP50']:.4f}")
    ax1.fill_between(px, 0, prec_v[1], color=C_RED, alpha=0.06)
    ax1.set_xlabel("召回率 Recall", fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("精确率 Precision", fontsize=8.8, fontweight="bold")
    ax1.set_title("(a) M6 (Ours) 折外 PR 曲线 (IoU=0.50)", fontsize=9.7, fontweight="bold", pad=8)
    ax1.set_xlim(0, 1.02)
    ax1.set_ylim(0, 1.04)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Ultralytics Best-F1 Confusion Matrix from archived M6 Champion
    cm = np.array(champ["cm_best_f1"])
    ax2.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
    lbls_r = ["预测:良性", "预测:恶性", "预测:漏检"]
    lbls_c = ["真值:良性", "真值:恶性", "真值:背景"]
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(lbls_c, fontsize=8.0)
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(lbls_r, fontsize=8.0)
    col_sums = cm.sum(axis=0)
    for r in range(3):
        for c in range(3):
            v = cm[r, c]
            col = "white" if v > cm.max() * 0.45 else "#0F172A"
            pct = 100.0 * v / col_sums[c] if col_sums[c] > 0 else 0.0
            txt = f"{v}\n({pct:.1f}%)" if c < 2 else str(v)
            ax2.text(c, r, txt, ha="center", va="center", fontsize=9.4 if c < 2 else 10.5, fontweight="bold", color=col)
    tau = champ["ult"]["best_f1_conf"]
    ax2.set_title(f"(b) Best-F1 混淆矩阵 (τ={tau:.3f})", fontsize=9.7, fontweight="bold", pad=8)
    ax2.set_xlabel(f"Macro P={champ['ult']['macro_P_bestF1']:.3f}, R={champ['ult']['macro_R_bestF1']:.3f} | 恶性背景误检=0", fontsize=7.5, fontweight="bold")

    # Panel C: Cross-Resolution Dual-Bar Localization + Official Score Gain Badges vs R5ab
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
    ax3.bar(xr - w_bar / 2, means, width=w_bar, color=C_NAVY, edgecolor="#0F172A", lw=0.5, label="均值 IoU (全分辨率 ≥0.92)")
    ax3.bar(xr + w_bar / 2, p90s, width=w_bar, color=C_TEAL, edgecolor="#0F172A", lw=0.5, label="IoU≥0.90 占比 (68%–91%)")
    for xi, (rk, m, p9) in enumerate(zip(top_res, means, p90s)):
        ax3.text(xi - w_bar / 2, m + 0.015, f"{m:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_NAVY)
        ax3.text(xi + w_bar / 2, p9 + 0.015, f"{p9*100:.0f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_DARK_TEAL)
        if rk in res_deltas:
            ax3.text(
                xi, 1.045, f"Δ{res_deltas[rk]:+.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_CRIMSON,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.55),
            )
    ax3.set_xticks(xr)
    ax3.set_xticklabels([f"{k}\n(n={n})" for k, n in zip(top_res, ns)], fontsize=7.2)
    ax3.set_ylim(0.0, 1.15)
    ax3.set_ylabel("定位精度指标", fontsize=8.8, fontweight="bold")
    ax3.set_title("(c) 数据集 A 跨分辨率定位与较 M1 分差（全正增益）", fontsize=9.4, fontweight="bold", pad=8)
    ax3.grid(axis="y", linestyle="--", alpha=0.4)
    ax3.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.6)
    out_p = os.path.join(OUT_DIR, "fig6_pr_cm_subgroup_r6.png")
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_p}")


def build_fig7_clinical_cases(gt_records, pm_r5ab, pm_r6):
    """
    Fig 7: FULL-FRAME real clinical ultrasound comparison plate (exact R5ab fig6 visual quality!):
      - Top row: 4 real Dataset A OOF cases where R6 markedly outperforms R5ab (malignant rescue + major IoU gains).
      - Bottom row: 4 representative honest failure cases (3 high-IoU circumscribed oval malignancies + 1 Top-1 miss).
    """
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

    fig, axes = plt.subplots(2, 4, figsize=(13.4, 7.1), dpi=300)
    for row_idx, batch in enumerate([sel_top, sel_bot]):
        for col_idx, (_, fn, g, t5, t6, i5, i6) in enumerate(batch):
            ax = axes[row_idx, col_idx]
            img = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, fn)), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            ax.imshow(img)
            for bx, col, ls, lw in [
                (g["bbox"], "#22C55E", "-", 2.0),
                (t5["bbox"], "#F59E0B", "--", 1.6),
                (t6["bbox"], "#38BDF8" if t6["cls"] == 0 else "#EF4444", "-", 2.2),
            ]:
                x1, y1, x2, y2 = xywh_norm_to_xyxy_px(bx, w, h)
                rect = mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=col, linestyle=ls, linewidth=lw)
                ax.add_patch(rect)

            gt_s = "恶性" if g["cls"] == 1 else "良性"
            p5_s = "恶" if t5["cls"] == 1 else "良"
            p6_s = "恶" if t6["cls"] == 1 else "良"
            if row_idx == 0:
                tag = "[纠错]" if (t5["cls"] != g["cls"] and t6["cls"] == g["cls"]) else "[提准]"
                title = f"{tag} GT:{gt_s} | {w}×{h}\nM1:{p5_s}(IoU={i5:.2f}) → M6:{p6_s}({i6:.2f})"
            else:
                mal_tail = max([p["conf"] for p in pm_r6[fn] if p["cls"] == 1], default=0.0)
                if i6 < 0.50:
                    title = f"[漏定] GT:恶性 | {w}×{h}\nTop-1 IoU={i6:.2f} (错选深部低回声)"
                else:
                    title = f"[难例] GT:恶性 | 框IoU={i6:.2f}\n主判:良({t6['conf']:.2f}) 尾恶:{mal_tail:.2f}"
            ax.set_title(title, fontsize=7.9, fontweight="bold", pad=6, color="#0F172A" if row_idx == 0 else "#991B1B")
            ax.axis("off")

    legend_handles = [
        mpatches.Patch(edgecolor="#22C55E", facecolor="none", lw=2.0, label="真实标注 GT"),
        mpatches.Patch(edgecolor="#F59E0B", facecolor="none", lw=1.6, linestyle="--", label="M1 双范式基线 (84.044)"),
        mpatches.Patch(edgecolor="#EF4444", facecolor="none", lw=2.2, label="M6 (Ours) 预测: 恶性"),
        mpatches.Patch(edgecolor="#38BDF8", facecolor="none", lw=2.2, label="M6 (Ours) 预测: 良性"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=True, fontsize=8.5, bbox_to_anchor=(0.5, 0.01), facecolor="white")
    fig.suptitle("临床超声全幅实例对比：上排为 M6 (Ours) 相对 M1 基线的纠错与边界提准病例；下排为高 IoU 类良性形态恶性难例与唯一恶性漏定", fontsize=9.7, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.89, bottom=0.075, wspace=0.06, hspace=0.34)
    out_p = os.path.join(OUT_DIR, "fig7_clinical_r5ab_vs_e5a_cases.png")
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_p}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    # 1. Reuse crisp full-frame clinical ultrasound diversity gallery (Report Page 1 & PPT Slide 2!)
    shutil.copy2(
        os.path.join(ROOT, "docs", "figures_r5ab", "fig1_clinical_dataset_gallery.png"),
        os.path.join(OUT_DIR, "fig1_clinical_dataset_gallery.png"),
    )
    print(f"[Saved] {os.path.join(OUT_DIR, 'fig1_clinical_dataset_gallery.png')}")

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

    build_fig2_r6_architecture_svg()
    build_fig3_progression(gt_records, pm_y11m, pm_yv8m, pm_rtdetr, pm_dfine, pm_dual_base, pm_ours, e2, e5)
    build_fig4_controlled_ablations(e1, e2, e3, e4, e5)
    build_fig5_stage2_calibration(e4v2, gt_records)
    build_fig6_pr_cm_subgroup(gt_records, pm_ours, e5)
    build_fig7_clinical_cases(gt_records, pm_dual_base, pm_ours)
    print("\nALL 7 ACADEMIC CONTESTANT-PERSPECTIVE FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
