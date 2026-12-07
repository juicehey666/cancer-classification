#!/usr/bin/env python3
"""Render the six anonymous Round 6 figures from frozen Dataset A artifacts."""

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import warnings
from tempfile import TemporaryDirectory

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib as mpl

mpl.use("Agg")

from fontTools.ttLib import TTCollection
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MultipleLocator
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures_r6"
DPI = 600
NAVY, TEAL, RED, AMBER, BLUE, SLATE, GRID = (
    "#1B365D", "#0D9488", "#B91C1C", "#D97706", "#2563EB", "#475569", "#E2E8F0"
)
INK, PALE, MINT = "#172840", "#F3F6FA", "#E7F5F2"
GT_COLOR, BEN_COLOR, MAL_COLOR = "#82F16B", "#34DCFC", "#FF5367"

BASE = "BASE_R5ab"
BETA1 = "cmSafeDual_beta1.0"
BETA075 = "cmSafeDual_beta0.75"
STRICT = "1Cls"
E2 = "E2_Decoupled_VarVoting_R5abSeed_Tri18v"
E3A = "E3a_SymEpistemic_VV"
E3C = "E3c_NestedOOF_BiasCalib_SymEpistemic_lam0.5"
BAL = "E5a_Bal3Fam_DF12v_SymEpistemic"
RAW = "E5a_RawCount_DF12v_SymEpistemic"
SEP = "E5a_4Stream_SepSeeds_SymEpistemic"
CAL = "_BiasCalib_lam0.5"
FUSION = "Det60_All4S2_40"
E4_FUSION = "E4v2ab_Det60_All4S2_40"
STEMS = (
    "fig1_r6_architecture",
    "fig2_r0_to_e5a_progression",
    "fig3_epistemic_ablation_forest",
    "fig4_stage2_anat4zone_calibration",
    "fig5_subgroup_fold_cm_r6",
    "fig6_clinical_r5ab_vs_e5a_cases",
)
SIZES = ((13, 5.2), (11.5, 4.6), (12, 5.2), (11.5, 4.6), (12.8, 4.4), (12.6, 6.4))


def read_json(path):
    return json.loads((ROOT / path).read_text())


def archive(stage):
    return read_json(f"outputs/r6_e{stage}/e{stage}_results.json")


def read_pickle(path):
    with (ROOT / path).open("rb") as handle:
        return pickle.load(handle)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def official(result):
    return result["ult"]["score_100"]


def box_key(item):
    return item["filename"], tuple(item["ref_bbox"])


def corners(box):
    x, y, w, h = np.asarray(box, dtype=float)
    return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])


def overlap(a, b):
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return float(intersection / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection))


def by_image(candidates):
    grouped = defaultdict(list)
    for item in candidates:
        grouped[item["filename"]].append(item)
    return grouped


def font_style(directory):
    # Matplotlib registers the first TTC face by default. Extract the SC face.
    for weight in ("Regular", "Bold"):
        ttc = Path("/usr/share/fonts/opentype/noto") / f"NotoSansCJK-{weight}.ttc"
        with TTCollection(ttc) as collection:
            face = next(f for f in collection.fonts if f["name"].getDebugName(1) == "Noto Sans CJK SC")
            path = Path(directory) / f"NotoSansCJKsc-{weight}.otf"
            face.save(path)
            font_manager.fontManager.addfont(path)
    mpl.rcParams.update({
        "font.family": ["DejaVu Sans", "Noto Sans CJK SC", "sans-serif"],
        "font.size": 9.5, "axes.labelsize": 10, "axes.titlesize": 12,
        "xtick.labelsize": 8.7, "ytick.labelsize": 8.7, "legend.fontsize": 8.4,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": SLATE, "ytick.color": SLATE,
        "axes.edgecolor": SLATE, "axes.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.65,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": DPI, "savefig.facecolor": "white", "figure.facecolor": "white",
        "legend.frameon": False, "mathtext.fontset": "dejavusans",
    })


def header(fig, title, subtitle):
    fig.text(.036, .94, title, size=18, weight="bold", color=NAVY, va="center")
    fig.text(.036, .872, subtitle, size=9.4, color=SLATE, va="center")


def panel(ax, letter, title):
    ax.set_gid(letter)
    ax.text(0, 1.08, letter, transform=ax.transAxes, fontsize=13, weight="bold", va="center", color=NAVY)
    ax.text(.058, 1.08, title, transform=ax.transAxes, fontsize=11, weight="bold", va="center")


def quantitative(index, panels, **layout):
    fig, axes = plt.subplots(1, panels, figsize=SIZES[index - 1])
    fig.subplots_adjust(**layout)
    return fig, axes


def rect(ax, x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none"))


def fig1(context):
    e5 = context["e5"]
    champion = context["champion"]
    strict = context["strict"]
    calibration = e5["bias_calibration"][SEP]
    offsets = np.mean([v["lambda"] * np.asarray(v["median_signed_gt_minus_prediction_px"])
                       for v in calibration.values()], axis=0)
    stage2 = context["e4v2"]["classification"][E3C]["metrics"]
    extreme = "–".join(f"{100 * stage2[k]['fraction_abs_logit_ge_4_2']:.0f}" for k in ("p_tight_old", "p_mask_old"))
    duo = stage2["p_e4v2ab_mean"]["fraction_abs_logit_ge_4_2"]
    fig = plt.figure(figsize=SIZES[0])
    header(fig, "R6  ·  四流定位与四分区分类", "ISICDM 2026 / 乳腺超声结节检测与良恶性分类")
    ax = fig.add_axes([0, 0, 1, 1], frame_on=False)
    ax.set(xlim=(0, 13), ylim=(0, 5.2), xticks=[], yticks=[])
    columns = [(0.45, 1.72), (2.45, 4.02), (6.75, 3.61), (10.64, 1.91)]
    titles = ["输入", "阶段 1  ·  四流对称认知定位", "阶段 2  ·  跨范式分类融合", "排序与输出"]
    for (left, width), title in zip(columns, titles):
        rect(ax, left, .52, width, 3.72, PALE)
        rect(ax, left, 3.86, width, .38, NAVY)
        ax.text(left + .11, 4.05, title, size=11, va="center", weight="bold", color="white")
    for (left, width), (next_left, _) in zip(columns, columns[1:]):
        ax.add_patch(FancyArrowPatch((left + width + .028, 2.41), (next_left - .028, 2.41),
                                     arrowstyle="-|>", mutation_scale=12, linewidth=1.0, color=SLATE))

    def label(x, y, value, size=9.5, color=INK, bold=False):
        ax.text(x, y, value, size=size, color=color, va="center", weight="bold" if bold else "normal")

    label(.57, 3.50, "多分辨率", 12, NAVY, True)
    label(.57, 3.24, "乳腺超声图像", 12, NAVY, True)
    label(.57, 2.77, "物理保真增强", 9.5, TEAL, True)
    for row, value in enumerate(("禁用垂直翻转", "保留后方声影", "保留图像纵横比")):
        label(.57, 2.48 - .25 * row, value)

    label(2.57, 3.57, "4 流 × 6 TTA = 24 视角 / 折   ·   5 折共 120 视角", 9.8, NAVY, True)
    rect(ax, 2.55, 2.67, 3.82, .68, "white")
    label(2.65, 3.18, "YOLOv8m-640（局部 DFL）", 9.2, NAVY, True)
    label(2.65, 2.90, "RT-DETR-l-640（全局可变形查询）", 9.2, NAVY, True)
    label(6.24, 3.04, "coreWBF  种子 / s_loc", 8.4, TEAL, True)
    ax.texts[-1].set_ha("right")
    rect(ax, 2.55, 2.00, 3.82, .57, "white")
    label(2.65, 2.38, "D-FINE-L  (s2026)  +  D-FINE-L  (s20270)", 9.3, NAVY, True)
    label(2.65, 2.14, "独立种子  ·  原生 FDR 四边分布，33 bins", 8.7, SLATE)
    label(2.57, 1.78, "对称认知方差加权投票  ·  每流独立估计 τ²", 9.5, TEAL, True)
    label(2.57, 1.54, "分流避免将种子间偏移计入流内方差", 8.7, SLATE)
    label(2.57, 1.28, "四边半收缩亚像素校准", 9.5, NAVY, True)
    offset_text = ", ".join(f"{v:+.2f}" for v in offsets)
    label(2.57, 1.05, f"五折均值 Δ = [{offset_text}] px", 8.7, SLATE)
    label(2.57, .77, "去重 NMS 0.55  ·  24 视角一致度 √q24", 9.5, NAVY, True)

    label(6.87, 3.57, "Det60 + All4S2_40", 10.7, NAVY, True)
    rect(ax, 6.85, 2.68, 3.41, .68, "white")
    label(6.96, 3.17, "60%  ·  三族检测概率 p_det_tri_bag", 9.5, NAVY, True)
    label(6.96, 2.88, "YOLOv8m + RT-DETR + 双种子 D-FINE", 8.7, SLATE)
    rect(ax, 6.85, 1.07, 3.41, 1.50, "white")
    label(6.96, 2.36, "40%  ·  四个二阶段分支等权平均", 9.5, TEAL, True)
    label(6.96, 2.08, "ConvNeXt-S Tight (3-ch) / BoxMask (4-ch)", 8.6)
    label(6.96, 1.82, "全图四分区  ·  ConvNeXt-S-v2 (512) / Swin-B-384", 8.35)
    label(6.96, 1.52, "瘤内  /  瘤周  /  后方声影  /  同深度参考", 9.0, SLATE)
    label(6.96, 1.25, f"极端 logit 占比  {extreme}% → {duo:.1%}（新双分支）", 8.7, TEAL, True)

    label(10.76, 3.54, "cmSafeDual", 11, NAVY, True)
    label(10.76, 3.25, "β = 0.75", 9.6)
    label(10.76, 2.96, "主类  s_loc·p^0.75·√q24", 9.1)
    label(10.76, 2.68, "次类 < 0.25", 9.4)
    label(10.76, 2.42, "次类混淆矩阵误报 0", 8.6, SLATE)
    rect(ax, 10.74, .69, 1.71, 1.42, MINT)
    label(10.86, 1.89, "官方分", 9.4, TEAL, True)
    label(10.86, 1.48, f"{official(champion):.3f}", 24, NAVY, True)
    label(10.86, .95, f"1Cls  {official(strict):.3f}", 11, NAVY, True)

    fig.text(.036, .052, "Dataset A 五折 OOF  ·  分数基于预先指定的 E5-A 主选配置", size=8.7, color=SLATE)
    return fig, []


def report_baseline(round_name):
    report = (ROOT / "src/build_technical_report_pdf.py").read_text()
    result = re.search(rf"<tr><td>{round_name}[^<]*.*?</td><td><code>([\d.]+)</code>", report)
    return float(result[1])


def fig2(context):
    e5, e2, e4v2 = (context[k] for k in ("e5", "e2", "e4v2"))
    champion, base, strict = (context[k] for k in ("champion", "base", "strict"))
    refs = e5["references"]
    rounds = ["R0", "R3", "R4", "R5ab", "E2", "E3a", "E3c", "E4-v2", "E5-A\n零参", "E5-A\n主选"]
    values = [
        report_baseline("R0"), report_baseline("R3"), report_baseline(r"R4 \(Calib\)"),
        *map(official, (base, e2["variants"][E2 + "_q18_beta0.75_cmSafe"], refs[E3A][BETA075],
                       refs[E3C][BETA075], e4v2["detection"][E3C][E4_FUSION][BETA075],
                       e5["detection"][SEP][FUSION][BETA075], champion)),
    ]
    single_x = [3, 6, 7, 9]
    single_y = [official(refs[r][STRICT]) for r in (BASE, E3C, "E4v2_Champion")] + [official(strict)]
    delta = champion["comparisons"][f"{BASE}/{BETA1}"]["official"]["score_100"]
    delta_single = strict["comparisons"][f"{BASE}/{STRICT}"]["official"]["score_100"]
    assert delta["p_boot"] == 0
    data = e5["dataset"]
    fig, (a, b) = quantitative(2, 2, left=.082, right=.975, bottom=.21, top=.755, wspace=.24)
    header(fig, "从单模型基线到 R6 主选", f"Dataset A  ·  {data['images']} 张图像 / {data['groups']} 个组  ·  {data['folds']} 折 OOF")
    panel(a, "a", "官方分演进")
    a.plot(range(10), values, "-o", color=NAVY, lw=1.65, ms=4.1)
    a.plot(single_x, single_y, "--s", color=TEAL, lw=1.35, ms=3.8)
    for i, score in enumerate(values):
        label_y = (score - (.92 if i == 0 else 1.62)) if i < 2 else 87.35
        label_x = i + .13 if i < 2 else i
        if i >= 2:
            a.vlines(i, score + .29, 87.06, color=GRID, lw=.65)
        a.text(label_x, label_y, f"{score:.{2 if i < 3 else 3}f}",
               ha="center", size=8.25, color=NAVY, weight="bold" if i == 9 else "normal")
    for i, score in zip(single_x, single_y):
        a.annotate(f"{score:.3f}", (i, score), xytext=(0, -13), textcoords="offset points",
                   ha="center", size=8.25, color=TEAL)
    a.set(xlim=(-.52, 9.54), ylim=(70, 88.7), ylabel="官方分（百分制）")
    a.set_xticks(range(10), rounds, fontsize=8.2)
    a.yaxis.set_major_locator(MultipleLocator(4))
    a.text(.34, .24, f"R6  ·  {values[3]:.3f} → {values[-1]:.3f}  ({delta['delta']:+.3f})", transform=a.transAxes,
           color=NAVY, size=9.4, weight="bold")
    a.text(.34, .162, f"配对 Bootstrap 反向抽样 0/{e5['bootstrap']['resamples']:,}", transform=a.transAxes,
           color=SLATE, size=8.5)
    a.text(.34, .073, f"1Cls  ·  {delta_single['delta']:+.3f}  /  p = {delta_single['p_boot']:.4f}",
           transform=a.transAxes, color=TEAL, size=9.1, weight="bold")
    fig.text(.082, .054, "官方分采用各轮主选输出  ·  方点为严格 1Cls", color=SLATE, fontsize=8.8)

    panel(b, "b", "高 IoU 下的恶性结节 AP")
    series = (("R5ab", base, SLATE), ("E3c", refs[E3C][BETA075], BLUE), ("E5-A 主选", champion, TEAL))
    for label, result, color in series:
        ap = result["ult"]["ap_by_iou"]
        xs = sorted(ap, key=float)
        b.plot([float(x) for x in xs], [ap[x]["overall"] for x in xs], "--", color=color, lw=1.25, alpha=.8)
        b.plot([float(x) for x in xs], [ap[x]["malignant"] for x in xs], "-o", color=color,
               lw=2.0 if color == TEAL else 1.35, ms=3.5 if color == TEAL else 2.6, label=label)
    b.set(xlim=(.488, .969), ylim=(0, 1.04), xlabel="IoU 阈值", ylabel="AP / mAP")
    b.set_xticks([float(x) for x in xs], xs, fontsize=8.2)
    b.yaxis.set_major_locator(MultipleLocator(.2))
    b.grid(axis="y")
    b.legend(loc="center left", bbox_to_anchor=(.01, .53), ncol=3, handlelength=1.4, columnspacing=1.2)
    for row, threshold in enumerate(("0.90", "0.95")):
        pre, post = (x["ult"]["ap_by_iou"][threshold]["malignant"] for x in (base, champion))
        gain = f"{100 * (post - pre):+.1f} 个百分点" if row == 0 else f"{post / pre:.2f}×"
        b.text(.035, .34 - row * .115, f"Mal AP@{threshold[-2:]}   {pre:.3f} → {post:.3f}   ·   {gain}",
               transform=b.transAxes, size=9.8, color=TEAL, weight="bold")
    fig.text(.575, .054, "实线  恶性 AP      虚线  总体 mAP      Ultralytics AP", color=SLATE, fontsize=8.8)
    return fig, [a, b]


def ablations(context):
    e1, e2, e3, e4, e4v2, e5 = (context[k] for k in ("e1", "e2", "e3", "e4", "e4v2", "e5"))
    r5 = read_json("outputs/round5b_roi_refiner/round5b_ablation_summary.json")
    report = (ROOT / "docs/round5_literature_ablation_report.md").read_text()

    def r5_stats(key):
        line = next(line for line in report.splitlines() if line.startswith(f"| `{key}`"))
        interval = re.search(r"\[([+-]?[\d.]+), ([+-]?[\d.]+)\]", line)
        return r5[key]["coco_score"] - r5["BASE_R4_cmSafeDual"]["coco_score"], tuple(map(float, interval.groups()))

    def coco(result, comparison):
        stats = result["comparisons"][comparison]["score_100"]
        return stats["delta_coco"], stats["ci95"]

    def e3_ablation(key):
        return coco(e3["variants"][key][BETA075], E2 + "_q18_beta0.75")

    def e5_ablation(result, ref):
        stats = result["comparisons"][ref]["coco"]["score_100"]
        return stats["delta"], stats["ci95"]

    eva = e4["detection"][E3C]["E4b_EVA02_ReplaceS2"][BETA075]
    duo = e4v2["detection"][E3C][E4_FUSION][BETA075]
    edge_contrast, = [key for key in e3["variants"] if key.endswith("_EdgeContrast_Blend")]
    return [
        ("ROI 框精修头", "R4", RED, r5_stats("5b_A_BoxOnly_1step")),
        ("学习型 IoU-Net", "R4", RED, r5_stats("5b_B_IoUNet_a0.5")),
        ("边界元分类器  E1b", "R5ab", RED, coco(e1["variants"]["E1b_1_Logits+BoundaryUnc_C=0.1"], BASE)),
        ("局部放大替换  E3-B", "E2", RED, e3_ablation("E3b_Zoom_Replace_Q1only")),
        ("梯度边缘启发式  E3-C1", "E2", RED, e3_ablation(edge_contrast)),
        ("纯 ViT EVA-02  E4-v1", "E3c", RED, coco(eva, f"{E3C}/{BETA075}")),
        ("后验指数 β = 0.75  E1", "R5ab", TEAL, coco(e1["variants"]["E1c_4_DecoupledRankPower_beta=0.75"], BASE)),
        ("D-FINE-L 解耦融合  E2", "R5ab", TEAL, coco(e2["variants"][E2 + "_q18_beta0.75_cmSafe"], BASE)),
        ("对称认知方差投票  E3-A", "E2", TEAL, e3_ablation(E3A)),
        ("四边半收缩标定  E3-C2", "E2", TEAL, e3_ablation(E3C)),
        ("全图四分区 CNX + Swin  E4-v2", "E3c", TEAL, coco(duo, f"{E3C}/{BETA075}")),
        ("四流独立种子  E5-A 零参", "E3a", TEAL, e5_ablation(e5["detection"][SEP][FUSION][BETA075], f"{E3A}/{BETA075}")),
        ("四流独立种子  E5-A 主选", "R5ab", NAVY, e5_ablation(context["champion"], f"{BASE}/{BETA1}")),
    ]


def fig3(context):
    fig, (a, b) = quantitative(3, 2, left=.038, right=.963, bottom=.13, top=.765, wspace=.12)
    e5, e3 = context["e5"], context["e3"]
    groups, draws = (e5["bootstrap"][k] for k in ("groups", "resamples"))
    header(fig, "几何融合的受控消融", f"Dataset A  ·  {groups} 组 / {draws:,} 次配对 Bootstrap  ·  COCO 分差与 95% CI")
    panel(a, "a", "假设检验与取舍")
    a.set(xlim=(0, 1), ylim=(-1.25, 13.1))
    a.axis("off")

    def position(delta):
        return .63 + .095 * delta

    a.axvline(position(0), ymin=.085, ymax=.917, lw=.8, color=SLATE, linestyle="--")
    a.text(0, 12.93, "方案", weight="bold", size=8.9)
    a.text(.36, 12.93, "对照", weight="bold", size=8.9, ha="center")
    a.text(.98, 12.93, "Δ COCO", weight="bold", size=8.9, ha="right")
    for row, (name, ref, col, (delta, ci)) in enumerate(ablations(context)):
        y = 12 - row
        a.text(0, y, name, va="center", color=INK, size=8.1, weight="bold" if row == 12 else "normal")
        a.text(.36, y, ref, va="center", ha="center", color=SLATE, size=8.05)
        a.errorbar(position(delta), y, xerr=[[position(delta) - position(ci[0])], [position(ci[1]) - position(delta)]],
                   fmt="o", ms=4.3, capsize=2.3, elinewidth=1.15, color=col)
        a.text(.98, y, f"{delta:+.2f}", va="center", ha="right", color=col, size=8.2, weight="bold")
    for tick in (-2, -1, 0, 1, 2, 3):
        a.text(position(tick), -.89, f"{tick:+d}" if tick else "0", ha="center", va="center", color=SLATE, size=8.1)
    a.hlines(-.53, position(-2.2), position(3), color=GRID, lw=.8)
    fig.text(.038, .049, "红  舍弃  /  青与蓝  采用     ·     区间为逐项估计，未作多重比较校正", fontsize=8.1, color=SLATE)

    panel(b, "b", "Top-1 高 IoU 定位与种子分流")
    b.set(xlim=(0, 1), ylim=(0, 1))
    b.axis("off")
    _, targets, baseline = context["cohort"]
    geometry = context["e3_geometry"]
    archived = e5["geometry"]
    schemes = [
        ("R5ab", BASE, baseline), ("E2", E2 + "_q18", context["e2_geometry"]),
        ("E3a", E3A, geometry[E3A]), ("E3c", E3C, geometry[E3C]),
        ("E5-A Bal3Fam · 半校准", BAL + CAL, None), ("E5-A RawCount · 半校准", RAW + CAL, None),
        ("E5-A SepSeeds · 半校准", SEP + CAL, None),
    ]
    counts = []
    for label, key, candidates in schemes:
        if candidates is None:
            summaries = archived[key]["top_localization"]
            counts.append([summaries[c]["iou_thresholds"][t]["count"]
                           for c in ("overall", "malignant") for t in ("0.90", "0.95")])
        else:
            by_fn = top_ious(candidates, targets)
            values = np.array(list(by_fn.values()))
            mal = np.array([targets[fn][0] == 1 for fn in by_fn])
            row = [int((values[m] >= t).sum()) for m in (np.ones(len(values), dtype=bool), mal) for t in (.90, .95)]
            assert row[:2] == [e3["geometry"][key]["overall"]["iou_thresholds"][t]["count"] for t in ("0.90", "0.95")]
            counts.append(row)
    cols = [.49, .635, .78, .925]
    b.text(.5625, .966, f"总体  n = {e5['dataset']['images']}", ha="center", size=9.3, weight="bold")
    b.text(.8525, .966, f"恶性  n = {sum(t[0] for t in targets.values())}", ha="center", size=9.3, weight="bold")
    for x, threshold in zip(cols, ("≥0.90", "≥0.95") * 2):
        b.text(x, .89, threshold, ha="center", size=8.2, color=SLATE)
    for i, ((label, _, _), row) in enumerate(zip(schemes, counts)):
        y = .827 - .077 * i
        if i == 6:
            rect(b, 0, y - .035, .985, .07, MINT)
        b.text(.015, y, label, va="center", size=8.65, weight="bold" if i == 6 else "normal")
        for x, count in zip(cols, row):
            b.text(x, y, str(count), ha="center", va="center", size=9.0,
                   color=TEAL if i == 6 else INK, weight="bold" if i == 6 else "normal")
    b.hlines(.286, 0, .985, color=GRID, lw=.8)
    same_formula = e5["detection"][SEP + CAL][FUSION][BETA075]
    pooled = e5["detection"][BAL + CAL][FUSION][BETA075]
    improvement = official(same_formula) - official(pooled)
    b.text(.01, .218, "Bal3Fam / RawCount  ·  双种子合池估计 τ²", size=8.7, color=SLATE)
    b.text(.01, .148, "SepSeeds  ·  各流独立估计 τ²，排除种子间偏移", size=9.0, color=NAVY, weight="bold")
    full_gain = official(context["champion"]) - official(pooled)
    b.text(.01, .074, f"vs Bal3Fam  ·  同排序公式 {improvement:+.2f} 分  /  主选含 q24 {full_gain:+.2f} 分",
           size=8.6, color=TEAL)
    first, last = counts[0][-1], counts[-1][-1]
    b.text(.01, .006, f"恶性 IoU ≥ 0.95  ·  R5ab → E5-A   {first} → {last}  ({last / first:.2f}×)",
           size=8.8, color=NAVY, weight="bold")
    fig.text(.533, .049, "Top-1 按 s_loc 选择  ·  最后三行均使用相同半收缩校准", size=8.1, color=SLATE)
    return fig, [a, b]


def read_cohort():
    with (ROOT / "splits/splits_5fold.csv").open(newline="") as handle:
        rows = {r["filename"]: r for r in csv.DictReader(handle)}
    targets = {}
    for fn, row in rows.items():
        label = ROOT / "datasetA_train/labels" / Path(fn).with_suffix(".txt").name
        cls, *box = map(float, label.read_text().split())
        assert int(cls) == int(row["cls"]) and len(box) == 4
        targets[fn] = (int(cls), corners(box))
    data = read_json("outputs/round5b_roi_refiner/oof_enriched_round5b.json")
    baseline = [item for fold in data.values() for item in fold]
    assert set(rows) == {item["filename"] for item in baseline}
    return rows, targets, baseline


def top_ious(items, targets):
    return {fn: overlap(targets[fn][1], corners(max(part, key=lambda x: x["s_loc"])["ref_bbox"]))
            for fn, part in by_image(items).items()}


def fig4(context):
    _, targets, _ = context["cohort"]
    e4v2, e4 = context["e4v2"], context["e4"]
    cls = e4v2["classification"][E3C]
    metrics = cls["metrics"]
    early = e4["classification"][E3C]["metrics"]
    paths = ("r6_e3/s2_cache_e3.pkl", "r6_e4v2/s2_e4v2a_cnx.pkl",
             "r6_e4v2/s2_e4v2b_swin.pkl", "r6_e4/s2_e4b_eva02.pkl")
    old_cache, cnx, swin, eva = (read_pickle(f"outputs/{f}")["scores"] for f in paths)
    labels, old, new, eva_p = [], [], [], []
    for fn, boxes in by_image(context["e3_geometry"][E3C]).items():
        gt_label, target = targets[fn]
        matched = max((x for x in boxes if overlap(target, corners(x["ref_bbox"])) >= .50), key=lambda x: x["s_loc"])
        key = box_key(matched)
        labels.append(gt_label)
        old.append(np.mean(old_cache[key]))
        new.append((cnx[key]["prob"] + swin[key]["prob"]) * .5)
        eva_p.append(eva[key]["prob"])
    labels, old, new = map(np.asarray, (labels, old, new))
    assert len(labels) == cls["lesions"] and labels.sum() == cls["malignant"]
    duo_brier = np.mean((new - labels) ** 2)
    assert np.isclose(duo_brier, metrics["p_e4v2ab_mean"]["brier"], rtol=0, atol=1e-12)

    def extreme(p):
        lower = 1 / (1 + np.exp(4.2))
        return float(np.mean((p <= lower) | (p >= 1 - lower)))

    rows = [
        ("Tight  ·  ConvNeXt-S", metrics["p_tight_old"], None),
        ("BoxMask  ·  ConvNeXt-S", metrics["p_mask_old"], None),
        ("BI-RADS 影像组学", early["p_rad"], None),
        ("EVA-02 ViT", early["p_e4b_eva02"], extreme(np.array(eva_p))),
        ("CNX-4Zone", metrics["p_e4v2a_cnx"], None),
        ("SwinB-4Zone", metrics["p_e4v2b_swin"], None),
        ("4Zone Duo", metrics["p_e4v2ab_mean"], None),
    ]
    fig, (a, b) = quantitative(4, 2, left=.044, right=.968, bottom=.195, top=.745, wspace=.22)
    header(fig, "全图四分区抑制二阶段概率饱和",
           f"E3c 匹配结节队列  ·  {cls['lesions']} 例 / 其中恶性 {cls['malignant']} 例  ·  Dataset A 五折 OOF")
    panel(a, "a", "单独分类分支的性能")
    a.set(xlim=(0, 1), ylim=(0, 1))
    a.axis("off")
    for x, label, align in ((.02, "Stage 2 分支", "left"), (.47, "ROC AUC", "center"), (.62, "Log loss", "center"),
                            (.88, "|logit| ≥ 4.2", "center")):
        a.text(x, .965, label, size=8.8, color=NAVY, weight="bold", ha=align, va="center")
    for i, (name, stats, measured) in enumerate(rows):
        y = .858 - i * .121
        highlight = i == len(rows) - 1
        if highlight:
            rect(a, 0, y - .052, 1, .103, MINT)
        color = TEAL if highlight else INK
        a.text(.02, y, name, va="center", size=9.4, weight="bold" if highlight else "normal", color=color)
        a.text(.47, y, f"{stats['roc_auc']:.4f}", va="center", ha="center", size=9.0, color=color)
        a.text(.62, y, f"{stats['log_loss']:.4f}", va="center", ha="center", size=9.0, color=color)
        fraction = stats.get("fraction_abs_logit_ge_4_2", measured)
        if fraction is not None:
            rect(a, .721, y - .014, .155, .028, GRID)
            rect(a, .721, y - .014, .155 * fraction, .028, TEAL if i >= 4 else SLATE)
        a.text(.988, y, "—" if fraction is None else f"{fraction:.1%}", va="center", ha="right",
               size=9.0, color=color, weight="bold" if highlight else "normal")
    a.text(.02, .015, "匹配候选定义  ·  IoU ≥ 0.50 中 s_loc 最高的框", size=8.2, color=SLATE)

    panel(b, "b", "恶性概率可靠性")
    b.plot([0, 1], [0, 1], "--", color=SLATE, lw=1.0, alpha=.55, label="理想校准")
    reliability = {}
    for name, p, color, marker in (("旧 Tight + BoxMask", old, SLATE, "s"), ("新 CNX + Swin", new, TEAL, "o")):
        bin_ids = np.minimum((p * 10).astype(int), 9)
        buckets = [(float(p[m].mean()), float(labels[m].mean()), int(m.sum()))
                   for i in range(10) if (m := bin_ids == i).any()]
        x, y, n = map(np.asarray, zip(*buckets))
        b.plot(x, y, color=color, linewidth=1.45, alpha=.85, label=name)
        b.scatter(x, y, s=15 + 75 * n / len(p), color=color, marker=marker, zorder=3)
        reliability[name] = (float(np.mean((p - labels) ** 2)), float(np.average(np.abs(x - y), weights=n)))
    b.set(xlim=(-.03, 1.03), ylim=(-.05, 1.05), xlabel="分箱平均预测概率", ylabel="观测恶性比例")
    b.xaxis.set_major_locator(MultipleLocator(.2))
    b.yaxis.set_major_locator(MultipleLocator(.2))
    handles, names = b.get_legend_handles_labels()
    b.legend([handles[i] for i in (1, 2, 0)], [names[i] for i in (1, 2, 0)], loc="upper left",
             bbox_to_anchor=(.005, .978), fontsize=8.8)
    old_stats, new_stats = reliability.values()
    fig.text(.543, .066, f"Brier  {old_stats[0]:.4f} → {new_stats[0]:.4f}    ·    ECE  {old_stats[1]:.4f} → {new_stats[1]:.4f}",
             size=9.3, color=NAVY, weight="bold")
    fig.text(.543, .026, "十个等宽概率箱  ·  点大小随箱内样本数增加", size=8.05, color=SLATE)
    context["calibration_qa"] = {
        "cohort_images": len(labels), "malignant": int(labels.sum()), "equal_width_bins": 10,
        "old": {"brier": old_stats[0], "ece": old_stats[1]},
        "new": {"brier": new_stats[0], "ece": new_stats[1]},
    }
    return fig, [a, b]


def fig5(context):
    e5, base, champion = (context[k] for k in ("e5", "base", "champion"))
    refs = e5["references"]
    fig, (a, b, c) = quantitative(5, 3, left=.067, right=.967, bottom=.22, top=.745, wspace=.46)
    header(fig, "五折与亚组泛化", f"Dataset A 五折 OOF  ·  E5-A 主选  {official(champion):.3f}")
    panel(a, "a", "逐折官方分")
    panel(b, "b", "亚组官方分增益")
    panel(c, "c", f"Best-F1  ·  阈值 {champion['ult']['best_f1_conf']:.3f}")
    results = [
        ("R5ab", base, SLATE, "s"), ("E3c", refs[E3C][BETA075], BLUE, "^"),
        ("E4-v2", refs["E4v2_Champion"][BETA075], AMBER, "D"), ("E5-A", champion, TEAL, "o"),
    ]
    for label, result, color, marker in results:
        a.plot(range(5), result["fold_ult_scores"], color=color, marker=marker, label=label,
               lw=1.9 if color == TEAL else 1.1, ms=5 if color == TEAL else 3.8)
    comparisons = champion["comparisons"]
    wins_base = comparisons[f"{BASE}/{BETA1}"]["fold_win_count"]
    wins_e4 = comparisons[f"E4v2_Champion/{BETA075}"]["fold_win_count"]
    a.set(ylim=(79.2, 89.8), ylabel="官方分")
    a.set_xticks(range(5), [f"Fold {i}" for i in range(5)], fontsize=8.6)
    a.yaxis.set_major_locator(MultipleLocator(2))
    a.grid(axis="y")
    a.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=4,
             handlelength=1.1, columnspacing=.8, fontsize=7.8)
    fig.text(.067, .036, f"优于 R5ab  {wins_base}/5 折    ·    优于 E4-v2  {wins_e4}/5 折", color=TEAL, size=9.2, weight="bold")

    quartiles = ["Q1", "Q2", "Q3", "Q4"]
    resolutions = ["768x576", "1024x768", "1260x910", "1552x873", "other_res"]
    labels, deltas = [], []
    for dimension, keys in (("size_quartile", quartiles), ("resolution", resolutions)):
        for key in keys:
            labels.append(key.replace("x", "×"))
            deltas.append(champion["subgroups"][dimension][key]["score_100"] -
                          base["subgroups"][dimension][key]["score_100"])
    rows = [9, 8, 7, 6, 4.45, 3.45, 2.45, 1.45, .45]
    b.barh(rows, deltas, height=.56, color=[NAVY] * 4 + [TEAL] * 5)
    b.set_yticks(rows, labels, fontsize=8.6)
    b.tick_params(axis="y", length=0)
    for y, delta in zip(rows, deltas):
        b.text(delta + .10, y, f"{delta:+.2f}", va="center", color=INK, size=8.1)
    b.set(xlim=(0, 5.68), ylim=(-.35, 9.67), xlabel="Δ 官方分 vs R5ab")
    b.xaxis.set_major_locator(MultipleLocator(1))
    q_wins = sum(d > 0 for d in deltas[:4])
    r_wins = sum(d > 0 for d in deltas[4:])
    fig.text(.416, .066, f"尺寸四分位 {q_wins}/4    ·    分辨率分组 {r_wins}/5", color=TEAL, size=9.0, weight="bold")

    cm = np.asarray(champion["cm_best_f1"])
    cm25 = np.asarray(champion["cm25"])
    assert int(cm[:, 1].sum()) == int(cm25[:, 1].sum()) == e5["standalone"]["Single_dfinel_s2026"]["top_localization"]["malignant"]["images"]
    frac = cm / cm.sum(axis=0, keepdims=True)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("matrix", ["#F3F6FA", "#C4E5E0", TEAL, NAVY])
    c.set(xlim=(0, 3), ylim=(3, 0), xlabel="真实类别", ylabel="预测类别")
    c.set_xticks([.5, 1.5, 2.5], ["良性", "恶性", "背景"])
    c.set_yticks([.5, 1.5, 2.5], ["良性", "恶性", "背景"])
    c.tick_params(length=0)
    c.spines[["left", "bottom"]].set_visible(False)
    for i, row in enumerate(cm):
        for j, count in enumerate(row):
            f = frac[i, j]
            rect(c, j + .017, i + .017, .966, .966, cmap(f))
            color = "white" if f > .5 else INK
            c.text(j + .5, i + .408, f"{count:d}", color=color, ha="center", va="center", size=15, weight="bold")
            c.text(j + .5, i + .69, f"{f:.1%}", color=color, ha="center", va="center", size=9.0)
    pr = champion["pr_at_exact_best_f1"]
    tails = champion["secondary_predictions_at_operating_points_before_max_det"]
    assert tails["cm25"] == tails["best_f1_cm"] == 0
    fig.text(.714, .087, f"Macro P {pr['macro']['precision']:.3f} / R {pr['macro']['recall']:.3f}   ·   Mal R {pr['malignant']['recall']:.1%}",
             size=8.9, weight="bold", color=NAVY)
    fig.text(.714, .041, f"列百分比  ·  次类误报 {tails['best_f1_cm']}（0.25 与 Best-F1）", size=8.2, color=SLATE)
    context["confusion_qa"] = {"threshold": champion["ult"]["best_f1_conf"], "cm_best_f1": cm.tolist(),
                               "cm25": cm25.tolist(), "secondary_at_thresholds": tails}
    return fig, [a, b, c]


def clinical_cases(context):
    rows, targets, base = context["cohort"]
    e5_candidates = read_pickle("outputs/r6_e5a/geometry_e5a.pkl")["variants"][context["e5"]["q24_control_geometry"]]
    e2_ious = top_ious(context["e2_geometry"], targets)
    base_by_image = by_image(base)
    scores = {key: {} for key in ("tight", "mask", "cnx", "swin")}
    for fold in sorted({int(row["fold"]) for row in rows.values()}):
        saved = read_pickle(f"outputs/r6_e5a/s2_e5a_fold_{fold}.pkl")["scores"]
        for name in scores:
            assert not scores[name].keys() & saved[name].keys()
            scores[name].update(saved[name])
    records = []
    for fn, part in by_image(e5_candidates).items():
        truth, gt = targets[fn]
        old = max(base_by_image[fn], key=lambda x: x["s_loc"])
        new = max(part, key=lambda x: x["s_loc"])
        p_old = .5 * old["p_det"] + .25 * (old["p_cls_conv"] + old["r5b_p_cls"])
        p_new = .6 * new["p_det_tri_bag"] + .4 * np.mean([table[box_key(new)] for table in scores.values()])
        old_box, new_box = corners(old["ref_bbox"]), corners(new["ref_bbox"])
        old_iou, new_iou = overlap(gt, old_box), overlap(gt, new_box)
        primary = int(p_new >= .50)
        secondary = min(.249, .48 * new["s_loc"] * min(p_new, 1 - p_new) ** .75 * np.sqrt(new["q_matched_24v"]))
        records.append({
            "filename": fn, "group": rows[fn]["group_id"], "truth": truth, "gt": gt,
            "old": old_box, "new": new_box, "p_old": p_old, "p_new": float(p_new), "primary": primary,
            "old_iou": old_iou, "new_iou": new_iou, "e2_iou": e2_ious[fn],
            "delta": new_iou - old_iou, "tail": float(secondary),
        })
    assert len(records) == context["e5"]["dataset"]["images"]
    local_miss = [r for r in records if r["truth"] == 1 and r["new_iou"] < .5]
    assert len(local_miss) == 1
    selected = []
    used_groups = {local_miss[0]["group"]}

    def take(title, candidates, rank):
        case = max((r for r in candidates if r["group"] not in used_groups), key=rank, default=None)
        if case is not None:
            used_groups.add(case["group"])
            selected.append((title, case))

    successes = [r for r in records if r["new_iou"] >= .5 and r["truth"] == r["primary"]]
    take("恶性定位救回", [r for r in successes if r["truth"] == 1 and min(r["old_iou"], r["e2_iou"]) < .5],
         lambda r: r["new_iou"] - min(r["old_iou"], r["e2_iou"]))
    take("恶性类别纠正", [r for r in successes if r["truth"] == 1 and r["p_old"] < .5 and r["old_iou"] >= .5],
         lambda r: (r["p_new"] - r["p_old"], r["new_iou"]))
    take("恶性框更接近标注", [r for r in successes if r["truth"] == 1 and r["delta"] > 0],
         lambda r: r["delta"])
    take("良性框更接近标注", [r for r in successes if r["truth"] == 0 and r["delta"] > 0],
         lambda r: r["delta"])
    for _ in range(4 - len(selected)):
        take("定位改善", [r for r in successes if r["delta"] > 0], lambda r: r["delta"])
    errors = [r for r in records if r["truth"] == 1 and r["primary"] == 0 and r["new_iou"] > .90]
    for _ in range(3):
        take("定位准确 · 恶性误判良性", errors, lambda r: (r["new_iou"], -r["p_new"]))
    selected.append(("恶性 Top-1 定位遗漏", local_miss[0]))
    assert len(selected) == 8 and len({r["group"] for _, r in selected}) == 8
    rescue_pool = sum(r["truth"] == 1 and min(r["old_iou"], r["e2_iou"]) < .5 for r in successes)
    return selected, len(errors), rescue_pool


# Margins of the reviewed Dataset A crops that contain scanner overlays.
# Coordinates are the excluded fractions of the crop (left, top, right, bottom).
SCANNER_MARGINS = {
    "G530": (.217, .174, .240, .0),
    "G578": (.132, .052, .194, .024),
    "G251": (.0, .055, .0, .0),
    "G312": (.067, .166, .085, .0),
    "G600": (.0, .0, .0, .0),
    "G604": (.0, .0, .0, .0),
    "G506": (.062, .121, .064, .0),
    "G570": (.131, .0, .135, .0),
}


def fig6(context):
    selected, error_count, rescue_count = clinical_cases(context)
    fig = plt.figure(figsize=SIZES[5])
    fig.text(.028, .951, "定位获益与残余误差", size=18, weight="bold", color=NAVY, va="center")
    fig.text(.028, .905, "Dataset A 五折 OOF  ·  每图按 s_loc 选 Top-1  ·  原始灰阶局部视野",
             color=SLATE, size=9.1, va="center")
    handles = [Line2D([], [], color=col, lw=2.0, ls=ls, label=label) for col, ls, label in
               [(GT_COLOR, "-", "GT"), (AMBER, "--", "R5ab"), (BEN_COLOR, "-", "E5-A 良性"), (MAL_COLOR, "-", "E5-A 恶性")]]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.977, .968), ncol=4,
               fontsize=8.8, handlelength=1.45, columnspacing=1.3)
    grid = fig.add_gridspec(2, 4, left=.029, right=.971, bottom=.084, top=.87, wspace=.052, hspace=.20)
    fig.text(.029, .038, "p_fuse 为恶性概率  ·  tail 为次类 cmSafeDual 分数  ·  裁去设备叠字，保留灰阶与纵横比",
             size=9.0, color=SLATE)
    cases = []
    for index, (title, case) in enumerate(selected):
        ax = fig.add_subplot(grid[index // 4, index % 4])
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
        ax.set_frame_on(False)
        col = TEAL if index < 4 else RED
        rect(ax, 0, .75, 1, .25, PALE if index < 4 else "#FFF3F3")
        ax.text(.036, .928, f"{chr(97 + index)}", va="center", weight="bold", size=11, color=col)
        ax.text(.121, .928, title, va="center", weight="bold", size=10.0, color=col)
        ax.text(.036, .841, f"IoU {case['old_iou']:.3f} → {case['new_iou']:.3f} ({case['delta']:+.3f})",
                va="center", size=8.6, color=INK)
        ax.text(.036, .663, f"p_fuse {case['p_old']:.3f} → {case['p_new']:.3f}   /   tail {case['tail']:.3f}",
                va="center", size=8.3, color=INK)
        # Use a fixed display aspect ratio while preserving pixel geometry and all box edges.
        bounds = ax.get_position()
        fig_ratio = fig.get_figwidth() / fig.get_figheight()
        view = ax.inset_axes([0, 0, 1, .605])
        view.set_axis_off()
        image_path = ROOT / "datasetA_train/images" / case["filename"]
        with Image.open(image_path) as image:
            pixels = np.asarray(image.convert("L"))
        h, w = pixels.shape
        scale = np.array([w, h, w, h])
        regions = np.array([case[name] for name in ("gt", "old", "new")]) * scale
        limits_min, limits_max = regions[:, :2].min(axis=0), regions[:, 2:].max(axis=0)
        center = (limits_min + limits_max) * .5
        ratio = bounds.width * fig_ratio / (bounds.height * .605)
        extent = (limits_max - limits_min) * (1.22 if index == 7 else 1.64)
        view_h = max(extent[1], extent[0] / ratio)
        size = np.array([view_h * ratio, view_h])
        size = np.minimum(size, [w, h])
        low = np.floor(np.clip(center - size / 2, 0, [w, h] - size)).astype(int)
        high = np.minimum(np.ceil(low + size).astype(int), [w, h])
        margins = np.asarray(SCANNER_MARGINS[case["group"]]).reshape(2, 2) * (high - low)
        tissue_min = low + np.ceil(margins[0]).astype(int)
        tissue_max = high - np.ceil(margins[1]).astype(int)
        assert np.all(tissue_min <= limits_min) and np.all(tissue_max >= limits_max), case["group"]
        x0, y0 = tissue_min
        x1, y1 = tissue_max
        view.add_patch(Rectangle(low, *(high - low), facecolor="#090C0D", edgecolor="none", zorder=-1))
        view.imshow(pixels[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255,
                    interpolation="nearest", extent=(x0, x1, y1, y0), aspect="equal")
        outlines = [(0, GT_COLOR, "-", 2.0), (2, MAL_COLOR if case["primary"] else BEN_COLOR, "-", 1.35),
                    (1, AMBER, "--", 1.0)]
        for region_idx, color, linestyle, line_width in outlines:
            x0, y0, x1, y1 = regions[region_idx]
            view.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color,
                                     lw=line_width, linestyle=linestyle))
        view.set(xlim=(low[0], high[0]), ylim=(high[1], low[1]))
        cases.append({**{k: case[k] for k in ("group", "truth", "primary", "old_iou", "new_iou",
                                              "e2_iou", "p_old", "p_new", "tail")},
                      "panel": chr(97 + index), "label": title, "visible_crop_xyxy_px": [*map(int, tissue_min), *map(int, tissue_max)]})
    context["clinical_qa"] = {
        "selection_cohort": len(context["cohort"][0]), "high_iou_malignant_as_benign_pool": error_count,
        "selection_unit": "one case per duplicate-isolated group", "cases": cases,
        "malignant_top1_rescues_with_correct_primary_class": rescue_count,
        "morphology": "Source annotations contain boxes and binary classes. No BI-RADS grade is asserted.",
    }
    # Main axes are equal-layout panels. Inset image aspect ratios preserve acquisition geometry.
    return fig, fig.axes


def audit_scripts():
    default = Path.home() / ".gemini/config/plugins/nature-skills/skills/nature-figure/scripts"
    return Path(os.environ.get("NATURE_FIGURE_SCRIPTS", default))


def checked_audit(command):
    completed = subprocess.run([sys.executable, "-B", str(audit_scripts() / command[0]), *command[1:]],
                               cwd=ROOT, capture_output=True, text=True, check=False)
    if completed.returncode:
        print(completed.stdout)
        print(completed.stderr, file=sys.stderr)
        raise RuntimeError(f"{command[0]} exited {completed.returncode} for {command[1]}")
    return completed.stdout


def audit_export(stem, alignment):
    import pymupdf

    prefix = OUT / stem
    pdf = prefix.with_suffix(".pdf")
    png = prefix.with_suffix(".png")
    collision = prefix.with_suffix(".collision.json")
    checked_audit(["audit_figure_collisions.py", str(pdf.relative_to(ROOT)),
                   "--json-out", str(collision.relative_to(ROOT))])
    checked_audit(["audit_pdf_text.py", str(pdf.relative_to(ROOT))])
    text_report = json.loads(checked_audit(["audit_pdf_text.py", str(pdf.relative_to(ROOT)), "--min-pt", "6.5", "--json"]))
    collision_report = json.loads(collision.read_text())
    assert not collision_report["summary"]["fail"]
    with Image.open(png) as rendered:
        pixels, dpi = rendered.size, rendered.info["dpi"]
    with pymupdf.open(pdf) as doc:
        page = doc[0]
        assert len(doc) == 1
        dimensions = tuple(round(v / 72, 4) for v in (page.rect.width, page.rect.height))
        pdf_text = page.get_text()
        assert not any(glyph in pdf_text for glyph in ("\ufffd", "\u25a1", "\x00"))
        assert str(ROOT) not in pdf_text and str(Path.home()) not in pdf_text
        assert any("NotoSansCJKsc" in font[3] for font in page.get_fonts())
        if stem == STEMS[5]:
            assert len(page.get_image_info()) == 8
        assert not doc.metadata.get("author")
    assert dimensions == SIZES[STEMS.index(stem)]
    assert pixels == tuple(round(v * DPI) for v in dimensions)
    assert all(abs(v - DPI) < .1 for v in dpi)
    return {
        "figure": stem, "size_inches": dimensions, "png_size_px": pixels, "png_dpi": DPI,
        "pdf_bytes": pdf.stat().st_size, "png_bytes": png.stat().st_size,
        "collision": {"verdict": collision_report["verdict"], **collision_report["summary"]},
        "alignment": {"verdict": alignment["verdict"], "tolerance_pt": 1.5, "gutter_tolerance_pt": 1.5}
        if alignment else {"verdict": "NOT APPLICABLE"},
        "text": {"verdict": "PASS", "minimum_pt": text_report["minimum_found_pt"],
                 "below_5pt": 0, "below_6_5pt": text_report["below_minimum_count"]},
    }


def load_context():
    context = {f"e{key}": archive(key) for key in ("1", "2", "3", "4", "4v2", "5a")}
    context["e5"] = context.pop("e5a")
    e5 = context["e5"]
    selected = e5["detection"][e5["q24_control_geometry"]][FUSION + "_q24"]
    context.update(champion=selected[BETA075], strict=selected[STRICT], base=e5["references"][BASE][BETA1],
                   cohort=read_cohort(), e3_geometry=read_pickle("outputs/r6_e3/geometry_e3.pkl")["variants"])
    context["e2_geometry"] = read_pickle("outputs/r6_e2/fusion_candidates_e2.pkl")["groups"][E2]
    rows = context["cohort"][0]
    assert (len(rows), len({r["group_id"] for r in rows.values()})) == (e5["dataset"]["images"], e5["dataset"]["groups"])
    return context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=int, choices=range(1, 7), help="regenerate one figure and audit its exports")
    args = parser.parse_args()
    sys.path.insert(0, str(audit_scripts()))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    OUT.mkdir(parents=True, exist_ok=True)
    context = load_context()
    manifest = {"dataset": "Dataset A", "evaluation": context["e5"]["dataset"], "figures": []}
    figures = (fig1, fig2, fig3, fig4, fig5, fig6)
    indices = [args.figure - 1] if args.figure else range(len(figures))
    failures = []
    warnings.filterwarnings("error", message=r"Glyph .* missing from font")
    with TemporaryDirectory(prefix="r6_figure_fonts_") as fonts:
        font_style(fonts)
        for i in indices:
            stem = STEMS[i]
            print(f"Rendering {stem}", flush=True)
            fig, axes = figures[i](context)
            alignment = require_matplotlib_panel_alignment(
                fig, axes=axes, tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True,
                require_panel_labels=i in (1, 2, 3, 4),
                json_out=OUT / f"{stem}.alignment.json",
            ) if axes else None
            fig.savefig(OUT / f"{stem}.pdf", dpi=DPI, metadata={"Title": stem, "Author": "", "CreationDate": None})
            fig.savefig(OUT / f"{stem}.png", dpi=DPI, metadata={"Title": stem, "Author": ""})
            plt.close(fig)
            try:
                manifest["figures"].append(audit_export(stem, alignment))
            except RuntimeError as error:
                failures.append(str(error))
    if failures:
        raise RuntimeError("\n".join(failures))
    if args.figure is None:
        manifest.update(calibration=context["calibration_qa"], confusion=context["confusion_qa"],
                        clinical=context["clinical_qa"])
        write_json(OUT / "figures_qa_summary.json", manifest)


if __name__ == "__main__":
    main()
