#!/usr/bin/env python3
"""
Compile the upgraded ISICDM 2026 Challenge 2 `technical_report.pdf` (strictly 8 balanced pages,
within official 3-8 page limit) synchronized 100% with the latest M6 achievements and 11-slide Defense PPTX:
  - Unified Navy (#0F2D52) + Clinical Teal (#0B7285) + Crimson (#B42318) academic editorial design
  - Embeds all 8 upgraded figures (`docs/figures_r6_v3/`), including the new real-ultrasound 4-zone
    architecture diagram (Fig 2), aspect-aligned clinical cases (Fig 7), and Test B 6-panel showcase (Fig 8)
  - Clean academic mathematical typesetting with numbered equations (1)-(3) and non-wrapping booktabs tables
  - Compact file size (~3-5 MB vs 26 MB) with crisp 240-DPI charts and high-quality ultrasound imagery
  - Strict anonymity, zero internal R&D jargon, and 100% JSON-verified quantitative consistency.
"""

import hashlib
import json
import os
import re
import tempfile
import pymupdf
from fontTools.subset import Subsetter, Options as SubsetOptions
from fontTools.ttLib import TTFont

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
FIG_DIR = os.path.join(ROOT, "docs", "figures_r6_v3")
OUT_PDF = os.path.join(ROOT, "docs", "technical_report.pdf")
SC_FONT_DIR = os.path.join(ROOT, "projects", "isicdm2026_defense_bluegold_20261210", "tools", "sc_fonts")

REPLAY_EVAL = os.path.join(ROOT, "outputs", "r6_e5b", "replay_audit_r6_fp16", "replay_eval_summary.json")
TESTB_META = os.path.join(ROOT, "outputs", "r6_e5b", "sub_champion_r6_testB", "predictions.json")
TESTB_SANITY = os.path.join(ROOT, "outputs", "r6_e5b", "sub_champion_r6_testB", "aggregate_sanity_vs_r5ab.json")


def build_html(replay_eval, testb_meta, testb_sanity):
    tb_sum = testb_meta["meta"]["export_summary"]
    tb_sha = tb_sum["csv_sha256"][:16]
    tb_sec = testb_meta["meta"]["elapsed_sec"]
    tb_ms = testb_meta["meta"]["ms_per_image"]
    rp_ult = replay_eval["official_score_ult"]
    rp_diff = replay_eval["abs_diff_ult"]
    mal_pct_b = 100.0 * tb_sum["top1_malignant"] / max(tb_sum["top1_benign"] + tb_sum["top1_malignant"], 1)

    css = """
    @font-face { font-family: "LATIN"; src: url("DejaVuSans.ttf"); }
    @font-face { font-family: "LATIN"; font-weight: bold; src: url("DejaVuSans-Bold.ttf"); }
    @font-face { font-family: "MATH"; src: url("DejaVuSerif.ttf"); }
    @font-face { font-family: "MATHI"; src: url("DejaVuSerif-Italic.ttf"); }
    @font-face { font-family: "MONO"; src: url("DejaVuSansMono.ttf"); }
    @font-face { font-family: "SC"; src: url("sc_regular_sub.otf"); }
    @font-face { font-family: "SC"; font-weight: bold; src: url("sc_bold_sub.otf"); }

    body {
      font-family: "SC", "LATIN", sans-serif;
      font-size: 8.35pt;
      line-height: 1.38;
      color: #1E293B;
      margin: 0;
    }
    .top-bar {
      width: 100%;
      border-collapse: collapse;
      margin: 0 0 6pt 0;
    }
    .top-bar td {
      padding: 0;
      border: none;
      height: 3pt;
    }
    .title-block {
      border-bottom: 1.4pt solid #0F2D52;
      padding-bottom: 5.5pt;
      margin-bottom: 6pt;
      text-align: center;
    }
    .title-main {
      font-size: 13.8pt;
      font-weight: bold;
      color: #0F2D52;
      line-height: 1.28;
      margin: 0 0 2.5pt 0;
    }
    .title-sub {
      font-size: 8.35pt;
      color: #475569;
      margin: 0;
    }
    .abstract-box {
      background-color: #F8FAFC;
      border-left: 3pt solid #0F2D52;
      border-top: 0.4pt solid #E2E8F0;
      border-right: 0.4pt solid #E2E8F0;
      border-bottom: 0.4pt solid #E2E8F0;
      padding: 5.5pt 8.5pt;
      margin: 4pt 0 5.5pt 0;
      font-size: 8.15pt;
      line-height: 1.37;
    }
    .kpi-grid {
      width: 100%;
      border-collapse: collapse;
      margin: 0 0 5.5pt 0;
      page-break-inside: avoid;
    }
    .kpi-card {
      width: 25%;
      background-color: #F8FAFC;
      border: 1.5pt solid #FFFFFF;
      border-top: 2.2pt solid #0F2D52;
      padding: 3.8pt 4.5pt;
      text-align: center;
      vertical-align: top;
    }
    .kpi-card.teal { border-top-color: #0B7285; }
    .kpi-card.crimson { border-top-color: #B42318; }
    .kpi-num {
      font-size: 11.4pt;
      font-weight: bold;
      color: #0F2D52;
      line-height: 1.15;
    }
    .kpi-card.teal .kpi-num { color: #0B7285; }
    .kpi-card.crimson .kpi-num { color: #B42318; }
    .kpi-lbl {
      font-size: 7.1pt;
      font-weight: bold;
      color: #334155;
      margin-top: 1.5pt;
      line-height: 1.2;
    }
    .kpi-sub {
      font-size: 6.7pt;
      color: #64748B;
      margin-top: 0.8pt;
      line-height: 1.18;
    }
    h1 {
      font-size: 10.6pt;
      font-weight: bold;
      color: #0F2D52;
      border-bottom: 0.85pt solid #CBD5E1;
      padding-bottom: 1.8pt;
      margin: 7pt 0 3.8pt 0;
      page-break-after: avoid;
    }
    h2 {
      font-size: 9.05pt;
      font-weight: bold;
      color: #0B7285;
      margin: 5pt 0 2.2pt 0;
      page-break-after: avoid;
    }
    p {
      margin: 0 0 3.4pt 0;
      text-align: left;
    }
    ul, ol {
      margin: 1.8pt 0 3.6pt 0;
      padding-left: 14pt;
    }
    li {
      margin-bottom: 1.6pt;
    }
    .eq-tbl {
      width: 100%;
      border-collapse: collapse;
      margin: 3.2pt 0 4.2pt 0;
      background-color: #F8FAFC;
      border: 0.5pt solid #CBD5E1;
      border-left: 2.5pt solid #0B7285;
      page-break-inside: avoid;
    }
    .eq-tbl td {
      border: none;
      padding: 3.8pt 6pt;
      vertical-align: middle;
    }
    .eq-body {
      text-align: center;
      font-family: "MATH", "SC", serif;
      font-size: 8.35pt;
      color: #0F172A;
      letter-spacing: 0.1pt;
    }
    .eq-body i {
      font-family: "MATHI", "MATH", serif;
    }
    .eq-num {
      width: 28pt;
      text-align: right;
      font-family: "LATIN", sans-serif;
      font-size: 8.0pt;
      color: #475569;
    }
    .callout {
      background-color: #F2FAFB;
      border: 0.5pt solid #BEE3E8;
      border-left: 2.6pt solid #0B7285;
      padding: 4.2pt 7pt;
      margin: 3.5pt 0 4.5pt 0;
      font-size: 8.0pt;
      line-height: 1.35;
      page-break-inside: avoid;
    }
    .code-box {
      background-color: #F1F5F9;
      border: 0.55pt solid #CBD5E1;
      border-left: 2.5pt solid #0F2D52;
      padding: 3.6pt 6.5pt;
      margin: 2.5pt 0 4pt 0;
      font-family: "MONO", "SC", monospace;
      font-size: 6.95pt;
      line-height: 1.28;
      color: #0F172A;
      white-space: pre-wrap;
      page-break-inside: avoid;
    }
    .pb { page-break-before: always; }
    .keep { page-break-inside: avoid; }

    table.data {
      width: 100%;
      border-collapse: collapse;
      margin: 2.5pt 0 4.8pt 0;
      font-size: 7.45pt;
      line-height: 1.28;
      page-break-inside: avoid;
    }
    table.data thead tr {
      border-top: 1.3pt solid #0F2D52;
      border-bottom: 0.85pt solid #0F2D52;
      background-color: #F1F5F9;
    }
    table.data tbody tr:last-child {
      border-bottom: 1.3pt solid #0F2D52;
    }
    table.data th, table.data td {
      padding: 1.75pt 2.8pt;
      text-align: center;
      border-bottom: 0.35pt solid #E2E8F0;
      vertical-align: middle;
    }
    table.data th:first-child, table.data td:first-child {
      text-align: left;
    }
    table.data .left { text-align: left; }
    .hl {
      background-color: #EAF3FA;
      font-weight: bold;
    }
    .hl-teal {
      background-color: #EDF8F9;
      font-weight: bold;
    }
    .sec-row td {
      background-color: #F8FAFC;
      font-weight: bold;
      color: #334155;
      text-align: left !important;
      padding: 2.2pt 3.5pt;
    }
    .tag-ok {
      color: #0B7285;
      font-weight: bold;
    }
    .tag-no {
      color: #B42318;
      font-weight: bold;
    }
    .cap-t {
      font-size: 8.0pt;
      font-weight: bold;
      color: #0F2D52;
      margin: 4pt 0 2pt 0;
      page-break-after: avoid;
    }
    .fig-wrap {
      text-align: center;
      margin: 3.5pt 0 5pt 0;
      page-break-inside: avoid;
    }
    .fig-wrap img {
      max-width: 100%;
      height: auto;
    }
    .cap-f {
      font-size: 7.6pt;
      color: #334155;
      text-align: left;
      margin-top: 2.2pt;
      line-height: 1.32;
    }
    .note-s {
      font-size: 7.4pt;
      color: #475569;
      margin: -2pt 0 4pt 0;
      line-height: 1.3;
    }
    .refs {
      font-size: 6.85pt;
      line-height: 1.20;
      color: #334155;
    }
    .refs p {
      margin: 0 0 1.05pt 0;
      text-indent: -13.5pt;
      padding-left: 13.5pt;
    }
    code {
      font-family: "MONO", "SC", monospace;
      font-size: 7.55pt;
      color: #0F2D52;
    }
    .m { font-family: "MATH", "SC", serif; font-style: italic; }
    """

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{css}</style></head><body>

<!-- ==================== PAGE 1 ==================== -->
<table class="top-bar"><tr><td style="width:24%; background:#0B7285;"></td><td style="width:76%; background:#0F2D52;"></td></tr></table>
<div class="title-block">
  <div class="title-main">四流对称认知定位与全图四分区抗饱和判别：<br>ISICDM 2026 乳腺超声结节检测与分类技术报告</div>
  <div class="title-sub">ISICDM 2026 挑战赛赛道二 · 严格赛前非医学开源预训练与数据集 A 零泄露五折固定末轮验证体系（M6 框架）</div>
</div>

<div class="abstract-box">
  <b>摘要：</b>面向 ISICDM 2026 乳腺超声结节识别与良恶性分类挑战赛（官方百分制权重：<code>mAP@50:95</code> 占 75%、<code>mAP@50</code> 占 15%、恶性 <code>AP@50</code> 占 10%），本方案严格遵守赛前非医学开源预训练与仅基于官方数据集 A（637 张）建模的合规红线，聚焦攻克小样本多机型超声影像中<b>声影模糊边界的高阈值定位敏感</b>与<b>传统局部裁剪诱发二阶段过自信饱和</b>两大核心瓶颈。本文提出两阶段解耦框架 <b><code>M6 (Ours)</code></b>：（1）一阶段耦合局部无锚框 CNN（<code>YOLOv8m</code>）、全局可变形 Transformer（<code>RT-DETR-l</code>）与双独立随机种子细粒度分布精修检测器（<code>D-FINE-L</code>，原生 33-bin FDR），设计<b>四流对称流内认知方差加权投票</b>，各流独立估计视角内方差以消除跨种子中心偏移污染，叠加外层嵌套四边半收缩亚像素校准与全视角几何一致度 <code>√q24</code>；（2）二阶段在局部双视角分支基础上引入<b>全图四解剖分区抗饱和双主干</b>（<code>ConvNeXt-S-v2 512</code> + 层级 <code>Swin-B-384</code>），在整幅超声特征图上同步池化瘤内、瘤周、后方声影与同深度健康参考四区及差值特征，辅以标签平滑、平方根逆频加权与解剖流形 Mixup，将极端过自信比例（<code>|logit|≥4.2</code>）由 <code>72.1%–93.4%</code> 降至 <b><code>0.8%</code></b>（独立 <code>ROC-AUC=0.9769, LogLoss=0.1781</code>）；（3）融合三族检测概率与四分支二阶段概率（60:40），以工作点安全尾部校准（<code>cmSafeDual β=0.75</code>）将次类封顶于 <code>&lt;0.25</code>，实现工作点零次类误报。在锁定 11 组同源图像（625 独立图像组）的数据集 A 五折固定末轮零泄露验证中，<b><code>M6</code></b> 取得官方总分 <b><code>85.844</code></b>（较最强单模型 <code>B4: RT-DETR-l</code> 高 <b><code>+7.10</code></b> 分，较双范式解耦基线 <code>M1</code> 净增 <b><code>+1.800</code></b> 分，5/5 折全胜且 5,000 次配对 Bootstrap <code>0/5,000</code> 反向），恶性 <code>AP@90</code> 达 <code>51.7%</code>、<code>AP@95</code> 翻至 <code>4.39×</code>，严格单框单类 <code>1Cls</code> 同步突破至 <b><code>80.506</code></b>（<code>p=0.0196</code>）。
</div>

<table class="kpi-grid">
  <tr>
    <td class="kpi-card">
      <div class="kpi-num">85.844</div>
      <div class="kpi-lbl">五折官方综合得分</div>
      <div class="kpi-sub">较 B4 +7.10 · 较 M1 +1.80</div>
    </td>
    <td class="kpi-card teal">
      <div class="kpi-num">82.57%</div>
      <div class="kpi-lbl">高阈值 mAP@50:95</div>
      <div class="kpi-sub">恶性 AP@90 51.7% · AP@95 4.39×</div>
    </td>
    <td class="kpi-card crimson">
      <div class="kpi-num">80.506</div>
      <div class="kpi-lbl">严格单框单类 1Cls</div>
      <div class="kpi-sub">较 M1 +1.573 (p = 0.0196)</div>
    </td>
    <td class="kpi-card teal">
      <div class="kpi-num">0.8% / 0.9769</div>
      <div class="kpi-lbl">极端饱和 / 独立 AUC</div>
      <div class="kpi-sub">饱和由 72–93% 骤降 · 零医疗外数</div>
    </td>
  </tr>
</table>

<h1>1. 问题建模、临床核心瓶颈与零泄露验证协议</h1>
<p>乳腺灰阶 B 超具有鲜明的声学传播方向性与多厂商设备异质性 [18–20]：良性纤维腺瘤多呈横径大于纵径、包膜光整且伴后方回声增强；恶性浸润性病变常表现为纵横比 &gt; 1、边界毛刺分叶及明显后方声影衰减。官方数据集 A 共 637 张临床图像（良性 499 例、恶性 138 例，恶性占比 21.7%），覆盖 9 种机型分辨率（以 <code>768×576</code> 占 59.2%、<code>1552×873</code> 占 14.8%、<code>1024×768</code> 占 12.9%、<code>1260×910</code> 占 6.4% 为主），其灰阶查找表（LUT）、界面侧边叠字与深度标尺差异显著（图 1），且完整覆盖测试集 B（160 张）全部 6 种分辨率。结合官方评分结构，本任务存在<b>两大核心技术瓶颈</b>：（1）<b>高阈值边界定位极度敏感</b>：<code>mAP@50:95</code> 占总分 75%，后方声影截断与低对比度小结节极易造成数像素边界偏移，直接重挫 <code>AP@90/95</code>；（2）<b>局部裁剪诱发过自信饱和</b>：常规二阶段仅裁剪紧框，丢失瘤周与同深健康组织参照，致使 <code>72.1%–93.4%</code> 预测落入极值区，放大跨机型域偏移。</p>
<p><b>防数据泄露与去挑轮偏倚三防线验证协议：</b>（1）<b>625 独立图像组同源隔离</b>：建模前对 637 张图执行像素精确哈希与感知哈希（pHash）联合聚类，检出 11 组（23 张）重复或同源切面并强制锁入同一折，按类别与分辨率分层构建五折划分（<code>splits/splits_5fold.csv</code>）；（2）<b>固定末轮与 EMA 零挑轮</b>：全部一阶段检测器预先固定 80 轮末轮/EMA 权重（<code>patience=0</code>），二阶段分类器均取固定轮 EMA，彻底禁挑验证集 <code>best.pt</code> 消除乐观偏倚；（3）<b>统计门禁与盲测隔离</b>：全部模块取舍由 625 组 5,000 次分层配对 Bootstrap 95% CI 严格裁决，测试集 B 在方案完全冻结前零接触。</p>

<div class="fig-wrap">
  <img src="fig1_clinical_gallery_v3.jpg" style="width: 515pt;">
  <div class="cap-f"><b>图 1</b> 数据集 A 多机型视觉异质性、BI-RADS 声学定位难点与官方评分权重图谱：上排展示 4 类主流超声设备的全幅界面、测量十字标尺与灰阶/蓝调 LUT 差异；下排聚焦典型良性椭圆及后方声影、极小（Q1）/ 极大（Q4）恶性等高阈值定位瓶颈；底部示意 75% / 15% / 10% 官方权重构成。</div>
</div>

<!-- ==================== PAGE 2 ==================== -->
<h1 class="pb">2. 核心方法：M6 两阶段解耦总体框架</h1>
<p>针对高 IoU 定位权重占优（75%）与跨机型分类校准的双重诉求，本文提出图 2 所示的 <b><code>M6 (Ours)</code></b> 两阶段解耦框架，将超高阈值几何定位、全图解剖感知判别与跨阶段安全校准解耦协同，逐项击破上述瓶颈：</p>

<div class="fig-wrap">
  <img src="fig2_framework_v3.png" style="width: 516pt;">
  <div class="cap-f"><b>图 2</b> <code>M6 (Ours)</code> 两阶段解耦总体技术框架：左侧保持原始超声声学拓扑并施 6 视角多尺度 TTA；阶段一将三类异构范式拆为四条独立流执行对称逆方差加权投票与亚像素校准；阶段二在局部双视角外引入嵌入式真实超声示意的<b>全图四解剖分区双主干</b>（① 瘤内、② 瘤周、③ 后方声影、④ 同深参考）；右侧经 60:40 跨阶段概率融合与工作点安全尾部校准输出最终预测。</div>
</div>

<h2>2.1 物理保真增强与三范式四流异构检测器</h2>
<p>遵循超声数据增强受控研究结论 [17]，全部训练严格禁用垂直翻转（<code>flipud=0</code>）与 90° 旋转，仅施加水平翻转（<code>fliplr=0.5</code>）、±10° 轻度旋转及适度灰阶扰动，完整保留“皮肤表层—腺体结节—后方声影/增强”的物理方向拓扑。单模型对照（表 2）揭示了三类非医学开源检测范式的天然互补性：</p>
<ul>
  <li><b>流 1（<code>YOLOv8m-640</code> [1]）与流 2（<code>RT-DETR-l-640</code> [3]）</b>：<code>YOLOv8m</code> 依托 C2f 局部密集梯度与分布焦点损失（DFL）对清晰包膜亚像素边缘敏感；<code>RT-DETR-l</code> 凭借 HGNetv2 与 AIFI 全局自注意力及 300 路可变形查询解码消除锚框网格量化，单模型分类与召回最强（恶性 <code>AP@50 = 0.8584</code>），推理端以 <code>det_conf ≥ 0.025</code> 滤除查询底噪。两流在 <code>640×{{原向, 翻转}}</code> 上经双层核心框融合（<code>coreWBF</code> [9]：聚类 IoU=0.55，核心 IoU≥0.68 按 <code>s_loc²</code> 加权）形成稳健锚点候选集与基础定位分 <code>s_loc</code>。</li>
  <li><b>流 3 与流 4（双独立随机种子 <code>D-FINE-L</code> [4]）</b>：将边界回归重构为细粒度分布精修（FDR），对四条边各预测 33 个离散分布桶以显式刻画声影模糊边缘的不确定性。单模型对照中，<code>D-FINE-L</code> 单视图恶性 <code>AP@95</code> 即达 <b><code>0.094</code></b>（为 <code>RT-DETR-l</code> 的 4 倍、YOLO 基线的 7–8 倍）。我们在两组完全独立的随机种子下分别训练 5 折固定 80 轮 EMA 权重作为独立流 3 与流 4：两流去相关互补，将单架构恶性漏检由 5 例降至 3 例、共同匹配队列分类 PR-AUC 由 <code>0.9103</code> 跃升至 <b><code>0.9334</code>（+2.31%）</b>。</li>
</ul>

<h2>2.2 四流对称流内认知方差加权投票与外层嵌套亚像素校准</h2>
<p>受边界不确定性方差投票（KL-Loss / Variance Voting [5]）启发，我们在受控实验中发现了两项决定超高 IoU 精度的几何机理：（1）<b>跨流对称方差竞争</b>：若将 <code>D-FINE-L</code> 原生 FDR 偶然方差直接混入缺乏该项的 <code>YOLOv8m / RT-DETR</code> 竞争，<code>D-FINE-L</code> 权重会被系统性压低至仅 <code>11.7%</code>；改为仅在 <code>D-FINE-L</code> 内部用 FDR 方差加权、跨流按对称流内认知方差竞争后，其权重回升至均衡水平并立即在 5/5 折净增。（2）<b>双种子独立拆分为四流（<code>SepSeeds</code>）</b>：同一随机种子的 6 个多尺度翻转视角（<code>{{576, 640, 704}} × 翻转</code>）围绕该模型自身收敛中心波动；若将双种子的 12 个视角合池计算方差，种子间的微小收敛中心偏移会被误计为流内方差 <code>τ²</code>，反而同时降权两个最可靠的边缘模型。因此 <code>M6</code> 将 4 个检测流严格独立计算各自 6 视角均值 <code>μ<sub>m,e</sub></code> 与流内方差 <code>τ²<sub>m,e</sub></code>，按式 (1) 逐边逆方差加权投票，并叠加外层嵌套四边半收缩亚像素校准与去重 NMS（IoU=0.55）：</p>

<table class="eq-tbl">
  <tr>
    <td class="eq-body">
      <i>w</i><sub><i>m,e</i></sub> = <i>S</i><sub><i>m</i></sub> / ( <i>τ</i><sup>2</sup><sub><i>m,e</i></sub> + <i>σ</i><sup>2</sup><sub>px</sub> ) ，&nbsp;&nbsp;&nbsp;
      <i>b</i>*<sub><i>e</i></sub> = [ &Sigma;<sub><i>m</i>=1..4</sub> ( <i>w</i><sub><i>m,e</i></sub> &middot; <i>&mu;</i><sub><i>m,e</i></sub> ) ] / [ &Sigma;<sub><i>m</i>=1..4</sub> <i>w</i><sub><i>m,e</i></sub> ] + 0.5 &middot; &Delta;<sub><i>e</i>,px</sub> / <i>L</i><sub><i>e</i></sub>
    </td>
    <td class="eq-num">(1)</td>
  </tr>
</table>

<p>其中 <code>S<sub>m</sub></code> 为第 <code>m</code> 流匹配视角定位分平方和，<code>σ²<sub>px</sub></code> 为单像素归一化方差下界，<code>L<sub>e</sub></code> 为对应图像宽或高。为严防过拟合，四边偏移 <code>Δ<sub>e,px</sub></code> 在每折均严格排除当前验证折、取其余 4 折 Top-1 匹配残差中位数的一半（五折高度一致，均值仅 <code>[+0.73, +0.16, +0.35, -0.07] px</code>，均不足 0.75 像素）；即便彻底关闭该校准，纯零参数版 <b><code>M6-0</code></b> 仍达 <b><code>85.521</code></b>（表 2），证实核心增益源自四流对称认知融合本身。同时在全部 24 视角（测试集 B 为 5 折 120 视角）上计算无权重匹配重叠均值 <code>q24</code> 作为零训练定位质量代理（受 IoU-Net [10] 与 VarifocalNet [11] 启发），将全集 Top-1 均值 IoU 推升至 <b><code>0.9208</code></b>，恶性 <code>IoU≥0.95</code> 病例由 <code>M1</code> 的 18 例翻倍至 <b><code>39 / 138 (28.3%, 2.17×)</code></b>。</p>

<!-- ==================== PAGE 3 ==================== -->
<h2 class="pb">2.3 全图四解剖分区抗饱和二阶段判别与工作点安全尾部校准</h2>
<p>传统局部裁剪二阶段分支（3 通道 <code>Tight</code> 与 4 通道 <code>BoxMask</code> [14, 15]）虽能精细刻画瘤内微纹理与局部边界晕环，但因丧失周边正常腺体与声影上下文参照，在小样本下产生严重过自信饱和（<code>|logit|≥4.2</code> 分别高达 <b><code>72.1%</code></b> 与 <b><code>93.4%</code></b>），易在多机型增益漂移下引发极端误判。为此本文构建<b>全图四解剖分区抗饱和双主干</b>：将原始全幅超声图像与精修框显式掩膜拼接为 4 通道输入，并行送入现代卷积主干 <code>ConvNeXt-S-v2 (512)</code> [6] 与层级移位窗口主干 <code>Swin-B-384</code> [7]；在多尺度特征图上依据乳腺超声临床阅片解剖拓扑（图 2 中栏实拍示意），同步池化 <b>① 瘤内、② 瘤周、③ 后方声影区、④ 同深度健康对照参考区</b> 四区表征，并显式拼接瘤内/声影相对同深度健康参考区的差值特征（以抵消不同设备的增益与对比度偏移）及 3 维几何先验（对数纵横比、相对面积、归一化中心深度）。训练端引入<b>固定 16 轮 EMA + 标签平滑 0.08 + 平方根逆频样本加权 + 解剖流形 Mixup [8]</b>，将二阶段极端饱和比例由 <code>72.1%–93.4%</code> 压降至 <b><code>0.8%</code></b>，独立 <code>ROC-AUC</code> 跃升至 <b><code>0.9769</code></b>、<code>LogLoss</code> 降至 <b><code>0.1781</code></b>。</p>
<p>在跨阶段融合与决策排序端，将三族一阶段检测连续概率 <code>p<sub>det</sub></code>（<code>YOLOv8m</code>、<code>RT-DETR-l</code> 与双种子 <code>D-FINE-L</code> 按 1:1:1 等权）与全部四分支二阶段均值 <code>p<sub>s2</sub></code> 按式 (2) 执行 <code>60:40</code> 线性融合，取主类 <code>c* = I(p<sub>f</sub> ≥ 0.50)</code>，再施加带后验幂指数 <code>β = 0.75</code> 与视角一致度 <code>√q<sub>24</sub></code> 的工作点安全贝叶斯尾部校准（<code>cmSafeDual</code>，式 (3)）：</p>

<table class="eq-tbl">
  <tr>
    <td class="eq-body">
      <i>p</i><sub>f</sub> = 0.60 &middot; <i>p</i><sub>det</sub> + 0.40 &middot; <i>p</i><sub>s2</sub> ，&nbsp;&nbsp;&nbsp;
      <i>p</i><sub>prim</sub> = <i>p</i><sub>f</sub> &nbsp;(若 <i>c</i>* = 1) &nbsp;或&nbsp; 1 &minus; <i>p</i><sub>f</sub> &nbsp;(若 <i>c</i>* = 0)
    </td>
    <td class="eq-num">(2)</td>
  </tr>
</table>
<table class="eq-tbl">
  <tr>
    <td class="eq-body">
      <i>c</i><sub>prim</sub> = clip( <i>s</i><sub>loc</sub> &middot; <i>p</i><sub>prim</sub><sup>0.75</sup> &middot; &radic;<i>q</i><sub>24</sub> , 0, 1 ) ，&nbsp;&nbsp;&nbsp;
      <i>c</i><sub>sec</sub> = clip( 0.48 &middot; <i>s</i><sub>loc</sub> &middot; (1 &minus; <i>p</i><sub>prim</sub>)<sup>0.75</sup> &middot; &radic;<i>q</i><sub>24</sub> , 0, 0.249 )
    </td>
    <td class="eq-num">(3)</td>
  </tr>
</table>

<p>该校准满足双重保障：一方面次优类得分被严格封顶于 <code>0.249 &lt; 0.25 &lt; τ<sub>BestF1</sub></code>，在 <code>@0.25</code> 与 <code>@Best-F1</code> 工作点下<b>零次类误报</b>（混淆矩阵与单框输出逐格一致）；另一方面为静态灰阶模糊恶性难例保留平滑单调的尾部风险提示，且在严格仅输出单框单类（<code>1Cls</code>）评测口径下同样实现统计显著突破（<b><code>80.506</code></b>，较 <code>M1</code> <code>+1.573, p = 0.0196</code>）。</p>

<h1>3. 训练与推理设置</h1>
<p>全部训练与验证在配备单卡 NVIDIA RTX 3090 (24 GB) 的 Linux 环境下完成（Python 3.10, PyTorch 2.8+cu128, Ultralytics 8.4.216, timm 1.0）。全部 8 个异构模型流均严格按 625 独立图像组五折划分独立训练 5 折（共 40 个模型权重），预先锁死固定训练轮数与末轮/EMA 导出，杜绝验证集早停挑轮偏倚；各流核心超参数、物理保真增强及推理多视角配置汇总于表 1。</p>

<div class="keep">
<div class="cap-t">表 1 八个异构模型流的训练超参数、物理保真增强与推理配置总览（每流 5 折，全程固定轮数零挑轮偏倚）</div>
<table class="data">
  <thead>
    <tr>
      <th style="width: 11%;">模型流角色</th>
      <th style="width: 19%;">主干架构与预训练起点</th>
      <th style="width: 12%;">输入与通道</th>
      <th style="width: 21%;">优化器与固定训练轮数</th>
      <th style="width: 22%;">物理保真增强与正则</th>
      <th style="width: 15%;">推理 TTA 视角</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Stage 1-流 1</td><td><code>YOLOv8m</code> (<code>yolov8m.pt</code>)</td><td><code>640×640</code> (3ch)</td><td>AdamW, lr0=1e-3, bs=16<br><b>固定 80 ep last</b></td><td>禁垂翻, rot±10°, mosaic=0.5<br>（末 15 轮关闭 mosaic）</td><td><code>{{576,640,704}}</code>×翻转<br>= 6 视角</td></tr>
    <tr><td>Stage 1-流 2</td><td><code>RT-DETR-l</code> (<code>rtdetr-l.pt</code>)</td><td><code>640×640</code> (3ch)</td><td>AdamW, lr0=1e-4, bs=12<br><b>固定 80 ep last</b></td><td>禁垂翻, rot±10°, mosaic=0.3<br>（末 15 轮关; conf≥0.025）</td><td><code>{{576,640,704}}</code>×翻转<br>= 6 视角</td></tr>
    <tr class="hl"><td>Stage 1-流 3</td><td><code>D-FINE-L</code>（独立种子 1）</td><td><code>640×640</code> (3ch)</td><td>AdamW 2.5e-5/2e-4, bs=12<br><b>固定 80 ep EMA</b></td><td>5 轮预热+余弦退火, 禁垂翻<br>原生 33-bin FDR 边缘分布</td><td><code>{{576,640,704}}</code>×翻转<br>+ FDR 流内加权</td></tr>
    <tr class="hl"><td>Stage 1-流 4</td><td><code>D-FINE-L</code>（独立种子 2）</td><td><code>640×640</code> (3ch)</td><td>AdamW 2.5e-5/2e-4, bs=12<br><b>固定 80 ep EMA</b></td><td>独立初始化与洗牌, 禁垂翻<br>原生 33-bin FDR 边缘分布</td><td><code>{{576,640,704}}</code>×翻转<br>+ FDR 流内加权</td></tr>
    <tr><td>Stage 2-支 1</td><td><code>ConvNeXt-S</code> Tight</td><td><code>384×384</code> (3ch)</td><td>AdamW 5e-5/5e-4, bs=16<br><b>固定 25 ep EMA</b></td><td>等比 Letterbox 紧框裁剪<br>±8% 框抖动, 水平翻转</td><td>原向 + 水平翻转<br>TTA (×2)</td></tr>
    <tr><td>Stage 2-支 2</td><td><code>ConvNeXt-S</code> BoxMask</td><td><code>384×384</code> (4ch)</td><td>AdamW 5e-5/5e-4, bs=16<br><b>固定 30 ep EMA</b></td><td>非对称扩展 [0.45,0.45,0.45,0.60]<br>+ 显式前景框掩膜通道</td><td>原向 + 水平翻转<br>TTA (×2)</td></tr>
    <tr class="hl-teal"><td>Stage 2-支 3</td><td><code>ConvNeXt-S-v2</code><br>全图四分区</td><td><code>512×512</code> (4ch)</td><td>AdamW 3e-5/3e-4, bs=12<br><b>固定 16 ep EMA</b></td><td>全图四解剖池化 + 差值特征<br>LS=0.08, 逆频加权, 流形 Mixup</td><td>原向 + 水平翻转<br>TTA (×2)</td></tr>
    <tr class="hl-teal"><td>Stage 2-支 4</td><td><code>Swin-B-384</code><br>全图四分区</td><td><code>384×384</code> (4ch)</td><td>AdamW 分层 lr/3e-4, bs=12<br><b>固定 16 ep EMA</b></td><td>层级移位窗口全图四分区<br>LS=0.08, 逆频加权, 流形 Mixup</td><td>原向 + 水平翻转<br>TTA (×2)</td></tr>
  </tbody>
</table>
</div>

<div class="callout">
  <b>推理集成策略与实测计算开销：</b>（1）<b>数据集 A 折外（OOF）验证</b>时，每张验证图严格仅由未见过该图的对应折模型推理（4 流 × 6 视角 = 24 检测视角 + 4 支二阶段 × 2 翻转）；（2）<b>测试集 B 盲测推理</b>时，联合全部 5 折共 40 个权重（120 检测视角 + 20 支二阶段 × 2 翻转）以最大程度抑制小样本方差；（3）<b>实测资源与延迟</b>：<code>D-FINE-L</code> 训练峰值显存仅 <code>10.70 GiB</code>，全量 40 个微调权重文件总计 <code>3.34 GiB</code>；在单张 RTX 3090 上完成测试集 B 全部 160 张图像的全五折 120 视角端到端推理共耗时 <code>{tb_sec:.1f} s</code>（约 <code>{tb_ms/1000.0:.2f} s/图</code>，折合单折部署约 <code>2.5 s/图</code>）。全部推理脚本显式设置 <code>pretrained=False</code> 并内嵌轻量 <code>D-FINE</code> 推理源码，支持 <code>HF_HUB_OFFLINE=1</code> 纯断网运行。
</div>

<!-- ==================== PAGE 4 ==================== -->
<h1 class="pb">4. 数据集 A 五折验证结果：主流单模型基线与逐模块消融</h1>
<p>表 2 在完全一致的数据集 A 五折固定末轮零泄露划分（<code>N = 637</code>，625 独立图像组）上，系统对比了 4 类主流单阶段开源检测器基线（<code>B1</code>–<code>B4</code>，依次为 <code>YOLO11m</code> [2]、<code>YOLOv8m</code> [1]、<code>D-FINE-L</code> [4]、<code>RT-DETR-l</code> [3]）与本文两阶段框架的 6 级逐模块累加消融（<code>M1</code>–<code>M6</code> 及纯零参数对照 <code>M6-0</code>），并同时汇报官方 Ultralytics 百分制总分、MS COCO 101 点插值总分 [21] 与严格单框单类（<code>1Cls</code>）双口径成绩。</p>

<div class="keep">
<div class="cap-t">表 2 数据集 A 五折固定末轮 OOF 定量对比：主流单阶段基线（B1–B4）与本文逐模块演进（M1–M6，N = 637）</div>
<table class="data">
  <thead>
    <tr>
      <th style="width: 34%;">编号与对比方法（固定末轮 5 折 OOF）</th>
      <th style="width: 8%;">官方总分<br>(Ult.)</th>
      <th style="width: 8%;">COCO<br>(101-pt)</th>
      <th style="width: 8%;"><code>mAP@50:95</code><br>(75%)</th>
      <th style="width: 7%;"><code>mAP@50</code><br>(15%)</th>
      <th style="width: 7%;">恶性<code>AP50</code><br>(10%)</th>
      <th style="width: 11%;">恶性 <code>AP@90</code>/<br><code>AP@95</code></th>
      <th style="width: 7.5%;">严格单类<br><b><code>1Cls</code></b></th>
      <th style="width: 9.5%;">Best-F1<br>P / R</th>
    </tr>
  </thead>
  <tbody>
    <tr class="sec-row"><td colspan="9">一、主流单阶段检测器基线对照（B1–B4：单模型、640 单视图、固定 80 轮末轮 / EMA）</td></tr>
    <tr><td><b><code>B1</code></b>：<code>YOLO11m-640</code>（单阶段基线）</td><td><code>72.027</code></td><td><code>71.769</code></td><td><code>0.6794</code></td><td><code>0.8724</code></td><td><code>0.7986</code></td><td><code>0.172 / 0.013</code></td><td><code>69.430</code></td><td><code>0.836/0.913</code></td></tr>
    <tr><td><b><code>B2</code></b>：<code>YOLOv8m-640</code>（无锚框 CNN）</td><td><code>74.179</code></td><td><code>74.059</code></td><td><code>0.7065</code></td><td><code>0.8747</code></td><td><code>0.8072</code></td><td><code>0.264 / 0.011</code></td><td><code>72.272</code></td><td><code>0.871/0.912</code></td></tr>
    <tr><td><b><code>B3</code></b>：<code>D-FINE-L-640</code>（33-bin FDR 单种子）</td><td><code>78.303</code></td><td><code>78.158</code></td><td><code>0.7538</code></td><td><code>0.8994</code></td><td><code>0.8279</code></td><td><code>0.400 / 0.094</code></td><td><code>72.494</code></td><td><code>0.890/0.869</code></td></tr>
    <tr><td><b><code>B4</code></b>：<code>RT-DETR-l-640</code>（最强单模型）</td><td><code>78.741</code></td><td><code>78.678</code></td><td><code>0.7525</code></td><td><code>0.9149</code></td><td><code>0.8584</code></td><td><code>0.340 / 0.023</code></td><td><code>73.752</code></td><td><code>0.886/0.902</code></td></tr>
    <tr class="sec-row"><td colspan="9">二、本文两阶段解耦框架逐模块累加消融（M1–M6：同 625 组五折划分、同评测口径）</td></tr>
    <tr><td><b><code>M1</code></b>：双范式解耦基线（<code>B2+B4</code>+局部+<code>√q</code>）</td><td><code>84.044</code></td><td><code>83.814</code></td><td><code>0.8024</code></td><td><code>0.9637</code></td><td><code>0.9408</code></td><td><code>0.398 / 0.022</code></td><td><code>78.933</code></td><td><code>0.941/0.914</code></td></tr>
    <tr><td><b><code>M2</code></b>：<code>M1 + B3</code> 三范式融合 &amp; <code>β=0.75</code></td><td><code>84.817</code></td><td><code>84.614</code></td><td><code>0.8120</code></td><td><code>0.9647</code></td><td><code>0.9445</code></td><td><code>0.453 / 0.063</code></td><td><code>78.962</code></td><td><code>0.944/0.906</code></td></tr>
    <tr><td><b><code>M3</code></b>：<code>M2 +</code> 对称流内认知方差投票</td><td><code>85.043</code></td><td><code>84.836</code></td><td><code>0.8151</code></td><td><code>0.9647</code></td><td><code>0.9440</code></td><td><code>0.477 / 0.062</code></td><td><code>79.079</code></td><td><code>0.944/0.906</code></td></tr>
    <tr><td><b><code>M4</code></b>：<code>M3 +</code> 嵌套四边半收缩亚像素校准</td><td><code>85.433</code></td><td><code>85.221</code></td><td><code>0.8203</code></td><td><code>0.9647</code></td><td><code>0.9442</code></td><td><code>0.500 / 0.066</code></td><td><code>79.692</code></td><td><code>0.944/0.909</code></td></tr>
    <tr><td><b><code>M5</code></b>：<code>M4 +</code> 全图四解剖分区抗饱和二阶段</td><td><code>85.464</code></td><td><code>85.247</code></td><td><code>0.8207</code></td><td><code>0.9651</code></td><td><code>0.9438</code></td><td><code>0.498 / 0.066</code></td><td><code>79.968</code></td><td><code>0.934/0.909</code></td></tr>
    <tr><td><b><code>M6-0</code></b>：纯零参数四流版（关闭亚像素标定）</td><td><code>85.521</code></td><td><code>85.319</code></td><td><code>0.8214</code></td><td><code>0.9651</code></td><td><code>0.9437</code></td><td><code>0.498 / 0.096</code></td><td><code>79.879</code></td><td><code>0.934/0.914</code></td></tr>
    <tr class="hl"><td><b><code>M6 (Ours)</code>：完整框架（四流分流+四分区）</b></td><td><b><code>85.844</code></b></td><td><b><code>85.635</code></b></td><td><b><code>0.8257</code></b></td><td><b><code>0.9651</code></b></td><td><b><code>0.9438</code></b></td><td><b><code>0.517 / 0.097</code></b></td><td><b><code>80.506</code></b></td><td><b><code>0.935/0.916</code></b></td></tr>
  </tbody>
</table>
</div>

<p><b>核心定量结论与跨折稳健性：</b>（1）<b>三范式强互补</b>：单模型中 <code>B4 (RT-DETR-l)</code> 分类召回最强（<code>78.741</code>，恶性 <code>AP@50 = 0.8584</code>），而 <code>B3 (D-FINE-L)</code> 虽单模型分类略弱（恶性 <code>AP@50 = 0.8279</code>），其 33-bin FDR 高阈值定位却遥遥领先（恶性 <code>AP@95 = 0.094</code>，达 <code>B4</code> 的 4 倍、YOLO 的 7–8 倍）；两阶段解耦完整释放了 <code>B3</code> 边缘精修优势并兼顾分类稳健。（2）<b>双口径显著领先</b>：完整框架 <b><code>M6 (Ours)</code></b> 取得官方总分 <b><code>85.844</code></b>，较 <code>B1</code> 提升 <b><code>+13.817</code></b>、较最强单模型 <code>B4</code> 提升 <b><code>+7.103</code></b>、较双范式基线 <code>M1</code> 净增 <b><code>+1.800</code></b> 分（625 组 5,000 次配对 Bootstrap 95% CI <code>[+1.107, +2.637]</code>，<code>0/5,000</code> 反向）；<code>mAP@50:95</code> 达 <b><code>82.57%</code> (+2.33 pp)</b>，恶性 <code>AP@90</code> 提 <b><code>+11.9 pp</code></b> 至 <b><code>51.7%</code></b>、<code>AP@95</code> 翻至 <b><code>4.39×</code></b>；严格单类 <code>1Cls</code> 同步突破至 <b><code>80.506</code></b>（较 <code>B4</code> <code>+6.754</code>、较 <code>M1</code> <code>+1.573, p = 0.0196</code>）。（3）<b>五折全胜</b>：<code>M6</code> 逐折得分依次为 <code>87.11 / 85.36 / 88.49 / 83.49 / 87.04</code>，全部高于 <code>83.4</code> 且 <b>5/5 折胜过 <code>M1</code> 与 <code>M5</code></b>。</p>

<div class="fig-wrap">
  <img src="fig3_progression_v3.png" style="width: 492pt;">
  <div class="cap-f"><b>图 3</b> (a) 主流单阶段基线（<code>B1</code>–<code>B4</code>）与本文逐模块消融（<code>M1</code>–<code>M6</code>）总分及 <code>mAP@50:95</code> 演进，<code>M6</code> 较最强单模型 <code>B4</code> 高 +7.10 分，严格单类 <code>1Cls</code> 同步跃升至 80.51 分；(b) IoU 0.50–0.95 逐阈值总 mAP 与恶性 AP 曲线，直观展现 <code>M6</code> 在极高阈值恶性 <code>AP@90 (+11.9 pp)</code> 与 <code>AP@95 (4.39×)</code> 的核心突破。</div>
</div>

<!-- ==================== PAGE 5 ==================== -->
<h1 class="pb">5. 深度结果分析：统计门禁消融、抗饱和机理与临床病例剖析</h1>

<h2>5.1 文献驱动的正/负向受控消融（统计门禁）与四流独立分流机理</h2>
<p>针对小样本医学影像中“直观有效但实测过拟合”的常见陷阱，我们以 625 组 5,000 次分层配对 Bootstrap 95% CI 为<b>统计门禁</b>，在完全冻结对照条件下逐项检验了 6 项文献经典方法（记为 <code>N1</code>–<code>N6</code>）与本文采纳模块（<code>M2</code>–<code>M6</code>），凡 95% CI 跨越零线或显著退化者一律果断舍弃（表 3 与图 4）。</p>

<div class="keep">
<div class="cap-t">表 3 文献驱动正/负向受控消融（N1–N6 舍弃项与 M2–M6 采纳项）的 625 组配对 Bootstrap 统计门禁汇总</div>
<table class="data">
  <thead>
    <tr>
      <th style="width: 28%;">编号与受控消融实验（来源文献）</th>
      <th style="width: 7.5%;">对照</th>
      <th style="width: 7.5%;">ΔCOCO</th>
      <th style="width: 15.5%;">配对 95% CI</th>
      <th style="width: 41.5%;">统计门禁裁决与超声物理 / 统计机理剖析</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><b><code>N1</code></b>：二级 ROI 框回归精修（Chen 2023 [12]）</td><td>双范式</td><td><code>-1.279</code></td><td><code>[-2.009, -0.583]</code></td><td class="left"><span class="tag-no">舍弃</span>：初框中位 IoU 已超 0.92，小样本合成抖动回归显著放大边缘方差（0/5 折）</td></tr>
    <tr><td><b><code>N2</code></b>：合成抖动学习 <code>IoU-Net</code>（Jiang 2018 [10]）</td><td>双范式</td><td><code>-0.365</code></td><td><code>[-0.623, -0.130]</code></td><td class="left"><span class="tag-no">舍弃</span>：随机合成框无法模拟真实声影模糊（秩相关 ρ=0.108 远逊零训练共识 ρ=0.534）</td></tr>
    <tr><td><b><code>N3</code></b>：边界不确定性嵌套元分类器</td><td><code>M1</code></td><td><code>-0.503</code></td><td><code>[-0.899, -0.029]</code></td><td class="left"><span class="tag-no">舍弃</span>：N≈510 训练折上多特征元逻辑回归显著过拟合，反致尾部置信度排序退化</td></tr>
    <tr><td><b><code>N4</code></b>：小结节局部放大裁剪（Q1 替换）</td><td><code>M2</code></td><td><code>-0.273</code></td><td><code>[-0.686, +0.127]</code></td><td class="left"><span class="tag-no">舍弃</span>：局部重采样丢失皮下—腺体—胸壁深度参照并诱发超声散斑空间频率偏移</td></tr>
    <tr><td><b><code>N5</code></b>：图像梯度边缘框优选（Daoud 2022 [13]）</td><td><code>M2</code></td><td><code>+0.257</code></td><td><code>[-0.144, +0.624]</code></td><td class="left"><span class="tag-no">舍弃</span>：强声影边界与库珀韧带高梯度误导选框（框内秩相关 ρ=-0.004，CI 跨零）</td></tr>
    <tr><td><b><code>N6</code></b>：纯 ViT <code>EVA-02-Base-448</code> 替换二阶段</td><td><code>M4</code></td><td><code>-0.956</code></td><td><code>[-1.682, -0.128]</code></td><td class="left"><span class="tag-no">舍弃</span>：缺乏局部边缘与层级窗口先验致小样本欠收敛（AUC 0.9465 逊于 Swin 0.9719）</td></tr>
    <tr class="hl"><td><b><code>M2</code></b>：引入 <code>D-FINE-L</code> 第三范式 + <code>β=0.75</code> [4]</td><td><code>M1</code></td><td><code>+0.803</code></td><td><code>[+0.352, +1.277]</code></td><td class="left"><span class="tag-ok">采纳</span>：33-bin FDR 边缘分布直击模糊声影，5/5 折与 4/4 尺度分位全胜</td></tr>
    <tr class="hl"><td><b><code>M3→M4</code></b>：对称认知投票 + 嵌套四边校准 [5]</td><td><code>M2</code></td><td><code>+0.604</code></td><td><code>[+0.297, +0.914]</code></td><td class="left"><span class="tag-ok">采纳</span>：解除 <code>D-FINE</code> 权重压制（11.7%→42%）并校正亚像素系统偏置（5/5 折）</td></tr>
    <tr class="hl"><td><b><code>M6-0</code></b>：四流独立分流零参版（无四边标定）</td><td><code>M3</code></td><td><code>+0.483</code></td><td><code>[+0.033, +1.073]</code></td><td class="left"><span class="tag-ok">采纳</span>：100% 零拟合参数下仍统计学显著胜出（p=0.029），彻底排除后处理过拟合疑虑</td></tr>
    <tr class="hl-teal"><td><b><code>M6 (Ours)</code>：完整四流分流（<code>SepSeeds+q24</code>）</b></td><td><b><code>M1</code></b></td><td><b><code>+1.822</code></b></td><td><b><code>[+1.136, +2.690]</code></b></td><td class="left"><span class="tag-ok">采纳</span>：较双种子合池（85.538）同公式高 +0.291 / 含 q24 高 +0.306，恶性 IoU≥0.95 翻 2.17×</td></tr>
  </tbody>
</table>
</div>

<p><b>四流独立分流的统计物理机理：</b>图 4(b) 直接对比了引入双种子 <code>D-FINE-L</code> 后的两种融合范式。若将双种子合池为单条 12 视角流（<code>双种子合池融合</code>，官方总分 <code>85.538</code>），两个独立收敛模型间的微小中心位移会被错误计入流内方差 <code>τ²</code>，触发逆方差机制同时降权两条高精边缘流（恶性 <code>IoU≥0.95</code> 仅 34 例）；改为 <b><code>M6</code> 四流独立分流（<code>SepSeeds</code>）</b> 后，每条流仅度量自身 6 视角扰动方差，同公式即净增 <code>+0.291</code> 分（<code>85.829</code>）、叠加全视角一致度 <code>q24</code> 达 <b><code>85.844</code>（<code>+0.306</code>）</b>，恶性 <code>IoU≥0.95</code> 病例跃升至 <b><code>39 / 138 (28.3%)</code></b>，较 <code>M1</code>（18 例）翻倍至 <code>2.17×</code>。</p>

<div class="fig-wrap">
  <img src="fig4_ablations_v3.png" style="width: 505pt;">
  <div class="cap-f"><b>图 4</b> (a) 文献驱动正/负向受控消融（<code>N1</code>–<code>N6</code> 舍弃项与 <code>M2</code>–<code>M6</code> 采纳项）的 625 组配对 Bootstrap 95% CI 森林图；(b) 从 <code>M1</code> 到 <code>M6</code> 的超高阈值定位比例（<code>IoU≥0.95</code>）演进及 <code>M6</code> 四流独立分流相比双种子合池融合的机理实证。</div>
</div>

<!-- ==================== PAGE 6 ==================== -->
<h2 class="pb">5.2 全图四解剖分区抗饱和机理剖析</h2>
<p>为定量揭示二阶段抗饱和机制的增益来源，我们在固定同框匹配队列（<code>N = 637</code>，含 138 例恶性）上逐分支对比了极端过自信占比（<code>|logit|≥4.2</code>）、独立区分度（ROC-AUC）与概率校准度（LogLoss），结果如图 5 所示。传统局部裁剪分支（<code>Tight</code> 与 <code>BoxMask</code>）虽具备 <code>0.9628–0.9668</code> 的 AUC，但因缺乏周边参照与正则约束，分别有 <b><code>72.1%</code></b> 与 <b><code>93.4%</code></b> 的输出堆叠在 0/1 极端尖峰（<code>BoxMask LogLoss = 0.4237</code>），在 60:40 跨阶段融合中易以极端置信度压倒一阶段正确判断；而纯 ViT 主干 <code>N6 (EVA-02)</code> 在每折仅约 510 张的小样本超声上缺乏局部边缘与多尺度层级先验，独立 AUC 退化至 <code>0.9465</code>。相比之下，本文全图四解剖分区双主干通过同深度健康参考区差值特征抵消多机型增益漂移，以卷积 <code>ConvNeXt-S-v2</code>（<code>AUC 0.9741</code>）与层级移位窗口 <code>Swin-B-384</code>（<code>AUC 0.9719</code>）形成“细粒度局部纹理 + 长程空间结构”强互补，辅以标签平滑与解剖流形 Mixup，将极端饱和压降至 <b><code>0.8%</code></b>、<code>LogLoss</code> 降至 <b><code>0.1781</code></b>、独立 <code>ROC-AUC</code> 创下 <b><code>0.9769</code></b>，直接驱动严格单框 <code>1Cls</code> 跃升至 <b><code>80.506</code></b>。</p>

<div class="fig-wrap">
  <img src="fig5_stage2_calibration_v3.png" style="width: 516pt;">
  <div class="cap-f"><b>图 5</b> 二阶段抗饱和与概率校准实证：(a) 各二阶段分支极端过自信占比（柱状）与同框队列独立 ROC-AUC（折线）双轴对比，清晰展现双主干抗饱和与 <code>EVA-02</code> 欠收敛差异；(b) 全集 637 例 Top-1 折外恶性概率对数频数分布，直观呈现全图四分区双主干对 0/1 极端尖峰的平滑抑制效果。</div>
</div>

<h2>5.3 PR 曲线、工作点误差结构剖析与跨机型分辨率泛化</h2>
<p>图 6 从精度-召回曲线、工作点误差分解与多设备亚组泛化三个维度审视 <code>M6 (Ours)</code> 的临床稳健性：（1）<b>PR 曲线表现</b>：良性 <code>AP@50 = 0.9864</code>、恶性 <code>AP@50 = 0.9438</code>、两类均值 <code>mAP@50 = 0.9651</code>。（2）<b>Best-F1 工作点误差高度集中特征</b>：在 Ultralytics 平滑最优 F1 阈值（<code>τ = 0.372</code>）下，宏平均精确率/召回率达 <b><code>0.935 / 0.916</code></b>，且<b>恶性背景误检为 0 例</b>、次优类误报为 0 例。拆解 138 例恶性结节的最终去向可见：成功检出 <b><code>119 / 138</code></b> 例（召回率 <code>86.2%</code>），全集<b>仅 1 例（0.7%）发生定位漏定</b>，其余未判对的 <b><code>18</code> 例（13.0%，图 6b 橙虚框）全部为定位框极准但分类判为良性</b>——这证明定位瓶颈已被高度攻克，系统剩余误差高度集中于静态灰阶形态鉴别边界。（3）<b>全尺度与跨机型无塌陷正增益</b>：数据集 A 病灶面积四分位（<code>Q1–Q4</code>）较 <code>M1</code> 净增 <b><code>+1.70 / +0.83 / +2.41 / +1.88</code></b>（4/4 全正）；全部 9 种分辨率合并为 5 个分析桶（涵盖测试集 B 全部 6 机型）较 <code>M1</code> 净增 <b><code>+1.40 / +4.81 / +3.07 / +1.78 / +1.71</code></b>（5/5 全正），图 6(c) 样本量前 6 位分辨率均值 IoU 均 <b><code>≥ 0.92</code></b>，其中 <code>1024×768</code> 净增高达 <b><code>+4.81</code></b> 分。</p>

<div class="fig-wrap">
  <img src="fig6_multidim_eval_v3.png" style="width: 516pt;">
  <div class="cap-f"><b>图 6</b> <code>M6 (Ours)</code> 数据集 A 五折 OOF 多维评估：(a) 折外 PR 曲线（<code>Ben AP@50=0.9864, Mal AP@50=0.9438</code>）；(b) Best-F1 混淆矩阵（恶性背景误检归零，138 例恶性仅 1 例漏定，其余 18 例均框准判良）；(c) 数据集 A 样本量前 6 位分辨率定位精度与较 <code>M1</code> 分差标牌（全机型均值 IoU≥0.92，全正增益）。</div>
</div>

<!-- ==================== PAGE 7 ==================== -->
<h2 class="pb">5.4 典型临床病例对比、二维灰阶物理边界与未来展望</h2>
<p>图 7 以纵横比严格对齐的全幅多厂商临床影像，印证了 <code>M6 (Ours)</code> 相对双范式基线 <code>M1</code> 的代表性改进与诚实的失败边界剖析：<b>上排改进案例</b>中，第 1 例（<code>1552×873</code> 深部伴明显后方声影恶性肿块）被 <code>M1</code> 误判为良性，<code>M6</code> 借助全图四解剖分区感知声影衰减与同深对照将其成功纠错救回为恶性（<code>IoU 0.96 → 0.97</code>）；第 2 例（<code>1024×768</code> 浸润性长条恶性）原受右侧模糊边界干扰导致 <code>M1</code> 严重截断（<code>IoU = 0.59</code>），四流对称认知投票将边界完整收紧至 <b><code>IoU = 0.89</code></b>；第 3–4 例模糊包膜良性结节同样实现大幅边界提准（<code>0.74 → 0.94</code> 与 <code>0.76 → 0.94</code>）。<b>下排剩余失败案例</b>直接呼应 5.3 节误差分解：前 3 例揭示了前述 18 例恶性误判的共性——定位框已高度精准（<code>IoU = 0.96–0.97</code>），但单张静态二维灰阶切面呈现轮廓光整、横椭平行生长且无声影的“类良性声学表型”（临床多对应高分化或黏液癌），触及单模态二维灰阶的信息物理上限，<code>cmSafeDual</code> 仍为其保留了 <code>0.05–0.11</code> 的连续恶性尾部风险提示；第 4 例为全集 138 例恶性中唯一的 Top-1 定位漏定（浅表低回声结节排序低于深部暗区伪影）。面向临床落地，后续将进一步融合<b>剪切波弹性成像、彩色多普勒血流信号与多切面动态扫查</b> [16, 19, 20]，有望从物理成像源头突破二维灰阶鉴别瓶颈。</p>

<div class="fig-wrap">
  <img src="fig7_clinical_cases_v3.jpg" style="width: 516pt;">
  <div class="cap-f"><b>图 7</b> 纵横比统一对齐的临床全幅超声病例剖析：上排展示 <code>M6 (Ours)</code> 相对 <code>M1</code> 实现声影恶性纠错救回（第 1 例）与浸润/模糊边界大幅收紧（第 2–4 例，<code>IoU 0.59→0.89</code> 等）；下排坦诚剖析 3 例超高 IoU（<code>0.96–0.97</code>）类良性形态恶性难例（保留尾部恶性风险分）与全集唯一恶性 Top-1 漏定案例。</div>
</div>

<h1>6. 预训练合规说明与可复现性指南</h1>
<h2>6.1 赛前非医学开源预训练权重合规登记</h2>
<p>本方案严守竞赛合规红线：全部模型仅在官方数据集 A（637 张）上训练与五折交叉验证，<b>不使用任何外部医学或非医学训练数据，亦不对测试集 B 开展任何人工标注或修正</b>。全部 5 项初始预训练权重均公开发布于比赛启动日（2026-10-10）之前且 100% 源自通用自然场景图像数据集，来源、开源协议与 SHA-256 校验值如表 4 所示（全部 40 个微调权重字节数与 SHA-256 清单随代码附于 <code>weights/weights_manifest.json</code> 与 <code>docs/checkpoints_compliance.md</code>）。</p>

<div class="keep">
<div class="cap-t">表 4 全部初始预训练权重合规来源与 SHA-256 校验登记（均早于 2026-10-10 且 100% 非医学自然图像）</div>
<table class="data">
  <thead>
    <tr>
      <th style="width: 15%;">阶段与角色</th>
      <th style="width: 29%;">开源预训练权重文件</th>
      <th style="width: 11%;">发布日期</th>
      <th style="width: 16%;">非医学数据源</th>
      <th style="width: 14%;">协议 / 条款</th>
      <th style="width: 15%;">SHA-256（前 16 位）</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Stage 1-流1</td><td><code>yolov8m.pt</code> (Ultralytics <code>v8.3.0</code>)</td><td>2024-09-29</td><td>MS COCO 2017</td><td>AGPL-3.0</td><td><code>5d4a90cdc7a21786</code></td></tr>
    <tr><td>Stage 1-流2</td><td><code>rtdetr-l.pt</code> (Ultralytics <code>v8.3.0</code>)</td><td>2024-09-29</td><td>MS COCO 2017</td><td>Apache-2.0/AGPL</td><td><code>6de60b10d4bc566f</code></td></tr>
    <tr><td>Stage 1-流3/4</td><td><code>dfine_l_obj2coco_e25.pth</code> (<code>v1.0</code>)</td><td>2024-10-30</td><td>Objects365→COCO</td><td>Apache-2.0（见注）</td><td><code>c913aef6dc89c327</code></td></tr>
    <tr><td>Stage 2-支1/2/3</td><td><code>convnext_small.fb_in22k</code><br><code>_ft_in1k_384</code></td><td>2022-12-13</td><td>ImageNet-22K→1K</td><td>Apache-2.0</td><td><code>17e4aa3c6ba437a7</code></td></tr>
    <tr><td>Stage 2-支4</td><td><code>swin_base_patch4_window12</code><br><code>_384.ms_in22k_ft_in1k</code></td><td>2023-03-18</td><td>ImageNet-22K→1K</td><td>MIT</td><td><code>7ff88869f8609f09</code></td></tr>
  </tbody>
</table>
<p class="note-s">注：<code>D-FINE</code> 仓库源码采用 Apache-2.0 协议，其官方 Objects365→COCO 权重同时遵循上游 README 载明的 Objects365 学术研究使用条款；全流程零医学预训练成分（如 MedSAM、SAMUS、RadImageNet、BUSI 等均严禁使用）。</p>
</div>

<!-- ==================== PAGE 8 ==================== -->
<h2 class="pb">6.2 测试集 B 盲测统计、跨机型精选展示与纯离线一键复现</h2>
<p>方法与超参数冻结后，在测试集 B 全部 160 张无标注图像（<code>001.Jpg</code>–<code>160.Jpg</code>）上完成一次性全自动推理并生成 <code>predictions.csv</code>（SHA-256 前 16 位 <code>{tb_sha}...</code>）：（1）<b>格式与覆盖零缺陷</b>：覆盖全部 <b><code>{tb_sum['images_with_pred_all']}/160</code></b> 张图像，零缺失、零未知编号、零重复行、零越界/NaN 坐标，<code>@conf≥0.25</code> 空检出率为 <b>0</b>（共导出 <code>{tb_sum['total_rows_exported']}</code> 条候选，<code>@conf≥0.25</code> 共 <code>{tb_sum['boxes_at_025']}</code> 框，均 <code>1.01</code> 框/图）；（2）<b>分布与跨版一致性稳健</b>：Top-1 类别分布为良性 <b><code>{tb_sum['top1_benign']}</code></b> 例、恶性 <b><code>{tb_sum['top1_malignant']}</code></b> 例（恶性占比 <b><code>{mal_pct_b:.2f}%</code></b>，高度吻合数据集 A 21.7% 先验）；较 <code>M1</code> 基线的 Top-1 类别一致率达 <b><code>{testb_sanity['top1_class_agreement_vs_r5ab']}</code></b>、预测框中位 IoU 达 <b><code>{testb_sanity['top1_bbox_median_iou_vs_r5ab']:.4f}</code></b>，图 8 展示了覆盖 4 种设备分辨率的 6 例跨机型盲测预测，边框自然紧贴病灶轮廓；（3）<b>离线 FP16 导出近无损</b>：使用同一离线脚本与导出 FP16 权重复现数据集 A 637 图五折 OOF，评测总分为 <b><code>{rp_ult:.3f}</code></b>（与全精度实验 <code>85.844</code> 仅差 <b><code>{rp_diff:.4f}</code></b> 分）。</p>

<div class="fig-wrap">
  <img src="fig8_testB_showcase_v3.jpg" style="width: 365pt;">
  <div class="cap-f"><b>图 8</b> 测试集 B（无标注盲测）跨机型精选预测展示：上排为 3 例预测良性病例（<code>#037</code> 768×576、<code>#122</code> 1024×768、<code>#097</code> 1280×876），下排为 3 例预测恶性病例（<code>#152</code> 1260×910、<code>#136</code> 768×576、<code>#155</code> 1024×768），展现不同超声厂商界面与分辨率下稳健的边界贴合与分类置信度。</div>
</div>

<p><b>纯离线一键复现命令（完整环境依赖与运行注释详见随附 <code>README.md</code> 与 <code>src/infer_testB.py</code>）：</b></p>
<div class="code-box"># 1. 安装运行依赖（Python 3.10+, PyTorch 2.4+ CUDA, ultralytics==8.4.216, timm, safetensors, opencv-python, scipy）
pip install -r requirements.txt

# 2. 纯断网一键复现测试集 B 预测 predictions.csv（显式 pretrained=False，自动核验 40 权重 SHA-256）
HF_HUB_OFFLINE=1 python src/infer_testB.py --test-dir /path/to/datasetB/images \\
    --out-dir ./reproduced_testB --weights-root ./weights --mode primary --device cuda:0 --save-vis

# 3. 离线复现数据集 A 637 图五折 OOF（加 --no-bias-calib 切纯零参版 M6-0；--mode primary_1cls 输出严格 1Cls）
HF_HUB_OFFLINE=1 python src/infer_testB.py --test-dir /path/to/datasetA_train/images \\
    --out-dir ./oof_reproduce --weights-root ./weights --fold-map-csv splits/splits_5fold.csv --mode primary</div>

<h1>参考文献</h1>
<div class="refs">
  <p>[1] Jocher G, Chaurasia A, Qiu J. Ultralytics YOLOv8 (v8.3.0)[CP/OL]. GitHub, 2023. https://github.com/ultralytics/ultralytics.</p>
  <p>[2] Jocher G, Qiu J. Ultralytics YOLO11 (v8.3.0)[CP/OL]. GitHub, 2024. https://github.com/ultralytics/ultralytics.</p>
  <p>[3] Zhao Y, Lv W, Xu S, et al. DETRs Beat YOLOs on Real-Time Object Detection[C]//<i>IEEE/CVF CVPR</i>, 2024: 16965–16974.</p>
  <p>[4] Peng Y, Li H, Wu P, et al. D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement[C]//<i>ICLR</i>, 2025. arXiv:2410.13842.</p>
  <p>[5] He Y, Zhu C, Wang J, et al. Bounding Box Regression With Uncertainty for Accurate Object Detection[C]//<i>IEEE/CVF CVPR</i>, 2019: 2888–2897.</p>
  <p>[6] Liu Z, Mao H, Wu C Y, et al. A ConvNet for the 2020s[C]//<i>IEEE/CVF CVPR</i>, 2022: 11966–11976.</p>
  <p>[7] Liu Z, Lin Y, Cao Y, et al. Swin Transformer: Hierarchical Vision Transformer using Shifted Windows[C]//<i>IEEE/CVF ICCV</i>, 2021: 9992–10002.</p>
  <p>[8] Verma V, Lamb A, Beckham C, et al. Manifold Mixup: Better Representations by Interpolating Hidden States[C]//<i>ICML</i>, 2019, 97: 6438–6447.</p>
  <p>[9] Solovyev R, Wang W, Gabruseva T. Weighted boxes fusion: Ensembling boxes from different object detection models[J]. <i>Image and Vision Computing</i>, 2021, 107: 104117.</p>
  <p>[10] Jiang B, Luo R, Mao J, et al. Acquisition of Localization Confidence for Accurate Object Detection[C]//<i>ECCV</i>, 2018, 11218: 816–832.</p>
  <p>[11] Zhang H, Wang Y, Dayoub F, et al. VarifocalNet: An IoU-aware Dense Object Detector[C]//<i>IEEE/CVF CVPR</i>, 2021: 8510–8519.</p>
  <p>[12] Chen Y, Chen Q, Sun P, et al. Enhancing Your Trained DETRs with Box Refinement[EB/OL]. arXiv:2307.11828, 2023.</p>
  <p>[13] Daoud M I, Al-Ali A, Alazrai R, et al. An Edge-Based Selection Method for Improving Regions-of-Interest Localizations in Breast Ultrasound[J]. <i>Sensors</i>, 2022, 22(18): 6721.</p>
  <p>[14] Fan Z, Gong P, Tang S, et al. Joint localization and classification of breast masses on ultrasound images using an auxiliary attention-based framework[J]. <i>Medical Image Analysis</i>, 2023, 90: 102960.</p>
  <p>[15] Cui W, Peng Y, Yuan G, et al. FMRNet: A fused network of multiple tumoral regions for breast tumor classification with ultrasound images[J]. <i>Medical Physics</i>, 2022, 49(1): 144–157.</p>
  <p>[16] Wang H, Hu Y, Lu Y, et al. The uncertainty of boundary can improve the classification accuracy of BI-RADS 4A ultrasound image[J]. <i>Medical Physics</i>, 2022, 49(5): 3314–3324.</p>
  <p>[17] Tupper A, Gagné C. Revisiting Data Augmentation for Ultrasound Images[J]. <i>Transactions on Machine Learning Research</i>, 2025.</p>
  <p>[18] Vállez N, Mateos-Aparicio-Ruiz I, Rienda M Á, et al. Comparative analysis of deep learning methods for breast ultrasound lesion detection and classification[J]. <i>Physica Medica</i>, 2025, 134: 104993.</p>
  <p>[19] Stavros A T, Thickman D, Rapp C L, et al. Solid breast nodules: use of sonography to distinguish between benign and malignant lesions[J]. <i>Radiology</i>, 1995, 196(1): 123–134.</p>
  <p>[20] Mendelson E B, Böhm-Vélez M, Berg W A, et al. ACR BI-RADS Ultrasound[M]//<i>ACR BI-RADS Atlas</i>, 5th ed. Reston, VA: ACR, 2013.</p>
  <p>[21] Lin T Y, Maire M, Belongie S, et al. Microsoft COCO: Common Objects in Context[C]//<i>ECCV</i>, 2014, 8693: 740–755.</p>
</div>

</body></html>
"""
    return html


def _build_subset_sc_fonts(text_corpus, out_dir):
    """Build clean ~200 KB subsetted Simplified Chinese Noto Sans CJK SC Regular & Bold OTFs."""
    reg_src = os.path.join(SC_FONT_DIR, "PureSC-Regular.otf")
    bold_src = os.path.join(SC_FONT_DIR, "PureSC-Bold.otf")
    reg_out = os.path.join(out_dir, "sc_regular_sub.otf")
    bold_out = os.path.join(out_dir, "sc_bold_sub.otf")

    # Include ASCII printable + all unique glyphs in report body + header/footer
    chars = set(text_corpus) | set(chr(c) for c in range(32, 127))
    chars.update("第页共0123456789/ ·（）—–×≥≤±°→√ΔΣτμσβαρ①②③④")
    text_str = "".join(sorted(chars))

    for src, dst, ttc_idx in [
        (reg_src if os.path.isfile(reg_src) else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", reg_out, 2),
        (bold_src if os.path.isfile(bold_src) else "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", bold_out, 2),
    ]:
        tt = TTFont(src, fontNumber=ttc_idx if src.endswith(".ttc") else 0)
        opts = SubsetOptions(retain_gids=True, desubroutinize=False, layout_features="*", name_IDs="*")
        sub = Subsetter(options=opts)
        sub.populate(text=text_str)
        sub.subset(tt)
        tt.save(dst)
        tt.close()
    return reg_out, bold_out


def main():
    replay_eval = json.load(open(REPLAY_EVAL, "r", encoding="utf-8"))
    testb_meta = json.load(open(TESTB_META, "r", encoding="utf-8"))
    testb_sanity = json.load(open(TESTB_SANITY, "r", encoding="utf-8"))

    html = build_html(replay_eval, testb_meta, testb_sanity)
    hdr_text = "ISICDM 2026 挑战赛赛道二 · 乳腺超声结节检测与良恶性分类技术报告（匿名评审版）"
    plain_text = re.sub(r"<[^>]+>", " ", html) + " " + hdr_text

    with tempfile.TemporaryDirectory(prefix="isicdm_sc_fonts_") as tmp_fdir:
        sc_reg_path, sc_bold_path = _build_subset_sc_fonts(plain_text, tmp_fdir)
        print(f"Subset SC fonts: reg={os.path.getsize(sc_reg_path):,}B, bold={os.path.getsize(sc_bold_path):,}B")

        archive = pymupdf.Archive()
        for p in (
            FIG_DIR,
            tmp_fdir,
            "/usr/share/fonts/truetype/dejavu",
        ):
            if os.path.isdir(p):
                archive.add(p)

        story = pymupdf.Story(html=html, archive=archive)
        mediabox = pymupdf.paper_rect("a4")  # 595 x 842 pt
        content_rect = pymupdf.Rect(36, 36, 559, 804)

        raw_pdf = OUT_PDF + ".raw.pdf"
        writer = pymupdf.DocumentWriter(raw_pdf)
        more = True
        page_no = 0
        while more:
            page_no += 1
            if page_no > 15:
                writer.close()
                raise RuntimeError("Pagination exceeded 15 pages; aborting.")
            dev = writer.begin_page(mediabox)
            more, filled = story.place(content_rect)
            story.draw(dev)
            writer.end_page()
            pct = 100.0 * (filled[3] - content_rect.y0) / (content_rect.y1 - content_rect.y0)
            print(f"Page {page_no}: filled y1={filled[3]:.1f} / {content_rect.y1:.1f} pt ({pct:.1f}%)")
        writer.close()

        doc = pymupdf.open(raw_pdf)
        n_pages = len(doc)
        font_sc = pymupdf.Font(fontfile=sc_reg_path)
        for idx, page in enumerate(doc):
            page.wrap_contents()
            tw_hdr = pymupdf.TextWriter(page.rect)
            tw_hdr.append((36, 23), hdr_text, font=font_sc, fontsize=7.3)
            tw_hdr.write_text(page, color=(0.42, 0.48, 0.56))
            page.draw_line((36, 27.5), (559, 27.5), color=(0.82, 0.86, 0.91), width=0.55)

            footer_txt = f"第 {idx + 1} 页 / 共 {n_pages} 页"
            tw_ftr = pymupdf.TextWriter(page.rect)
            tw_ftr.append((267, 824), footer_txt, font=font_sc, fontsize=7.7)
            tw_ftr.write_text(page, color=(0.38, 0.44, 0.52))
            page.draw_line((36, 811), (559, 811), color=(0.82, 0.86, 0.91), width=0.55)

        doc.set_metadata({"title": "ISICDM 2026 Challenge 2 Technical Report", "author": "", "creator": ""})
        all_txt = "\n".join(p.get_text() for p in doc)

        # Strict anonymity + internal-jargon guard
        for bad in ("/home/stu1", "juicehey", "zhaopeizhuo", "□", "\ufffd", "保底", "R5ab", "E4-v2", "E5-A", "落盘", "回读", "轻量化", "蒸馏"):
            assert bad.lower() not in all_txt.lower(), f"Forbidden token in PDF: {bad}"
        assert 3 <= n_pages <= 8, f"Page count {n_pages} violates official 3-8 page limit!"

        doc.save(OUT_PDF, garbage=4, deflate=True, clean=True)
        doc.close()
        if os.path.exists(raw_pdf):
            os.remove(raw_pdf)
    sha = hashlib.sha256(open(OUT_PDF, "rb").read()).hexdigest()
    size_b = os.path.getsize(OUT_PDF)
    print(f"\n[SUCCESS] Compiled {OUT_PDF} | {n_pages} pages | {size_b:,} bytes ({size_b/1024/1024:.2f} MB) | SHA256={sha}")


if __name__ == "__main__":
    main()
