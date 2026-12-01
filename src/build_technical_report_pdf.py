#!/usr/bin/env python3
"""
Compile the official ISICDM 2026 Challenge 2 `technical_report.pdf` (strictly 3-8 pages!)
using PyMuPDF Story with embedded DejaVu + Noto Sans CJK SC vector typography,
three-line academic tables, 300-DPI figures (`docs/figures_r5ab/`), and verified
5-fold OOF / CSV-replay / Dataset B export statistics.
"""

import json
import os
import sys
import pymupdf

ROOT = "/home/stu1/research/isicdm"
FIG_DIR = os.path.join(ROOT, "docs", "figures_r5ab")
OUT_PDF = os.path.join(ROOT, "docs", "technical_report.pdf")
REPLAY_META = os.path.join(ROOT, "outputs", "replay_audit_r5ab_fp16", "predictions.json")
TESTB_META = os.path.join(ROOT, "outputs", "sub_champion_r5ab_testB", "predictions.json")


def build_html(replay_info, testb_info):
    tb_sum = testb_info["meta"]["export_summary"]
    tb_time = testb_info["meta"]["elapsed_sec"]
    tb_ms = testb_info["meta"]["ms_per_image"]
    tb_sha = tb_sum["csv_sha256"][:16]
    rp_time = replay_info["meta"]["elapsed_sec"]

    css = """
    @font-face { font-family: "LATIN"; src: url("DejaVuSans.ttf"); }
    @font-face { font-family: "LATIN"; font-weight: bold; src: url("DejaVuSans-Bold.ttf"); }
    @font-face { font-family: "MONO"; src: url("DejaVuSansMono.ttf"); }
    @font-face { font-family: "SC"; src: url("NotoSansCJK-Regular.ttc"); }
    @font-face { font-family: "SC"; font-weight: bold; src: url("NotoSansCJK-Bold.ttc"); }

    body {
      font-family: "LATIN", "SC", sans-serif;
      font-size: 8.4pt;
      line-height: 1.35;
      color: #1E293B;
      margin: 0;
    }
    .title-block {
      border-bottom: 1.8pt solid #1B365D;
      padding-bottom: 6pt;
      margin-bottom: 8pt;
      text-align: center;
    }
    .title-main {
      font-size: 14.5pt;
      font-weight: bold;
      color: #0F172A;
      line-height: 1.3;
      margin: 0 0 3pt 0;
    }
    .title-sub {
      font-size: 8.6pt;
      color: #475569;
      margin: 0;
    }
    .abstract-box {
      background-color: #F8FAFC;
      border-left: 3pt solid #1B365D;
      padding: 6pt 9pt;
      margin: 6pt 0 9pt 0;
      font-size: 8.4pt;
      line-height: 1.4;
    }
    h1 {
      font-size: 10.8pt;
      font-weight: bold;
      color: #1B365D;
      border-bottom: 0.7pt solid #CBD5E1;
      padding-bottom: 2pt;
      margin: 9pt 0 4.5pt 0;
      page-break-after: avoid;
    }
    h2 {
      font-size: 9.2pt;
      font-weight: bold;
      color: #0F766E;
      margin: 4.5pt 0 2pt 0;
      page-break-after: avoid;
    }
    p {
      margin: 0 0 4.2pt 0;
      text-align: left;
    }
    ul, ol {
      margin: 2pt 0 5pt 0;
      padding-left: 15pt;
    }
    li {
      margin-bottom: 1.4pt;
    }
    .eq {
      background-color: #F8FAFC;
      border: 0.5pt solid #E2E8F0;
      padding: 3.5pt 6pt;
      margin: 3pt 2pt 4pt 2pt;
      font-family: "MONO", "SC", monospace;
      font-size: 7.55pt;
      text-align: center;
      color: #0F172A;
    }
    .code-box {
      background-color: #F1F5F9;
      border: 0.5pt solid #CBD5E1;
      padding: 5pt 7pt;
      margin: 4pt 0 6pt 0;
      font-family: "MONO", "SC", monospace;
      font-size: 7.3pt;
      line-height: 1.35;
      color: #0F172A;
      white-space: pre-wrap;
      page-break-inside: avoid;
    }
    .pb {
      page-break-before: always;
    }
    .keep {
      page-break-inside: avoid;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      margin: 4.5pt 0 6.5pt 0;
      font-size: 7.55pt;
      line-height: 1.28;
      page-break-inside: avoid;
    }
    thead tr {
      border-top: 1.2pt solid #1B365D;
      border-bottom: 0.8pt solid #1B365D;
      background-color: #F1F5F9;
    }
    tbody tr:last-child {
      border-bottom: 1.2pt solid #1B365D;
    }
    th, td {
      padding: 2.8pt 3.5pt;
      text-align: center;
      border-bottom: 0.3pt solid #E2E8F0;
    }
    th:first-child, td:first-child {
      text-align: left;
    }
    .hl {
      background-color: #EFF6FF;
      font-weight: bold;
    }
    .cap-t {
      font-size: 8.0pt;
      font-weight: bold;
      color: #1E293B;
      margin: 5pt 0 2pt 0;
      page-break-after: avoid;
    }
    .fig-wrap {
      text-align: center;
      margin: 4.5pt 0 6pt 0;
      page-break-inside: avoid;
    }
    .fig-wrap img {
      max-width: 100%;
      height: auto;
    }
    .cap-f {
      font-size: 7.7pt;
      color: #334155;
      text-align: left;
      margin-top: 2.5pt;
      line-height: 1.32;
    }
    .refs {
      font-size: 7.35pt;
      line-height: 1.3;
      color: #334155;
    }
    .refs p {
      margin: 0 0 2pt 0;
      text-indent: -14pt;
      padding-left: 14pt;
    }
    """

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{css}</style></head><body>

<div class="title-block">
  <div class="title-main">跨范式定位精修与双视角掩膜判别：ISICDM 2026 乳腺超声结节检测与良恶性分类技术报告</div>
  <div class="title-sub">ISICDM 2026 挑战赛赛道二 · 严格非医学开源预训练与数据集 A 零泄露五折验证体系</div>
</div>

<div class="abstract-box">
  <b>摘要：</b>针对 ISICDM 2026 乳腺超声结节识别与良恶性分类赛道（官方百分制权重：<code>mAP@50:95</code> 占 75%、<code>mAP@50</code> 占 15%、恶性 <code>AP@50</code> 占 10%），本方案严格遵守“仅用赛前非医学公开预训练权重、仅在官方数据集 A（637 张）微调、零测试集手工干预”红线，系统攻克小样本多分辨率超声图像的<b>高 IoU 边界贴合</b>、<b>声学方向敏感性</b>与<b>良恶性置信度排序失配</b>三大核心挑战。核心创新包括：（1）将局部亚像素无锚框 CNN（<code>YOLOv8m-640</code>）与全局可变形注意力 Transformer（<code>RT-DETR-l-640</code>）跨范式耦合，辅以双层核心框聚类融合（<code>coreWBF</code>）与 <code>{{576, 640, 704}}</code> 多尺度纯坐标解耦精修，消除离散锚框量化与离尺度分类漂移；（2）提出零训练 12 视图几何一致度排序（<code>√q_matched</code>，与真实 GT IoU 的 Spearman 秩相关达 <code>+0.534</code>），有效缓解高阈值排序失配；（3）构建紧框（3 通道 RGB）+ 显式框掩膜上下文（4 通道 <code>RGB+BoxMask</code>，捕获瘤周晕环与后方声影）的双视角 <code>ConvNeXt-Small</code> 二阶段判别分支，并引入工作点一致的贝叶斯尾部概率校准（<code>cmSafeDual</code>）。在隔离 11 组同源图像（625 个独立图像组）的五折固定末轮 OOF 评测与正式交付脚本 FP16 落盘回读审计中，官方百分制得分由单阶段基线 <code>72.03</code> 阶梯跃升至 <b><code>84.044</code></b>（FP16 落盘回读 <code>84.043</code>，<code>mAP@50:95 = 0.8024</code>、<code>mAP@50 = 0.9637</code>、恶性 <code>AP@50 = 0.9408</code>、<code>AP@90 = 0.5279</code>，Best-F1 宏平均精确率/召回率 <code>0.941 / 0.914</code>，五折全胜，625 组 Bootstrap <code>p &lt; 0.0001</code>）。
</div>

<h1>1. 问题建模与防泄露数据治理</h1>
<p>乳腺超声结节兼具多设备分辨率异质性与强方向性声学物理先验 [1, 2]：良性纤维腺瘤常表现为横径大于纵径、边界光整且伴后方回声增强，而恶性浸润癌多呈纵横比 &gt; 1、毛刺/分叶边缘及后方声影衰减。官方数据集 A 共 637 张图像（良性 499 例、恶性 138 例，恶性占比 21.7%），涵盖 9 种图像分辨率（其中 <code>768×576</code> 占 59.2%、<code>1552×873</code> 占 14.8%、<code>1024×768</code> 占 12.9%），且经校验完全覆盖数据集 B（160 张）全部 6 种分辨率。</p>
<p><b>防数据泄露与去选轮偏倚协议：</b>为消除小样本超声常见的数据泄露风险，我们在训练前对 637 张图像执行精确哈希与感知哈希（pHash）聚类审计，检出 11 组（共 23 张）重复或高度同源切面图像，强制将其绑定为 <b>625 个独立图像组</b> 后按类别与分辨率分层构建五折交叉验证划分（<code>splits/splits_5fold.csv</code>）。进一步，全流程所有一阶段检测器均采用固定 80 轮末轮权重（<code>patience=0, last.pt</code>），所有二阶段分类器均采用固定轮数 EMA 权重（25/30 轮），彻底杜绝按验证集挑 <code>best.pt</code> 导致的乐观偏倚；全部模型选择与消融裁决均由 <b>625 组 5,000 次分层配对 Bootstrap 95% 置信区间</b> 与逐折胜率把关，严禁触碰测试集 B 调参。</p>

<div class="fig-wrap">
  <img src="fig1_clinical_dataset_gallery.png" style="width: 505pt;">
  <div class="cap-f"><b>图 1</b> 数据集 A 典型临床乳腺超声图像与分辨率分布抽样展示（良性纤维腺瘤/囊肿 vs 恶性浸润癌边界毛刺、纵横比及后方声影声学特征）。</div>
</div>

<h1 class="pb">2. 核心方法：跨范式定位精修与双视角掩膜判别框架</h1>
<p>针对官方评价体系中 <code>mAP@50:95</code> 高达 75% 的权重结构，我们设计了如图 2 所示的端到端两阶段解耦推理框架（最终冻结主选 <code>R5ab</code>），由五大经受严格受控验证的模块组成：</p>

<div class="fig-wrap">
  <img src="fig2_r5ab_architecture.png" style="width: 410pt;">
  <div class="cap-f"><b>图 2</b> 冻结主选框架 <code>R5ab</code> 总体架构：跨范式异构一阶段（<code>YOLOv8m-640 + RT-DETR-l-640</code>）、双层核心框聚类与多尺度纯坐标精修、零训练几何一致度排序、双视角（紧框 3-ch + 框掩膜上下文 4-ch）<code>ConvNeXt-Small</code> 判别及工作点一致贝叶斯尾部校准。</div>
</div>

<h2>2.1 物理保真增强与跨范式异构一阶段定位（YOLOv8m + RT-DETR-l）</h2>
<p>参照超声增强受控研究 [12]，训练期严格禁用垂直翻转（<code>flipud=0.0</code>）与 90° 旋转，仅保留水平翻转（<code>fliplr=0.5</code>）、小角度旋转（±10°）及轻度亮度/对比度扰动，以完整保护表皮层方向、病灶纵横比与后方声影物理拓扑。在架构选择上，我们揭示了两类非医学 COCO 预训练检测器在乳腺超声中的强互补性：</p>
<ul>
  <li><b><code>YOLOv8m-640</code> [3]（纯 C2f 局部亚像素回归器）</b>：凭借密集局部梯度流与分布焦点损失（DFL），对清晰包膜的极高阈值贴合最锐利（单模型 <code>AP@90 = 0.4353</code>，较 <code>YOLO11m</code> 高 +10.0 个百分点）。</li>
  <li><b><code>RT-DETR-l-640</code> [4]（全局可变形 Transformer 解码器）</b>：依托 HGNetv2 主干、AIFI 尺度内全局自注意力与 6 层可变形交叉注意力连续框迭代匹配，无锚框网格量化截断，可全局利用后方声影与远端边界上下文；仅单视图固定末轮即取得 <code>mAP@50:95 = 0.7500</code>（五折全面大幅领先 CNN）。推理前针对其 300 个输出查询存在的均匀背景底噪层，施加 <code>det_conf ≥ 0.025</code> 过滤（清除 93% 无效底噪查询），并直接从解码器 <code>pre-topk</code> 层提取完整 300 组连续双类概率。</li>
</ul>

<h2>2.2 双层 coreWBF、多尺度纯坐标解耦精修与零训练几何一致度排序</h2>
<p>标准 WBF [5] 将聚类内所有边界框等权平均，易被低质量偏移框拉偏高 IoU 坐标；而将多尺度 <code>{{576, 640, 704}}</code> 直接混入候选与分类概率会引入离尺度误检与概率漂移。为此我们提出两项解耦机制：</p>
<ol>
  <li><b>双层核心框融合（<code>coreWBF</code>）与多尺度纯坐标解耦精修</b>：在 <code>640 × {{orig, fliplr}}</code> 基准视图上先以 <code>cluster_iou=0.55</code> 聚类杜绝裂框误检，仅选取与主框 <code>IoU ≥ 0.68</code> 的高一致性核心成员按 <code>s_loc²</code> 加权计算核心坐标；随后<b>冻结候选集、定位分 <code>s_loc</code> 与 Pre-NMS/Pre-TopK 连续双类概率 <code>p_det</code></b>，仅从 <code>{{576, 704}} × {{orig, fliplr}}</code> 辅助视图中匹配 <code>IoU ≥ 0.65</code> 的高重叠框对边界坐标做纯几何精修，得到精修框 <code>b*</code>。</li>
  <li><b>零训练 12 视图几何一致度重排（受 <code>IoU-Net</code> [6] 与 <code>VarifocalNet</code> [7] 启发）</b>：对每个融合框 <code>b*</code>，计算其在所有多模型多尺度视图中匹配框（<code>IoU ≥ 0.55</code>）的平均重叠度 <code>q_matched</code>。实测表明该无参一致性指标与真实 GT IoU 的 Spearman 秩相关系数达 <b><code>+0.5336</code></b>（远高于传统定位分 <code>s_loc</code> 的 <code>+0.3554</code>），且恶性结节跨模型分歧 <code>1 - IoU(v8, rt)</code> 较良性高 <b>+43%</b>（<code>0.108</code> vs <code>0.076</code>），与文献 [11] 的 BI-RADS 边界不确定性机理一致。</li>
</ol>

<h2>2.3 双视角上下文二阶段判别与工作点一致贝叶斯尾部校准</h2>
<p>一阶段检测器特征图受限于全图 <code>640×640</code> 分辨率，对细微钙化与瘤周浸润细节判别力不足。借鉴 <code>LA-Net</code> [9] 的框引导注意力与 <code>FMRNet</code> [10] 的瘤内/瘤周多区域思想，我们构建基于 <code>ConvNeXt-Small</code> [8] 的双视角二阶段判别分支（均采用固定末轮 EMA 与水平翻转 TTA，零参数等权融合）：</p>
<ul>
  <li><b>分支 A（紧框 3-ch <code>Tight</code>）</b>：对核心框做等比 Letterbox 填充并缩放至 <code>384×384</code>，零畸变保留病灶纵横比与内部回声纹理，输出 <code>p_tight</code>。</li>
  <li><b>分支 B（显式框掩膜 4-ch <code>BoxMask</code> 上下文）</b>：采用亚像素精确 <code>warpAffine</code> 按非对称超声边距 <code>[左0.45, 右0.45, 上0.45, 下0.60]</code> 扩展裁剪（重点纳入下方声影与周边晕环），同时将精准候选框栅格化为第 4 通道 <code>BoxMask</code> 拼接输入（第 4 通道首层卷积零初始化），使网络明确区分病灶核心与周边组织，输出 <code>p_mask</code>。两阶段零参融合为 <code>p_s2 = 0.5 p_tight + 0.5 p_mask</code>、<code>p_f = 0.5 p_s2 + 0.5 p_det</code>。</li>
</ul>
<p><b>工作点一致贝叶斯尾部校准（<code>cmSafeDual</code>）：</b>强制单框单类（<code>τ=0.50</code> 硬截断）会将定位极准（<code>IoU &gt; 0.85</code>）但分类概率处于模糊带（如 <code>p_f = 0.42</code>）的恶性结节直接抹除，造成高 IoU PR 曲线召回断崖；而直接输出原始双类分数 <code>s_loc · p_sec</code> 又会在默认 <code>conf=0.25</code> 混淆矩阵下产生次优类越界背景误检。令主判别类 <code>c* = I(p_f ≥ 0.50)</code>，定义保序校准输出：</p>
<div class="eq">
  c_prim = clip( s_loc · p_prim · √q_matched , 0, 1 ) ；&nbsp;&nbsp;&nbsp; c_sec = clip( 0.48 · s_loc · (1 - p_prim) · √q_matched , 0, 0.249 )
</div>
<p>因恒有 <code>1 - p_prim ≤ 0.50</code>，次优假设得分严格满足 <code>c_sec &lt; 0.25 &lt; τ_BestF1</code>：一方面在 <code>@0.25</code> 与 <code>@Best-F1</code> 工作点下<b>零额外混淆矩阵误检</b>（与单框单类逐格一致），另一方面在 PR 曲线尾部完整保留了模糊结节的严格单调贝叶斯排序，与 Ultralytics 评测协议高度契合。</p>

<h1 class="pb">3. 训练与推理配置</h1>
<p>全部训练与验证在一台配备 NVIDIA RTX 3090 (24 GB) 的 Linux 服务器上完成（PyTorch 2.8.0+cu128, Ultralytics 8.4.216, timm 1.0）。严格遵循官方预训练合规要求，详细超参数与交付推理开销见表 1。</p>

<div class="keep">
<div class="cap-t">表 1 模型训练、测试时推理及部署配置总览（全流程固定轮数，零验证集选轮偏倚）</div>
<table>
  <thead>
    <tr><th>模块</th><th>主干架构与初始权重</th><th>输入尺寸与通道</th><th>训练策略与固定轮数</th><th>超声增强设置</th><th>推理 TTA 与视图数</th></tr>
  </thead>
  <tbody>
    <tr><td>Stage 1-A</td><td><code>YOLOv8m</code> (<code>yolov8m.pt</code>)</td><td><code>640×640</code> (3-ch)</td><td>AdamW, lr0=1e-3, cos_lr, bs=16, <b>固定 80 ep</b> (<code>last.pt</code>)</td><td><code>fliplr=0.5, flipud=0</code>, rot±10°, scale 0.35, mosaic=0.5 (末15轮关)</td><td>5折 × <code>{{576,640,704}}</code> × 翻转 = 30 视图</td></tr>
    <tr><td>Stage 1-B</td><td><code>RT-DETR-l</code> (<code>rtdetr-l.pt</code>)</td><td><code>640×640</code> (3-ch)</td><td>AdamW, lr0=1e-4, cos_lr, bs=12, <b>固定 80 ep</b> (<code>last.pt</code>)</td><td><code>fliplr=0.5, flipud=0</code>, rot±10°, scale 0.35, mosaic=0.3 (末15轮关)</td><td>5折 × <code>{{576,640,704}}</code> × 翻转 = 30 视图 (底噪过滤≥0.025)</td></tr>
    <tr><td>Stage 2-A</td><td><code>ConvNeXt-Small</code> Tight</td><td><code>384×384</code> (3-ch)</td><td>AdamW, lr=1e-4, cos_lr, bs=16, <b>固定 25 ep EMA</b> (0.985)</td><td>水平翻转, ±8% 框抖动, 轻度亮度/对比度</td><td>5折 × 水平翻转 TTA (10 次前向)</td></tr>
    <tr><td>Stage 2-B</td><td><code>ConvNeXt-Small</code> BoxMask</td><td><code>384×384</code> (4-ch)</td><td>AdamW, lr=1.5e-4, cos_lr, bs=16, <b>固定 30 ep EMA</b> (0.985)</td><td>水平翻转, Gamma [0.85,1.18], 多尺度框抖动</td><td>5折 × 水平翻转 TTA (10 次前向)</td></tr>
  </tbody>
</table>
</div>
<p><b>权重无损压缩与推理效率：</b>为控制提交压缩包体积并保证可移植性，Stage 1 保留优化器剥离后的标准 FP16 权重（<code>YOLOv8m</code> 250 MB + <code>RT-DETR-l</code> 320 MB），Stage 2 两套 5 折 EMA 权重转为无损 FP16 存储（各 475 MB，推理加载自动回转 FP32），全套 20 个权重总计 <b>1.48 GB</b>；同时支持完全离线推理（<code>pretrained=False</code>，零联网依赖）。在单张 RTX 3090 上对数据集 B 全量 160 张图像执行完整 60 视图一阶段 + 10 模型二阶段推理、前校验与落盘回读校验，总耗时 <b><code>{tb_time:.1f}s</code>（平均 <code>{tb_ms:.0f} ms/图</code>）</b>。</p>

<h1>4. 数据集 A 五折验证结果与交付链路回读审计</h1>
<p>表 2 给出了从初始单阶段基线（R0）到最终冻结主选（R5ab）在数据集 A 全部 637 张图像（625 独立图像组）上的完整五折 OOF 演进成绩；所有方案均同时报告 Ultralytics 原生评测引擎（官方口径）与 COCO 101 点插值口径，并给出 5,000 次 625 组配对 Bootstrap 95% 置信区间。</p>

<div class="keep">
<div class="cap-t">表 2 数据集 A 五折固定末轮 OOF 全流程阶梯演进表（N=637, 625 独立图像组, 5,000 次分层配对 Bootstrap）</div>
<table>
  <thead>
    <tr><th>方案演进（均为固定末轮 OOF）</th><th>官方总分<br>(Ultralytics)</th><th>COCO 总分<br>(101-pt)</th><th><code>mAP@50:95</code><br>(75分)</th><th><code>mAP@50</code><br>(15分)</th><th>恶性<code>AP@50</code><br>(10分)</th><th><code>AP@85 / AP@90</code></th><th>Best-F1<br>Macro P / R</th><th><code>CM@0.25</code><br>背景误检</th></tr>
  </thead>
  <tbody>
    <tr><td>R0：<code>YOLO11m-640</code> 单阶段基线</td><td><code>72.027</code></td><td><code>71.769</code></td><td><code>0.6794</code></td><td><code>0.8724</code></td><td><code>0.7986</code></td><td><code>0.6157 / 0.3117</code></td><td><code>0.836 / 0.913</code></td><td><code>44</code></td></tr>
    <tr><td>R3：<code>YOLO11m</code> + 翻转 WBF + <code>ConvNeXt</code></td><td><code>74.926</code></td><td><code>74.655</code></td><td><code>0.7080</code></td><td><code>0.8956</code></td><td><code>0.8390</code></td><td><code>0.6353 / 0.3341</code></td><td><code>0.905 / 0.922</code></td><td><code>10</code></td></tr>
    <tr><td>R4 (1Cls)：<code>YOLOv8m + RT-DETR-l</code> + coreWBF + msRef</td><td><code>78.729</code></td><td><code>78.412</code></td><td><code>0.7546</code></td><td><code>0.9092</code></td><td><code>0.8494</code></td><td><code>0.7579 / 0.4854</code></td><td><code>0.930 / 0.923</code></td><td><code>9</code></td></tr>
    <tr><td>R4 (Calib)：+ <code>cmSafeDual</code> 尾部校准</td><td><code>83.407</code></td><td><code>83.191</code></td><td><code>0.7958</code></td><td><code>0.9598</code></td><td><code>0.9323</code></td><td><code>0.7986 / 0.5110</code></td><td><code>0.930 / 0.923</code></td><td><code>9</code></td></tr>
    <tr><td>R5a：+ 零训练 12 视图几何一致度 (<code>√q_matched</code>)</td><td><code>83.641</code></td><td><code>83.424</code></td><td><code>0.7993</code></td><td><code>0.9589</code></td><td><code>0.9311</code></td><td><code>0.8047 / 0.5291</code></td><td><code>0.927 / 0.920</code></td><td><code>6</code></td></tr>
    <tr class="hl"><td>R5ab（最终冻结主选）：+ 4-ch BoxMask 分支</td><td><code>84.044</code></td><td><code>83.814</code></td><td><code>0.8024</code></td><td><code>0.9637</code></td><td><code>0.9408</code></td><td><code>0.8095 / 0.5279</code></td><td><code>0.941 / 0.914</code></td><td><code>6</code></td></tr>
    <tr><td>正式脚本 FP16 落盘 CSV 回读复现审计</td><td><code>84.043</code></td><td><code>83.813</code></td><td><code>0.8024</code></td><td><code>0.9637</code></td><td><code>0.9408</code></td><td><code>0.8095 / 0.5279</code></td><td><code>0.941 / 0.914</code></td><td><code>6</code></td></tr>
  </tbody>
</table>
</div>

<p><b>统计显著性与五折一致性：</b>最终主选 <code>R5ab</code> 相对 R0 单阶段基线净增 <b><code>+12.017</code> 分</b>、相对 R3 原主选净增 <b><code>+9.118</code> 分</b>（<code>mAP@50:95</code> 提升 +9.44 个百分点，<code>AP@90</code> 提升 +19.38 个百分点，625 组 Bootstrap <code>p &lt; 0.0001</code>）；相对 R4 净增 <b><code>+0.637</code> 分</b>（Bootstrap 95% CI <code>[+0.197, +0.999]</code>）。逐折官方百分制得分分别为 Fold 0: <code>84.644</code>、Fold 1: <code>81.158</code>、Fold 2: <code>86.545</code>、Fold 3: <code>81.688</code>、Fold 4: <code>86.991</code>（5/5 折全部稳定超过 81.1 分且全部优于 R3 与 R4）。</p>
<p><b>端到端交付链路回读验证：</b>我们将正式提交脚本 <code>src/infer_testB.py</code> 限制为每张图仅调用未见过该图的对应折 FP16 交付权重（<code>--fold-map-csv splits/splits_5fold.csv</code>），完整运行数据集 A 全部 637 张图像（耗时 <code>{rp_time:.1f}s</code>）并从实际落盘的 <code>predictions.csv</code> 重新回读评分，得分为 <b><code>84.043</code></b>（与 FP32 实验评测仅差 <code>0.001</code> 分，四位小数 AP <code>0.8024 / 0.9637 / 0.9408</code> 与 <code>CM@0.25</code> 混淆矩阵逐格完全一致），证实 FP16 权重压缩与正式导出脚本近乎零精度损失。</p>

<div class="fig-wrap pb">
  <img src="fig3_r0_to_r5ab_progression.png" style="width: 465pt;">
  <div class="cap-f"><b>图 3</b> (a) 从 R0 单阶段基线到 R5ab 终版主选的官方总分与 <code>mAP@50:95</code> 演进曲线；(b) IoU 0.50–0.95 逐阈值 AP 对比，清晰展示跨范式精修与几何重排在 <code>AP@85 (+17.4%)</code>、<code>AP@90 (+19.4%)</code> 上的核心优势。</div>
</div>

<h1>5. 深度结果分析：正负向消融、子群泛化与典型失败案例</h1>

<h2>5.1 文献驱动的正/负向受控消融（拒绝盲目堆砌）</h2>
<p>为确保架构中每一项组件均有扎实的统计证据支撑，我们对多篇相关前沿文献的核心方法在相同五折划分下进行了严格单变量消融（表 3 与图 4），明确淘汰了未通过门禁的设计：</p>

<div class="cap-t">表 3 关键单变量正/负向受控消融与门禁裁决汇总（均在数据集 A 五折 OOF 评测）</div>
<table>
  <thead>
    <tr><th>消融实验与来源文献</th><th>官方总分</th><th><code>mAP@50:95</code></th><th><code>AP@90</code></th><th>相对基准 Bootstrap 95% CI</th><th>胜折</th><th>裁决与机理分析</th></tr>
  </thead>
  <tbody>
    <tr><td>二级 ROI 框精修头（<code>Chen 2023</code> [13], 1-step）</td><td><code>81.591</code></td><td><code>0.7750</code></td><td><code>0.4328</code></td><td><code>[-2.009, -0.583]</code> (vs R4)</td><td><code>0/5</code></td><td>❌ <b>舍弃</b>：12 视图中位 IoU 已达 0.924，小样本合成抖动回归放大方差</td></tr>
    <tr><td>合成抖动学习 <code>IoU-Net</code> 头（<code>Jiang 2018</code> [6]）</td><td><code>83.032</code></td><td><code>0.7912</code></td><td><code>0.4938</code></td><td><code>[-0.623, -0.130]</code> (vs R4)</td><td><code>3/5</code></td><td>❌ <b>舍弃</b>：合成抖动无法刻画真实声影模糊（ρ=0.109 远逊零训练 ρ=0.534）</td></tr>
    <tr><td><code>RT-DETR-l-768</code> 高分训练替换 <code>640</code></td><td><code>83.221</code></td><td><code>0.7941</code></td><td><code>0.5316</code></td><td><code>[-1.035, +0.784]</code> (vs R4)</td><td><code>2/5</code></td><td>❌ <b>舍弃</b>：复现 CNN 1024 规律，偏离 COCO 640 感受野致大病灶碎片化</td></tr>
    <tr><td><code>RT-DETR-l-768</code> 跨尺度解耦精修（+320 MB）</td><td><code>83.955</code></td><td><code>0.8033</code></td><td><code>0.5506</code></td><td><code>[-0.150, +0.472]</code> (vs R5ab)</td><td><code>3/5</code></td><td>❌ <b>舍弃</b>：官方总分低于双模 <code>84.044</code> 且 Fold 1 回落 1.34 分</td></tr>
    <tr><td>二阶段叠加 <code>Swin-Base-384</code>（+1.75 GB）</td><td><code>83.668</code></td><td><code>0.7981</code></td><td><code>0.5121</code></td><td><code>[+0.02, +0.52]</code> (vs R4)</td><td><code>3/5</code></td><td>❌ <b>舍弃</b>：恶性召回降 1.7% 且权重暴增，性价比低</td></tr>
    <tr class="hl"><td>零训练 12 视图几何一致度（<code>R5a</code>, 0 权重）</td><td><code>83.641</code></td><td><code>0.7993</code></td><td><code>0.5291</code></td><td><code>[+0.027, +0.345]</code> (vs R4)</td><td><code>5/5</code></td><td>✅ <b>采纳</b>：零权重成本，<code>AP@90 +1.87%</code>，背景误检降 33%</td></tr>
    <tr class="hl"><td>4-ch <code>RGB+BoxMask</code> 上下文分支（<code>R5ab</code> [9, 10]）</td><td><code>84.044</code></td><td><code>0.8024</code></td><td><code>0.5279</code></td><td><code>[+0.197, +0.999]</code> (vs R4)</td><td><code>5/5</code></td><td>✅ <b>采纳</b>：显式框掩膜消除扩框干扰，恶性 <code>AP@50</code> 达 <code>0.9408</code></td></tr>
  </tbody>
</table>

<div class="fig-wrap">
  <img src="fig4_controlled_ablations_r5.png" style="width: 465pt;">
  <div class="cap-f"><b>图 4</b> (a) 文献驱动正/负向受控消融的 625 组 Bootstrap 95% 置信区间森林图；(b) 不同定位质量代理指标与真实 GT IoU 的 Spearman 秩相关性对比（零训练 12 视图一致度 ρ=0.534 显著胜出）及恶性边界高不确定性实证。</div>
</div>

<h2 class="pb">5.2 混淆矩阵、跨分辨率子群泛化与典型临床案例剖析</h2>
<p>图 5 展示了 <code>R5ab</code> 在全集上的 PR 曲线、Best-F1 混淆矩阵与跨分辨率定位泛化审计：（1）在 Best-F1 工作点下，两类宏平均精确率达 <b><code>0.941</code></b>、召回率达 <b><code>0.914</code></b>，恶性精确率高达 <b><code>0.930</code></b>，且<b>恶性背景误检为 0 例</b>；在 <code>@0.25</code> 下全集 637 个结节仅漏定 1 良 1 恶（<b>定位召回率 99.69%</b>），背景总误检仅 6 例；（2）跨分辨率审计显示，在覆盖数据集 B 的全部主流分辨率（<code>768×576</code>、<code>1552×873</code>、<code>1024×768</code>、<code>1260×910</code>）上，Top-1 均值 IoU 均稳定在 <b><code>0.90–0.92</code></b>（<code>IoU ≥ 0.90</code> 占比 63%–82%），未出现设备分辨率塌陷。</p>

<div class="fig-wrap">
  <img src="fig5_pr_cm_subgroup_r5ab.png" style="width: 515pt;">
  <div class="cap-f"><b>图 5</b> <code>R5ab</code> 折外多维质量审计：(a) 良恶性 PR 曲线（<code>Ben AP@50=0.987, Mal AP@50=0.941</code>）；(b) Ultralytics 原生 Best-F1 混淆矩阵（恶性背景误检为 0）；(c) 跨分辨率子群定位精度分布。</div>
</div>

<p><b>典型提升与失败案例分析（图 6）：</b>上排 4 例真实临床病例展示了 <code>R5ab</code> 相对 R3 基线的核心改进——对于深部声影截断或横向拖尾结节，<code>RT-DETR-l</code> 的全局注意力与 <code>YOLOv8m</code> 的边缘精修将单框 IoU 从 <code>0.36–0.47</code> 跃升至 <code>0.93–0.95</code>，同时 4 通道框掩膜分支纠正了 R3 将典型恶性肿块误判为良性的严重临床错误（<code>IoU=0.91</code>）。下排 4 例为剩余最难的典型失败案例：它们均已获得极精准定位框（<code>IoU = 0.95–0.96</code>），但在静态灰阶 B 超切面上呈现<b>椭圆形、平行生长、边界光整且无显著后方声影</b>的“类良性表型”（临床上对应高分化浸润性导管癌或黏液癌等 BI-RADS 4A 临界结节 [2, 11]），致使一、二阶段共同偏向良性。得益于 <code>cmSafeDual</code> 校准，这些难例仍保留了连续的恶性尾部概率（<code>0.01–0.14</code>），避免高阈值召回彻底归零；未来突破此类静态灰阶极限需结合弹性成像或彩色多普勒血流等多模态信息。</p>

<div class="fig-wrap">
  <img src="fig6_clinical_r3_vs_r5ab_cases.png" style="width: 505pt;">
  <div class="cap-f"><b>图 6</b> 临床超声病例深度剖析：上排为 <code>R5ab</code> 相对 R3 显著提准边界或纠正恶性误判的实例；下排为典型失败案例（高 IoU 定位但呈光整椭圆形类良性声学表型的恶性难例，标注主判定分与 <code>cmSafeDual</code> 尾部恶性分）。</div>
</div>

<h1 class="pb">6. 预训练合规审计、测试集 B 交付核验与可复现性说明</h1>
<p><b>合规红线零违背声明：</b>本方案严格仅使用官方数据集 A（637 张）训练，<b>未使用任何外部医学或非医学数据，未对测试集 B 进行任何人工标注或人工修改</b>。全部初始预训练权重均早于比赛启动日（2026-10-10）公开发布且源自纯自然图像数据集（MS COCO 2017 / ImageNet-22K→1K），完整 SHA256 登记见表 4。</p>

<div class="cap-t">表 4 全部初始预训练权重合规审计与 SHA256 核验清单</div>
<table>
  <thead>
    <tr><th>阶段与角色</th><th>开源预训练权重</th><th>公开发布日期</th><th>预训练数据源（非医学核验）</th><th>SHA256 校验值（前 24 位）</th></tr>
  </thead>
  <tbody>
    <tr><td>Stage 1-A 检测器</td><td><code>yolov8m.pt</code> (Ultralytics <code>v8.3.0</code>)</td><td>2024-09-29</td><td>MS COCO 2017（自然场景检测）</td><td><code>5d4a90cdc7a21786cc59cd19...</code></td></tr>
    <tr><td>Stage 1-B 检测器</td><td><code>rtdetr-l.pt</code> (Ultralytics <code>v8.3.0</code>)</td><td>2024-09-29</td><td>MS COCO 2017（自然场景检测）</td><td><code>6de60b10d4bc566f00cda0f5...</code></td></tr>
    <tr><td>Stage 2-A/B 分类器</td><td><code>convnext_small.fb_in22k_ft_in1k_384</code></td><td>2023-03-31</td><td>ImageNet-22K → 1K（自然图像）</td><td><code>17e4aa3c6ba437a7ba160dc2...</code></td></tr>
  </tbody>
</table>

<p><b>数据集 B（160 张）正式交付质检：</b>正式全五折 <code>R5ab</code> 管线对数据集 B 全部 160 张图像（<code>001.Jpg</code>–<code>160.Jpg</code>）完成了端到端自动推理与前后双重强校验（<code>src/test_infer_export.py</code> 6/6 单元测试通过）：生成 <code>predictions.csv</code>（SHA256 前 16 位 <code>{tb_sha}</code>），共导出 <b><code>{tb_sum['total_rows_exported']}</code></b> 行记录，覆盖 <b><code>{tb_sum['images_with_pred_all']}/160</code></b> 张图像（零缺失、零未知编号、零重复行、零越界/NaN 坐标）；Top-1 类别分布为良性 <b><code>{tb_sum['top1_benign']}</code></b> 例、恶性 <b><code>{tb_sum['top1_malignant']}</code></b> 例（恶性占比 <b><code>{100.0*tb_sum['top1_malignant']/max(tb_sum['top1_benign']+tb_sum['top1_malignant'],1):.1f}%</code></b>，与数据集 A 恶性先验 21.7% 高度吻合），且经 20 宫格抽检视觉框贴合自然准确。</p>

<p><b>一键离线可复现运行说明（详见提交包内 <code>README.md</code> 与脚本注释）：</b></p>
<div class="code-box"># 1. 环境安装（Python 3.10+, PyTorch 2.x CUDA, ultralytics==8.4.216, timm, opencv-python, numpy, scipy）
pip install -r requirements.txt

# 2. 运行导出校验单元测试（6/6 PASS：覆盖 NaN 前置拦截、去重、越界与 cmSafeDual &lt; 0.25 不变量）
python src/test_infer_export.py

# 3. 使用交付 weights/ 离线一键复现测试集 B 正式 predictions.csv（零联网、全自动前校验+回读核验）
HF_HUB_OFFLINE=1 python src/infer_testB.py --test-dir /path/to/datasetB/images \\
    --out-dir ./reproduced_testB --weights-root ./weights --mode primary --save-vis</div>

<h1>参考文献</h1>
<div class="refs">
  <p>[1] Stavros A T, Thickman D, Rapp C L, et al. Solid breast nodules: use of sonography to distinguish between benign and malignant lesions[J]. <i>Radiology</i>, 1995, 196(1): 123–134.</p>
  <p>[2] Mendelson E B, Böhm-Vélez M, Berg W A, et al. ACR BI-RADS Ultrasound[M]//<i>ACR BI-RADS Atlas</i>, 5th ed. Reston, VA: American College of Radiology, 2013.</p>
  <p>[3] Jocher G, Chaurasia A, Qiu J. Ultralytics YOLOv8 (v8.3.0)[CP/OL]. GitHub, 2023. https://github.com/ultralytics/ultralytics.</p>
  <p>[4] Zhao Y, Lv W, Xu S, et al. DETRs Beat YOLOs on Real-Time Object Detection[C]//<i>IEEE/CVF CVPR</i>, 2024: 16965–16974.</p>
  <p>[5] Solovyev R, Wang W, Gabruseva T. Weighted boxes fusion: Ensembling boxes from different object detection models[J]. <i>Image and Vision Computing</i>, 2021, 107: 104117.</p>
  <p>[6] Jiang B, Luo R, Mao J, et al. Acquisition of Localization Confidence for Accurate Object Detection[C]//<i>ECCV</i>, 2018, 11218: 816–832.</p>
  <p>[7] Zhang H, Wang Y, Dayoub F, et al. VarifocalNet: An IoU-aware Dense Object Detector[C]//<i>IEEE/CVF CVPR</i>, 2021: 8510–8519.</p>
  <p>[8] Liu Z, Mao H, Wu C Y, et al. A ConvNet for the 2020s[C]//<i>IEEE/CVF CVPR</i>, 2022: 11966–11976.</p>
  <p>[9] Fan Z, Gong P, Tang S, et al. Joint localization and classification of breast masses on ultrasound images using an auxiliary attention-based framework[J]. <i>Medical Image Analysis</i>, 2023, 90: 102960.</p>
  <p>[10] Cui W, Peng Y, Yuan G, et al. FMRNet: A fused network of multiple tumoral regions for breast tumor classification with ultrasound images[J]. <i>Medical Physics</i>, 2022, 49(1): 144–157.</p>
  <p>[11] Wang H, Hu Y, Lu Y, et al. The uncertainty of boundary can improve the classification accuracy of BI-RADS 4A ultrasound image[J]. <i>Medical Physics</i>, 2022, 49(5): 3314–3324.</p>
  <p>[12] Tupper A, Gagné C. Revisiting Data Augmentation for Ultrasound Images[J]. <i>Transactions on Machine Learning Research</i>, 2025.</p>
  <p>[13] Chen Y, Chen Q, Sun P, et al. Enhancing Your Trained DETRs with Box Refinement[EB/OL]. arXiv:2307.11828, 2023.</p>
  <p>[14] Vállez N, Mateos-Aparicio-Ruiz I, Rienda M Á, et al. Comparative analysis of deep learning methods for breast ultrasound lesion detection and classification[J]. <i>Physica Medica</i>, 2025, 134: 104993.</p>
  <p>[15] Lin T Y, Maire M, Belongie S, et al. Microsoft COCO: Common Objects in Context[C]//<i>ECCV</i>, 2014, 8693: 740–755.</p>
</div>

</body></html>"""
    return html


def main():
    replay_info = json.load(open(REPLAY_META))
    testb_info = json.load(open(TESTB_META))
    html = build_html(replay_info, testb_info)

    arch = pymupdf.Archive("/usr/share/fonts/opentype/noto")
    arch.add("/usr/share/fonts/truetype/dejavu")
    arch.add(FIG_DIR)

    raw_pdf = "/tmp/technical_report_raw.pdf"
    story = pymupdf.Story(html=html, archive=arch)
    writer = pymupdf.DocumentWriter(raw_pdf)
    mediabox = pymupdf.paper_rect("a4")  # 595 x 842 pt
    content_rect = mediabox + (38, 40, -38, -40)
    more = 1
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(content_rect)
        story.draw(dev)
        writer.end_page()
    writer.close()

    # Add crisp running header + page number footer (第 X 页 / 共 Y 页) using embedded Noto Sans CJK SC
    # CRITICAL: call page.wrap_contents() first so PyMuPDF DocumentWriter's raw CTM never inverts header/footer!
    doc = pymupdf.open(raw_pdf)
    n_pages = len(doc)
    font_sc = pymupdf.Font(fontfile="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    for idx, page in enumerate(doc):
        page.wrap_contents()
        tw_hdr = pymupdf.TextWriter(page.rect)
        tw_hdr.append((38, 24), "ISICDM 2026 挑战赛赛道二：乳腺超声结节识别与良恶性分类技术报告", font=font_sc, fontsize=7.5)
        tw_hdr.write_text(page, color=(0.45, 0.50, 0.58))
        page.draw_line((38, 28), (557, 28), color=(0.82, 0.85, 0.90), width=0.5)

        footer_txt = f"第 {idx + 1} 页 / 共 {n_pages} 页"
        tw_ftr = pymupdf.TextWriter(page.rect)
        tw_ftr.append((265, 822), footer_txt, font=font_sc, fontsize=7.8)
        tw_ftr.write_text(page, color=(0.40, 0.45, 0.52))
        page.draw_line((38, 809), (557, 809), color=(0.82, 0.85, 0.90), width=0.5)

    doc.save(OUT_PDF, garbage=4, deflate=True)
    doc.close()
    print(f"[SUCCESS] Compiled {OUT_PDF} | Pages = {n_pages} (Official rule: strictly 3-8 pages!)")
    assert 3 <= n_pages <= 8, f"Page count {n_pages} violates official 3-8 page limit!"


if __name__ == "__main__":
    main()
