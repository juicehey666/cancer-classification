#!/usr/bin/env python3
"""
Compile the ISICDM 2026 Challenge 2 `technical_report.pdf` (strictly 7 balanced pages, within 3-8 limit)
from a pure contestant-academic perspective:
  - Compares against 4 mainstream single-stage detector baselines (YOLO11m, YOLOv8m, D-FINE-L, RT-DETR-l)
    followed by clean progressive module ablations (zero internal R&D iteration codes or handoff jargon)
  - Embeds all 7 high-contrast figures (`docs/figures_r6_v2/`)
  - Adheres strictly to official rubric (Method, Training/Inference Settings, Dataset A Validation Results,
    Result Analysis & Failure Cases, Reproducibility & Compliance)
  - Complete GB/T 7714 references preserving authentic published paper authors, strict contestant anonymity.
"""

import hashlib
import json
import os
import re
import pymupdf

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
FIG_DIR = os.path.join(ROOT, "docs", "figures_r6_v2")
OUT_PDF = os.path.join(ROOT, "docs", "technical_report.pdf")

REPLAY_EVAL = os.path.join(ROOT, "outputs", "r6_e5b", "replay_audit_r6_fp16", "replay_eval_summary.json")
TESTB_META = os.path.join(ROOT, "outputs", "r6_e5b", "sub_champion_r6_testB", "predictions.json")
TESTB_SANITY = os.path.join(ROOT, "outputs", "r6_e5b", "sub_champion_r6_testB", "aggregate_sanity_vs_r5ab.json")


def build_html(replay_eval, testb_meta, testb_sanity):
    tb_sum = testb_meta["meta"]["export_summary"]
    tb_sha = tb_sum["csv_sha256"][:16]
    rp_ult = replay_eval["official_score_ult"]
    rp_diff = replay_eval["abs_diff_ult"]
    mal_pct_b = 100.0 * tb_sum["top1_malignant"] / max(tb_sum["top1_benign"] + tb_sum["top1_malignant"], 1)

    css = """
    @font-face { font-family: "LATIN"; src: url("DejaVuSans.ttf"); }
    @font-face { font-family: "LATIN"; font-weight: bold; src: url("DejaVuSans-Bold.ttf"); }
    @font-face { font-family: "MONO"; src: url("DejaVuSansMono.ttf"); }
    @font-face { font-family: "SC"; src: url("NotoSansCJK-Regular.ttc"); }
    @font-face { font-family: "SC"; font-weight: bold; src: url("NotoSansCJK-Bold.ttc"); }

    body {
      font-family: "LATIN", "SC", sans-serif;
      font-size: 8.05pt;
      line-height: 1.33;
      color: #1E293B;
      margin: 0;
    }
    .title-block {
      border-bottom: 1.8pt solid #1B365D;
      padding-bottom: 5pt;
      margin-bottom: 6pt;
      text-align: center;
    }
    .title-main {
      font-size: 13.8pt;
      font-weight: bold;
      color: #0F172A;
      line-height: 1.26;
      margin: 0 0 2.5pt 0;
    }
    .title-sub {
      font-size: 8.4pt;
      color: #475569;
      margin: 0;
    }
    .abstract-box {
      background-color: #F8FAFC;
      border-left: 3pt solid #1B365D;
      padding: 5pt 8pt;
      margin: 4.5pt 0 6.5pt 0;
      font-size: 8.0pt;
      line-height: 1.35;
    }
    h1 {
      font-size: 10.4pt;
      font-weight: bold;
      color: #1B365D;
      border-bottom: 0.75pt solid #CBD5E1;
      padding-bottom: 1.8pt;
      margin: 6pt 0 3.5pt 0;
      page-break-after: avoid;
    }
    h2 {
      font-size: 8.85pt;
      font-weight: bold;
      color: #0F766E;
      margin: 4pt 0 1.8pt 0;
      page-break-after: avoid;
    }
    p {
      margin: 0 0 3.2pt 0;
      text-align: left;
    }
    ul, ol {
      margin: 1.5pt 0 3.5pt 0;
      padding-left: 14pt;
    }
    li {
      margin-bottom: 1.2pt;
    }
    .eq {
      background-color: #F8FAFC;
      border: 0.55pt solid #CBD5E1;
      border-left: 2.5pt solid #0D9488;
      padding: 2.6pt 5pt;
      margin: 2.2pt 2pt 3.2pt 2pt;
      font-family: "MONO", "SC", monospace;
      font-size: 7.05pt;
      text-align: center;
      color: #0F172A;
    }
    .code-box {
      background-color: #F1F5F9;
      border: 0.5pt solid #CBD5E1;
      padding: 4.5pt 6.5pt;
      margin: 3.5pt 0 5pt 0;
      font-family: "MONO", "SC", monospace;
      font-size: 7.15pt;
      line-height: 1.34;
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
      margin: 3pt 0 4.5pt 0;
      font-size: 7.2pt;
      line-height: 1.24;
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
      padding: 1.7pt 2.8pt;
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
    .hl-teal {
      background-color: #F0FDFA;
      font-weight: bold;
    }
    .sec-row {
      background-color: #F8FAFC;
      font-weight: bold;
      color: #475569;
    }
    .cap-t {
      font-size: 7.8pt;
      font-weight: bold;
      color: #1E293B;
      margin: 4pt 0 1.8pt 0;
      page-break-after: avoid;
    }
    .fig-wrap {
      text-align: center;
      margin: 3pt 0 4.5pt 0;
      page-break-inside: avoid;
    }
    .fig-wrap img {
      max-width: 100%;
      height: auto;
    }
    .cap-f {
      font-size: 7.45pt;
      color: #334155;
      text-align: left;
      margin-top: 1.8pt;
      line-height: 1.28;
    }
    .refs {
      font-size: 7.05pt;
      line-height: 1.26;
      color: #334155;
    }
    .refs p {
      margin: 0 0 1.6pt 0;
      text-indent: -14pt;
      padding-left: 14pt;
    }
    code {
      font-family: "MONO", "SC", monospace;
      font-size: 7.5pt;
    }
    """

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{css}</style></head><body>

<div class="title-block">
  <div class="title-main">四流对称认知融合与全图四分区抗饱和判别：ISICDM 2026 乳腺超声结节检测与良恶性分类技术报告</div>
  <div class="title-sub">ISICDM 2026 挑战赛赛道二 · 严格赛前非医学开源预训练与数据集 A 零泄露五折固定末轮验证体系</div>
</div>

<div class="abstract-box">
  <b>摘要：</b>面向 ISICDM 2026 乳腺超声结节识别与良恶性分类挑战赛（官方百分制权重：<code>mAP@50:95</code> 占 75%、<code>mAP@50</code> 占 15%、恶性 <code>AP@50</code> 占 10%），本方案严格遵守赛前非医学开源预训练与仅基于官方数据集 A（637 张）建模的竞赛规范，重点攻克小样本多分辨率超声影像中的<b>极高 IoU 边界贴合</b>、<b>二阶段置信度过自信饱和</b>与<b>多设备跨中心泛化</b>三大科学难题。核心方法包括：（1）构建<b>三范式四流异构检测定位架构</b>，将局部无锚框 CNN（<code>YOLOv8m-640</code>）、全局可变形 Transformer（<code>RT-DETR-l-640</code>）与双独立随机种子细粒度分布精修检测器（<code>D-FINE-L</code>，原生 33-bin FDR 边缘分布）有机耦合，提出<b>四流对称流内认知方差加权投票</b>（每流独立估计视角内方差 τ²，避免双种子合池引发跨种子方差膨胀），叠加外层嵌套四边半收缩亚像素校准与全视角几何一致度 <code>√q24</code>；（2）设计<b>全图四解剖分区抗饱和二阶段判别双主干</b>（<code>ConvNeXt-S-v2 512</code> + 层级 <code>Swin-B-384</code>），在整幅超声特征图上同步池化瘤内、瘤周、后方声影与同深度健康参考四区表征，辅以标签平滑、平方根逆频样本加权与解剖流形 Mixup，将极端过自信饱和占比（<code>|logit|≥4.2</code>）由传统裁剪分支的 <code>72.1%–93.4%</code> 降至 <b><code>0.8%</code></b>（二阶段独立 <code>ROC-AUC=0.9769, LogLoss=0.1781</code>）；（3）融合三族检测概率与四分支二阶段概率，并以工作点安全贝叶斯尾部校准（<code>cmSafeDual β=0.75</code>）输出零次框误检的保序置信度。在隔离 11 组同源图像（625 个独立图像组）的数据集 A 五折固定末轮验证中，本文完整框架 <b><code>M6 (Ours)</code></b> 取得官方总分 <b><code>85.844</code></b>，较四类主流单阶段基线 <code>B1: YOLO11m (72.027)</code>、<code>B2: YOLOv8m (74.179)</code>、<code>B3: D-FINE-L (78.303)</code> 与 <code>B4: RT-DETR-l (78.741)</code> 提升 <b><code>+7.10</code> 至 <code>+13.82</code> 分</b>，较双范式解耦基线 <code>M1 (84.044)</code> 净增 <b><code>+1.800</code> 分</b>（625 组 5,000 次配对 Bootstrap <code>0/5,000</code> 反向，5/5 折、4/4 尺度分位、5/5 设备分辨率全胜；恶性 <code>AP@90</code> 达 <code>0.517</code>、<code>AP@95</code> 提升至 <b><code>4.39×</code></b>、恶性 <code>IoU≥0.95</code> 病例翻倍至 <code>39/138</code>）；严格单框单类 <code>1Cls</code> 同步突破至 <b><code>80.506</code></b>（较 <code>B4</code> <code>+6.75</code> 分，较 <code>M1</code> <code>+1.573, p=0.0196</code>）。
</div>

<h1>1. 问题建模与防泄露验证划分</h1>
<p>乳腺灰阶超声图像具有鲜明的声学物理方向性与多厂商成像异质性 [18–20]：良性纤维腺瘤多呈横径大于纵径、边界光整且伴后方回声增强，而恶性浸润性病变常表现为纵横比 &gt; 1、毛刺或分叶状边缘及后方声影衰减。官方数据集 A 包含 637 张临床图像（良性 499 例、恶性 138 例，恶性占比 21.7%），涵盖 9 种设备分辨率（以 <code>768×576</code> 占 59.2%、<code>1552×873</code> 占 14.8%、<code>1024×768</code> 占 12.9%、<code>1260×910</code> 占 6.4% 为主），其色彩查找表（LUT）、侧边标注叠字与深度标尺差异显著（图 1），且完整覆盖测试集 B（160 张）的全部 6 种图像分辨率。</p>
<p><b>防数据泄露与去选轮偏倚验证协议：</b>为消除小样本超声任务中常见的同源切面跨折泄露与验证集挑轮乐观偏倚，我们在建模前对 637 张图像执行像素精确哈希与感知哈希（pHash）联合聚类核查，检出 11 组（共 23 张）重复或高度同源切面图像，将其强制锁定于同一折内形成 <b>625 个独立图像组</b>，按类别与分辨率分层构建五折划分（<code>splits/splits_5fold.csv</code>）。全流程一阶段检测器均预先固定 80 轮并使用末轮或末轮 EMA 权重（<code>patience=0</code>），二阶段分类器均采用固定轮数 EMA 权重，彻底避免按验证集挑选 <code>best.pt</code> 的偏倚；所有模块取舍均由 <b>625 组 5,000 次分层配对 Bootstrap 95% CI</b> 与五折一致性检验严格把关。</p>

<div class="fig-wrap">
  <img src="fig1_clinical_dataset_gallery.png" style="width: 505pt;">
  <div class="cap-f"><b>图 1</b> 数据集 A 临床视觉多样性与声学表型图谱：上排展示 4 类主流超声厂商设备的全幅界面、深度标尺及灰阶/蓝调 LUT 异质性；下排展示典型良性椭圆形结节、恶性纵长伴后方声影肿块及极小（Q1）/ 极大（Q4）尺度病灶分布。</div>
</div>

<h1 class="pb">2. 核心方法：四流对称认知融合与全图四分区抗饱和框架</h1>
<p>针对官方评价体系中 <code>mAP@50:95</code> 占 75% 的极高定位权重，同时兼顾良恶性判别稳健性与跨设备泛化，我们提出图 2 所示的两阶段解耦框架，将超高阈值定位几何优化与解剖感知良恶性判别解耦为四大协同模块：</p>

<div class="fig-wrap">
  <img src="fig2_r6_architecture.png" style="width: 472pt;">
  <div class="cap-f"><b>图 2</b> 本文总体技术框架：一阶段耦合三范式四流异构检测器（<code>YOLOv8m + RT-DETR-l + 双独立种子 D-FINE-L</code>），通过四流对称流内认知方差投票与亚像素校准获得高精度边界框；二阶段结合局部双视角与全图四解剖分区抗饱和双主干（<code>ConvNeXt-S-v2 512 + Swin-B-384</code>）输出校准后验概率；最终经跨阶段概率融合与工作点安全尾部校准输出预测结果。</div>
</div>

<h2>2.1 物理保真增强与三范式四流异构检测器</h2>
<p>遵循超声数据增强受控研究 [17]，全部训练严格禁用垂直翻转（<code>flipud=0</code>）与 90° 旋转，仅采用水平翻转（<code>fliplr=0.5</code>）、小角度旋转（±10°）及轻度灰阶扰动，保持“表皮—病灶—后方声影”的声学拓扑完整。单模型对照实验（表 2）表明三类非医学开源检测范式具有高度互补性：</p>
<ul>
  <li><b>流 1（<code>YOLOv8m-640</code> [1]）与流 2（<code>RT-DETR-l-640</code> [3]）</b>：<code>YOLOv8m</code> 凭借 C2f 局部密集梯度流与分布焦点损失（DFL）对清晰包膜边缘响应敏锐；<code>RT-DETR-l</code> 依托 HGNetv2 + AIFI 全局自注意力与 6 层可变形查询解码消除锚框网格量化，单模型即在分类召回上领先（恶性 <code>AP@50 = 0.8584</code>），推理施加 <code>det_conf ≥ 0.025</code> 过滤均匀查询底噪。两流在 <code>640 × {{orig, fliplr}}</code> 上经双层核心框融合（<code>coreWBF</code> [9]：聚类 IoU=0.55、核心 IoU≥0.68 按 <code>s_loc²</code> 加权）建立稳定锚点候选集与基础定位分 <code>s_loc</code>。</li>
  <li><b>流 3 与流 4（双独立随机种子 <code>D-FINE-L</code> [4]）</b>：引入细粒度分布精修（FDR），对四条边界各预测 33 个离散分布桶以直接刻画模糊声影边界的不确定性。单模型对照中，<code>D-FINE-L</code> 的极高阈值定位能力远超其余范式（单视图恶性 <code>AP@95 = 0.094</code>，较 <code>RT-DETR-l</code> 高出 4 倍）。在两组完全独立的随机种子下分别训练 5 折 80 轮 EMA 模型形成流 3 与流 4：二者互补去相关，将单架构恶性漏检由 5 例降至 3 例、共同匹配队列分类 PR-AUC 由 <code>0.9103</code> 提升至 <b><code>0.9334</code>（+2.31%）</b>。</li>
</ul>

<h2>2.2 四流对称流内认知方差加权投票与亚像素校准</h2>
<p>受边界不确定性方差投票（KL-Loss / Variance Voting [5]）启发，我们在受控实验中揭示了两项关键几何机理：（1）若直接将 <code>D-FINE-L</code> 原生 FDR 偶然方差与缺乏该项的 <code>YOLOv8m / RT-DETR</code> 混合竞争，<code>D-FINE-L</code> 权重会被系统性压低至仅 <code>11.7%</code>；改为仅在 <code>D-FINE-L</code> 流内用 FDR 方差加权、跨流按对称认知方差竞争后，其权重恢复均衡并立即取得 5/5 折净增。（2）引入双种子 <code>D-FINE-L</code> 后，若将两个种子的 12 个视角合池计算方差，种子间的微小收敛中心偏移会人为推高流内方差 τ² 而同时降权两个可靠模型；拆分为 <b>4 条独立 6 视角流（<code>SepSeeds</code>）</b> 后，每条流仅度量自身 6 视角（<code>{{576,640,704}} × 翻转</code>）的均值 <code>μ_m,e</code> 与流内认知方差 <code>τ²_m,e</code>，按对称逆方差逐边融合，并叠加外层嵌套四边半收缩亚像素校准与去重 NMS（IoU=0.55）：</p>
<div class="eq">
  w_m,e = S_m / ( τ²_m,e + σ²_px ) ，&nbsp;&nbsp; b*_e = Σ_m ( w_m,e · μ_m,e ) / Σ_m w_m,e + 0.5 · Δ_edge_px / L_e
</div>
<p>其中 <code>S_m</code> 为流 <code>m</code> 内匹配视图定位分平方和，<code>σ²_px</code> 为单像素归一化方差下界；五折外层严格嵌套拟合的四边半收缩偏移量高度稳定（五折均值 <code>Δ = [+0.73, +0.16, +0.35, -0.07] px</code>，均不足 1 像素，表 2 亦同步报告不含该偏移的零参数版本 <code>85.521</code>）。最终在全 24 视角（测试集五折 120 视角）上计算无权重匹配重叠均值 <code>q24</code> 作为零训练几何质量代理（受 IoU-Net [10] 与 VarifocalNet [11] 启发），将全集 Top-1 均值 IoU 推升至 <b><code>0.9208</code></b>，恶性 <code>IoU≥0.95</code> 病例由双范式基线的 18 例翻倍至 <b><code>39/138 (28.3%, 2.17×)</code></b>。</p>

<h2>2.3 全图四解剖分区抗饱和二阶段判别与工作点安全尾部校准</h2>
<p>传统局部裁剪二阶段分支（3-ch <code>Tight</code> 与 4-ch <code>BoxMask</code> [14, 15]）虽能捕获瘤内微纹理与局部晕环，但在小样本下存在严重过自信饱和（<code>|logit|≥4.2</code> 分别达 <b><code>72.1%</code></b> 与 <b><code>93.4%</code></b>），易在跨设备域偏移下产生极端误判。为此我们提出<b>全图四解剖分区抗饱和双主干</b>：将原始全幅超声图像与显式框掩膜拼为 4 通道输入，分别送入卷积主干 <code>ConvNeXt-S-v2 (512)</code> [6] 与层级移位窗口主干 <code>Swin-B-384</code> [7]；在多尺度特征图上依据乳腺超声临床阅片解剖拓扑池化 <b>① 瘤内、② 瘤周、③ 后方声影区、④ 同深度健康对照参考区</b> 四区特征，拼接瘤内/声影相对健康参考区的差值特征与 3 维几何先验（对数纵横比、相对面积、归一化中心深度）；训练采用 <b>16 轮固定 EMA + 标签平滑 0.08 + 平方根逆频样本加权 + 解剖流形 Mixup [8]</b>。该设计将二阶段极端饱和比例压降至 <b><code>0.8%</code></b>，独立 <code>ROC-AUC</code> 达 <b><code>0.9769</code></b>、<code>LogLoss</code> 降至 <b><code>0.1781</code></b>。</p>
<p>在最终概率融合与置信度排序端，我们将三族检测连续概率 <code>p_det_tri</code>（<code>YOLOv8m</code>、<code>RT-DETR</code> 与双种子 <code>D-FINE</code> 1:1:1 等权）与全部四分支二阶段均值 <code>p_s2</code> 按 <code>0.60 : 0.40</code> 融合得 <code>p_f</code>，令主类 <code>c* = I(p_f ≥ 0.50)</code>，并施加带后验幂指数 <code>β=0.75</code> 的工作点安全贝叶斯尾部校准（<code>cmSafeDual</code>）：</p>
<div class="eq">
  c_prim = clip(s_loc·p_prim^0.75·√q24, 0, 1) ； c_sec = clip(0.48·s_loc·(1-p_prim)^0.75·√q24, 0, 0.249)
</div>
<p>因次优类得分严格封顶于 <code>0.249 &lt; 0.25 &lt; τ_BestF1</code>，在 <code>@0.25</code> 与 <code>@Best-F1</code> 工作点下<b>零次框误检</b>，同时为边界模糊的恶性结节保留平滑单调的 PR 尾部召回；且在严格仅输出单框单类（<code>1Cls</code>）口径下依然取得统计显著跃升（<code>80.506, p=0.0196</code>）。</p>

<h1 class="pb">3. 训练与推理设置</h1>
<p>全流程训练与验证在配备 NVIDIA RTX 3090 (24 GB) 的 Linux 环境下完成（PyTorch 2.8+cu128, Ultralytics 8.4.216, timm 1.0）。全部 8 个异构模型流（每流严格按 625 组五折划分独立训练 5 折）均预先锁死固定训练轮数，杜绝验证集早停挑轮偏倚，详细超参数、物理保真数据增强与测试时多视角设置汇总于表 1。</p>

<div class="keep">
<div class="cap-t">表 1 八个异构模型流的训练超参数、物理保真增强与推理配置总览（每流 5 折，全流程固定轮数零挑轮偏倚）</div>
<table>
  <thead>
    <tr><th>模型流与角色</th><th>主干架构与预训练起点</th><th>输入尺寸与通道</th><th>优化器与固定训练轮数</th><th>物理保真增强设置</th><th>推理 TTA 视角</th></tr>
  </thead>
  <tbody>
    <tr><td>Stage 1-流 1</td><td><code>YOLOv8m</code> (<code>yolov8m.pt</code>)</td><td><code>640×640</code> (RGB)</td><td>AdamW, lr0=1e-3, bs=16, <b>固定 80 ep last</b></td><td>禁垂直翻转, rot±10°, mosaic=0.5 (末15轮关)</td><td><code>{{576,640,704}}</code>×翻转 = 6 视角</td></tr>
    <tr><td>Stage 1-流 2</td><td><code>RT-DETR-l</code> (<code>rtdetr-l.pt</code>)</td><td><code>640×640</code> (RGB)</td><td>AdamW, lr0=1e-4, bs=12, <b>固定 80 ep last</b></td><td>禁垂直翻转, rot±10°, mosaic=0.3 (末15轮关)</td><td><code>{{576,640,704}}</code>×翻转 (≥0.025)</td></tr>
    <tr class="hl"><td>Stage 1-流 3</td><td><code>D-FINE-L</code>（独立种子 1）</td><td><code>640×640</code> (RGB)</td><td>AdamW 2.5e-5/2e-4, bs=12, <b>固定 80 ep EMA</b></td><td>5 轮预热+余弦退火, 禁垂直翻转, 原生 FDR</td><td><code>{{576,640,704}}</code>×翻转 + FDR 方差</td></tr>
    <tr class="hl"><td>Stage 1-流 4</td><td><code>D-FINE-L</code>（独立种子 2）</td><td><code>640×640</code> (RGB)</td><td>AdamW 2.5e-5/2e-4, bs=12, <b>固定 80 ep EMA</b></td><td>独立随机初始化与洗牌, 禁垂直翻转, 原生 FDR</td><td><code>{{576,640,704}}</code>×翻转 + FDR 方差</td></tr>
    <tr><td>Stage 2-分支 1</td><td><code>ConvNeXt-S</code> Tight</td><td><code>384×384</code> (3-ch)</td><td>AdamW 5e-5/5e-4, bs=16, <b>固定 25 ep EMA</b></td><td>等比 Letterbox 紧框, ±8% 框抖动, 水平翻转</td><td>原向 + 水平翻转 TTA (×2)</td></tr>
    <tr><td>Stage 2-分支 2</td><td><code>ConvNeXt-S</code> BoxMask</td><td><code>384×384</code> (4-ch)</td><td>AdamW, bs=16, <b>固定 30 ep EMA</b></td><td>非对称扩展 [0.45,0.45,0.45,0.60] + 掩膜通道</td><td>原向 + 水平翻转 TTA (×2)</td></tr>
    <tr class="hl-teal"><td>Stage 2-分支 3</td><td><code>ConvNeXt-S-v2</code> 四分区</td><td><code>512×512</code> (4-ch)</td><td>AdamW 3e-5/3e-4, bs=12, <b>固定 16 ep EMA</b></td><td>全图四解剖池化, LS=0.08, 逆频加权, 流形Mixup</td><td>原向 + 水平翻转 TTA (×2)</td></tr>
    <tr class="hl-teal"><td>Stage 2-分支 4</td><td><code>Swin-B-384</code> 四分区</td><td><code>384×384</code> (4-ch)</td><td>AdamW 分层 lr/3e-4, bs=12, <b>固定 16 ep EMA</b></td><td>层级移位窗口全图四区, LS=0.08, 流形Mixup</td><td>原向 + 水平翻转 TTA (×2)</td></tr>
  </tbody>
</table>
</div>
<p><b>测试集推理集成策略：</b>对数据集 A 执行折外（OOF）验证时，每张验证图严格仅使用未见过该图的对应折模型（4 条检测流 × 6 视角 = 24 检测视角 + 4 个二阶段模型 × 2 翻转）；对测试集 B 进行推理时，联合全部 5 折模型（120 检测视角 + 20 个二阶段模型 × 2 翻转）以充分抑制小样本方差。全部推理代码显式配置 <code>pretrained=False</code> 且内嵌轻量 <code>D-FINE</code> 推理源码，支持纯离线一键运行。</p>

<h1>4. 数据集 A 五折验证结果：主流单模型基线与逐模块消融</h1>
<p>表 2 在完全相同的数据集 A 五折固定末轮 OOF 划分（N=637, 625 独立图像组）上，以清晰编号系统对比了 4 类主流单阶段开源检测器基线（<code>B1</code>–<code>B4</code>，依次为 <code>YOLO11m</code> [2]、<code>YOLOv8m</code> [1]、<code>D-FINE-L</code> [4]、<code>RT-DETR-l</code> [3]）与本文框架的 6 级逐模块累加消融（<code>M1</code>–<code>M6</code>），同时报告官方 Ultralytics 百分制总分、MS COCO 101 点插值总分 [21] 与严格单框单类（<code>1Cls</code>）成绩。</p>

<div class="keep">
<div class="cap-t">表 2 数据集 A 五折固定末轮 OOF 对比实验：单阶段基线（B1–B4）与本文逐模块消融（M1–M6，N=637）</div>
<table>
  <thead>
    <tr><th>编号与对比方法（固定末轮 5 折 OOF）</th><th>官方总分<br>(Ultralytics)</th><th>COCO 总分<br>(101-pt)</th><th><code>mAP@50:95</code><br>(75分)</th><th><code>mAP@50</code><br>(15分)</th><th>恶性<code>AP@50</code><br>(10分)</th><th>恶性 <code>AP@90</code> /<br><code>AP@95</code></th><th>严格单框<br><b><code>1Cls</code></b></th><th>Best-F1<br>Macro P / R</th></tr>
  </thead>
  <tbody>
    <tr class="sec-row"><td colspan="9">一、主流单阶段检测器基线对照（B1–B4：单模型、640 单视图、固定 80 轮末轮 / EMA）</td></tr>
    <tr><td><b><code>B1</code></b>：<code>YOLO11m-640</code>（单阶段基线）</td><td><code>72.027</code></td><td><code>71.769</code></td><td><code>0.6794</code></td><td><code>0.8724</code></td><td><code>0.7986</code></td><td><code>0.172 / 0.013</code></td><td><code>69.430</code></td><td><code>0.836 / 0.913</code></td></tr>
    <tr><td><b><code>B2</code></b>：<code>YOLOv8m-640</code>（无锚框 CNN 基线）</td><td><code>74.179</code></td><td><code>74.059</code></td><td><code>0.7065</code></td><td><code>0.8747</code></td><td><code>0.8072</code></td><td><code>0.264 / 0.011</code></td><td><code>72.272</code></td><td><code>0.871 / 0.912</code></td></tr>
    <tr><td><b><code>B3</code></b>：<code>D-FINE-L-640</code>（33-bin FDR 基线，单种子）</td><td><code>78.303</code></td><td><code>78.158</code></td><td><code>0.7538</code></td><td><code>0.8994</code></td><td><code>0.8279</code></td><td><code>0.400 / 0.094</code></td><td><code>72.494</code></td><td><code>0.890 / 0.869</code></td></tr>
    <tr><td><b><code>B4</code></b>：<code>RT-DETR-l-640</code>（可变形 DETR 基线）</td><td><code>78.741</code></td><td><code>78.678</code></td><td><code>0.7525</code></td><td><code>0.9149</code></td><td><code>0.8584</code></td><td><code>0.340 / 0.023</code></td><td><code>73.752</code></td><td><code>0.886 / 0.902</code></td></tr>
    <tr class="sec-row"><td colspan="9">二、本文两阶段解耦框架逐模块累加消融（M1–M6：同划分、同评测口径）</td></tr>
    <tr><td><b><code>M1</code></b>：双范式解耦基线（<code>B2+B4</code>+局部双支+<code>√q</code>）</td><td><code>84.044</code></td><td><code>83.814</code></td><td><code>0.8024</code></td><td><code>0.9637</code></td><td><code>0.9408</code></td><td><code>0.398 / 0.022</code></td><td><code>78.933</code></td><td><code>0.941 / 0.914</code></td></tr>
    <tr><td><b><code>M2</code></b>：<code>M1 + B3</code> 三范式解耦融合 &amp; <code>β=0.75</code></td><td><code>84.817</code></td><td><code>84.614</code></td><td><code>0.8120</code></td><td><code>0.9647</code></td><td><code>0.9445</code></td><td><code>0.453 / 0.063</code></td><td><code>78.962</code></td><td><code>0.944 / 0.906</code></td></tr>
    <tr><td><b><code>M3</code></b>：<code>M2 +</code> 对称流内认知方差投票（零参数）</td><td><code>85.043</code></td><td><code>84.836</code></td><td><code>0.8151</code></td><td><code>0.9647</code></td><td><code>0.9440</code></td><td><code>0.477 / 0.062</code></td><td><code>79.079</code></td><td><code>0.944 / 0.906</code></td></tr>
    <tr><td><b><code>M4</code></b>：<code>M3 +</code> 嵌套四边半收缩亚像素校准</td><td><code>85.433</code></td><td><code>85.221</code></td><td><code>0.8203</code></td><td><code>0.9647</code></td><td><code>0.9442</code></td><td><code>0.500 / 0.066</code></td><td><code>79.692</code></td><td><code>0.944 / 0.909</code></td></tr>
    <tr><td><b><code>M5</code></b>：<code>M4 +</code> 全图四解剖分区抗饱和二阶段</td><td><code>85.464</code></td><td><code>85.247</code></td><td><code>0.8207</code></td><td><code>0.9651</code></td><td><code>0.9438</code></td><td><code>0.498 / 0.066</code></td><td><code>79.968</code></td><td><code>0.934 / 0.909</code></td></tr>
    <tr><td><b><code>M6-0</code></b>：四流独立分流零参数版（不含四边标定）</td><td><code>85.521</code></td><td><code>85.319</code></td><td><code>0.8214</code></td><td><code>0.9651</code></td><td><code>0.9437</code></td><td><code>0.498 / 0.096</code></td><td><code>79.879</code></td><td><code>0.934 / 0.914</code></td></tr>
    <tr class="hl"><td><b><code>M6 (Ours)</code>：完整框架（<code>M5</code>+双种子四流+<code>q24</code>）</b></td><td><b><code>85.844</code></b></td><td><b><code>85.635</code></b></td><td><b><code>0.8257</code></b></td><td><b><code>0.9651</code></b></td><td><b><code>0.9438</code></b></td><td><b><code>0.517 / 0.097</code></b></td><td><b><code>80.506</code></b></td><td><b><code>0.935 / 0.916</code></b></td></tr>
  </tbody>
</table>
</div>

<p><b>核心定量结论与统计显著性：</b>（1）单模型基线 <code>B1</code>–<code>B4</code> 清晰揭示了三类范式的互补价值：<code>B4 (RT-DETR-l)</code> 全局分类与召回最强（<code>78.741</code>，恶性 <code>AP@50 = 0.8584</code>），而 <code>B3 (D-FINE-L)</code> 凭借 33-bin FDR 在极高阈值定位上一骑绝尘（恶性 <code>AP@95 = 0.094</code>，达 <code>B4</code> 的 4 倍与 <code>B1/B2</code> 的 7–8 倍），但单独分类较弱（恶性 <code>AP@50 = 0.8279</code>）。（2）本文完整框架 <b><code>M6 (Ours)</code></b> 取得 <b><code>85.844</code></b>，较 <code>B1</code> 提升 <b><code>+13.817</code> 分</b>、较最强单模型 <code>B4</code> 提升 <b><code>+7.103</code> 分</b>、较双范式解耦基线 <code>M1</code> 净增 <b><code>+1.800</code> 分</b>（625 组 5,000 次配对 Bootstrap 95% CI <code>[+1.107, +2.637]</code>，反向抽样 <code>0/5,000</code>，5/5 折全胜）；在严苛的单框单类 <code>1Cls</code> 口径下达 <b><code>80.506</code></b>（较 <code>B4</code> <code>+6.754</code> 分、较 <code>M1</code> <code>+1.573, p = 0.0196</code>）。</p>

<div class="fig-wrap pb">
  <img src="fig3_r0_to_r6_progression.png" style="width: 482pt;">
  <div class="cap-f"><b>图 3</b> (a) 主流单阶段检测器基线（<code>B1</code>–<code>B4</code>）与本文框架逐模块消融（<code>M1</code>–<code>M6</code>），<code>M6</code> 较最强单模型 <code>B4</code> 净增 +7.10 分，严格单框 <code>1Cls</code> 同步跃升至 80.51 分；(b) IoU 0.50–0.95 逐阈值总体 mAP 与恶性 AP 曲线，直观展现 <code>M6</code> 相对 <code>M1</code> 在极高阈值恶性 <code>AP@90 (+11.9 个百分点)</code> 与 <code>AP@95 (4.39×)</code> 的核心突破。</div>
</div>

<h1>5. 深度结果分析：正负向消融、抗饱和机理与临床病例剖析</h1>

<h2>5.1 文献驱动的正/负向受控消融与四流分流机理</h2>
<p>为避免盲目堆砌无效模块，我们针对文献中具有代表性的定位与分类方法在相同 625 组五折划分上开展了严格受控单变量消融（表 3 与图 4），将 6 项在乳腺超声小样本上失效或退化的对照假设编号为 <code>N1</code>–<code>N6</code> 并果断舍弃，同时验证了 <code>M6</code> 四流独立分流相比双种子合池融合的机理优势：</p>

<div class="cap-t">表 3 关键正/负向受控消融（N1–N6 舍弃项与 M2–M6 采纳项）的 625 组配对 Bootstrap 检验汇总</div>
<table>
  <thead>
    <tr><th>编号与消融实验（来源文献）</th><th>受控对照</th><th>ΔCOCO</th><th>配对 95% CI</th><th>取舍结论与超声物理/统计机理剖析</th></tr>
  </thead>
  <tbody>
    <tr><td><b><code>N1</code></b>：二级 ROI 框回归精修（Chen 2023 [12]）</td><td>跨范式基线</td><td><code>-1.279</code></td><td><code>[-2.009, -0.583]</code></td><td>❌ <b>舍弃</b>：初框中位 IoU 已超 0.92，小样本合成抖动回归显著放大边界方差（0/5 折）</td></tr>
    <tr><td><b><code>N2</code></b>：合成抖动学习 <code>IoU-Net</code>（Jiang 2018 [10]）</td><td>跨范式基线</td><td><code>-0.365</code></td><td><code>[-0.623, -0.130]</code></td><td>❌ <b>舍弃</b>：合成扰动无法模拟声影模糊（秩相关 ρ=0.108 远逊零训练几何共识 ρ=0.534）</td></tr>
    <tr><td><b><code>N3</code></b>：边界不确定性嵌套元分类器</td><td><code>M1</code></td><td><code>-0.503</code></td><td><code>[-0.899, -0.029]</code></td><td>❌ <b>舍弃</b>：N≈510 训练集上学习多特征元逻辑回归显著过拟合，反致尾部排序退化</td></tr>
    <tr><td><b><code>N4</code></b>：小结节局部放大裁剪（Q1 替换）</td><td><code>M2</code></td><td><code>-0.273</code></td><td><code>[-0.686, +0.127]</code></td><td>❌ <b>舍弃</b>：局部放大丢失皮下—腺体—胸壁深度参照且引发散斑空间频率偏移</td></tr>
    <tr><td><b><code>N5</code></b>：图像梯度边缘框优选（Daoud 2022 [13]）</td><td><code>M2</code></td><td><code>+0.257</code></td><td><code>[-0.144, +0.624]</code></td><td>❌ <b>舍弃</b>：声影边界与库珀韧带强梯度误导选框（框内秩相关 ρ=-0.004，CI 跨零）</td></tr>
    <tr><td><b><code>N6</code></b>：纯 ViT <code>EVA-02-Base-448</code> 替换二阶段</td><td><code>M4</code></td><td><code>-0.956</code></td><td><code>[-1.682, -0.128]</code></td><td>❌ <b>舍弃</b>：缺乏局部归纳偏置导致小样本欠收敛（独立 AUC 0.9465 逊于层级 Swin 0.9719）</td></tr>
    <tr class="hl"><td><b><code>M2</code></b>：引入 <code>D-FINE-L</code> 第三范式 + <code>β=0.75</code> [4]</td><td><code>M1</code></td><td><code>+0.803</code></td><td><code>[+0.352, +1.277]</code></td><td>✅ <b>采纳</b>：33-bin FDR 边缘分布直击模糊声影，5/5 折、4/4 尺度分位全胜</td></tr>
    <tr class="hl"><td><b><code>M3→M4</code></b>：对称认知投票 + 四边半收缩 [5]</td><td><code>M2</code></td><td><code>+0.604</code></td><td><code>[+0.297, +0.914]</code></td><td>✅ <b>采纳</b>：解除 <code>D-FINE</code> 权重压制（11.7%→42%）并校正系统性亚像素偏置（5/5 折）</td></tr>
    <tr class="hl"><td><b><code>M6-0</code></b>：四流独立分流零参数版（无四边标定）</td><td><code>M3</code></td><td><code>+0.483</code></td><td><code>[+0.033, +1.073]</code></td><td>✅ <b>采纳</b>：零拟合参数下仍统计学显著胜出，排除后处理过拟合疑虑</td></tr>
    <tr class="hl-teal"><td><b><code>M6 (Ours)</code>：完整四流分流（<code>SepSeeds</code>+<code>q24</code>）</b></td><td><b><code>M1</code></b></td><td><b><code>+1.822</code></b></td><td><b><code>[+1.136, +2.690]</code></b></td><td>✅ <b>采纳</b>：较双种子合池融合（85.538）高 <code>+0.31</code> 分，恶性 <code>IoU≥0.95</code> 达 <code>39/138 (2.17×)</code></td></tr>
  </tbody>
</table>

<div class="fig-wrap">
  <img src="fig4_r6_controlled_ablations.png" style="width: 482pt;">
  <div class="cap-f"><b>图 4</b> (a) 文献驱动正/负向受控消融（<code>N1</code>–<code>N6</code> 舍弃项与 <code>M2</code>–<code>M6</code> 采纳项）的 625 组配对 Bootstrap 95% CI 森林图；(b) 从 <code>M1</code> 到 <code>M6</code> 的超高阈值定位（<code>IoU≥0.95</code>）演进与 <code>M6</code> 四流独立分流相对双种子合池融合的机理优势。</div>
</div>

<h2 class="pb">5.2 全图四解剖分区抗饱和机理分析</h2>
<p>为剖析全图四解剖分区双主干的增益本质，我们在固定同框匹配队列（637 例，含 138 例恶性）上逐分支评估了区分度、对数损失与极端饱和占比（图 5）。结果表明：传统局部裁剪分支（<code>Tight</code> 与 <code>BoxMask</code>）虽具备 <code>0.963–0.967</code> 的 AUC，但因缺乏全局解剖参照与正则抑制，分别有 <code>72.1%</code> 与 <code>93.4%</code> 的预测落入 <code>|logit|≥4.2</code> 极值区（概率严重堆叠在 0 与 1 两端，<code>BoxMask LogLoss=0.4237</code>）。引入整图四解剖分区特征与抗饱和正则后，卷积主干 <code>ConvNeXt-S-v2</code> 与层级移位窗口 <code>Swin-B-384</code> 形成显著的“细粒度局部纹理 + 长程空间结构”互补，双主干融合将极端饱和压降至 <b><code>0.8%</code></b>、<code>LogLoss</code> 降至 <b><code>0.1781</code></b>、独立 <code>ROC-AUC</code> 创下 <b><code>0.9769</code></b>，直接驱动严格单框 <code>1Cls</code> 从 <code>78.933</code> 跃升至 <b><code>80.506</code></b>。</p>

<div class="fig-wrap">
  <img src="fig5_stage2_anat4zone_calibration.png" style="width: 512pt;">
  <div class="cap-f"><b>图 5</b> 二阶段抗饱和与概率校准实证：(a) 各二阶段分支极端饱和占比（柱状）与独立 ROC-AUC（折线）双轴对比；(b) 全集 637 例 Top-1 折外预测的恶性概率对数频数分布，直观呈现全图四分区双主干对 0/1 极端尖峰的抑制效果。</div>
</div>

<h2>5.3 PR 曲线、Best-F1 混淆矩阵与跨设备分辨率泛化评估</h2>
<p>图 6 展示了本文完整框架 <code>M6 (Ours)</code> 在数据集 A 五折 OOF 上的多维性能评估：（1）良性 <code>AP@50 = 0.9864</code>、恶性 <code>AP@50 = 0.9438</code>、两类均值 <code>mAP@50 = 0.9651</code>；按 Ultralytics 平滑 F1 最优工作点（阈值 <code>τ=0.372</code>）报告宏平均精确率/召回率达 <b><code>0.935 / 0.916</code></b>，对应阈值混淆矩阵检出 <code>119 / 138</code> 例恶性（召回率 <b><code>86.2%</code></b>），且<b>恶性背景误检为 0 例</b>、次优类误报为 0 例。（2）逐折官方总分为 Fold 0: <code>87.11</code>、Fold 1: <code>85.36</code>、Fold 2: <code>88.49</code>、Fold 3: <code>83.49</code>、Fold 4: <code>87.04</code>，<b>5/5 折全面领先 <code>M1</code> 与 <code>M5</code></b>。（3）数据集 A 全亚组分析显示：病灶面积四分位（<code>Q1–Q4</code>）较 <code>M1</code> 净增 <b><code>+1.70 / +0.83 / +2.41 / +1.88</code></b>（4/4 全正）；数据集 A 全部 9 种分辨率合并为 5 个分析桶（已涵盖测试集 B 的全部 6 种分辨率）较 <code>M1</code> 分别净增 <b><code>+1.40 / +4.81 / +3.07 / +1.78 / +1.71</code></b>（5/5 全正），图 6(c) 展示了数据集 A 样本量前 6 位分辨率的定位精度（均值 IoU 均 ≥ <b><code>0.92</code></b>，<code>IoU≥0.90</code> 占比 <code>68%–91%</code>）。</p>

<div class="fig-wrap">
  <img src="fig6_pr_cm_subgroup_r6.png" style="width: 520pt;">
  <div class="cap-f"><b>图 6</b> <code>M6 (Ours)</code> 数据集 A 五折 OOF 多维性能评估：(a) 折外 PR 曲线（<code>Ben AP@50=0.9864, Mal AP@50=0.9438</code>）；(b) Best-F1 混淆矩阵（恶性召回 86.2%，恶性背景误检=0）；(c) 数据集 A 样本量前 6 位分辨率的定位精度双柱图及较 <code>M1</code> 分差标牌（均值 IoU≥0.92，全正增益）。</div>
</div>

<h2 class="pb">5.4 典型临床病例对比与失败案例剖析</h2>
<p>图 7 以全幅多厂商真实超声影像呈现了 <code>M6 (Ours)</code> 相对 <code>M1</code> 双范式基线的核心临床改进与剩余典型失败案例：上排第 1 例（<code>1552×873</code> 深部伴声影恶性肿块）原被 <code>M1</code> 误判为良性，引入全图四解剖分区双主干结合后方声影与同深度健康对照后被 <code>M6</code> 成功纠错救回为恶性（<code>IoU 0.96 → 0.97</code>）；上排第 2–4 例展示了长条不规则恶性与模糊包膜良性结节的显著边界提准（<code>IoU 0.59 → 0.89</code>、<code>0.74 → 0.94</code>、<code>0.76 → 0.94</code>）。下排坦诚剖析了当前系统的剩余失败案例：前 3 例均为定位高度精准（<code>IoU = 0.96–0.97</code>）但单张静态二维灰阶切面呈现光整椭圆形、无明显声影“类良性声学表型”的恶性难例，主判类别仍偏向良性（<code>cmSafeDual</code> 为其保留了 <code>0.05–0.11</code> 的连续恶性尾部提示）；第 4 例为全集 138 例恶性中的唯一 Top-1 定位漏定（浅表低回声病灶排序低于深部低回声伪影区）。这些失败案例客观反映了静态二维灰阶切面的物理信息边界，临床进一步突破需结合弹性成像、多普勒血流或多切面动态扫查 [16, 19, 20]。</p>

<div class="fig-wrap">
  <img src="fig7_clinical_r5ab_vs_e5a_cases.png" style="width: 505pt;">
  <div class="cap-f"><b>图 7</b> 真实临床全幅超声病例剖析：上排为 <code>M6 (Ours)</code> 相对 <code>M1</code> 基线实现恶性纠错救回（第 1 例）与大幅边界提准（第 2–4 例）的代表病例；下排为 3 例超高 IoU 类良性形态恶性难例（标注主判分与尾部恶性分）及唯一恶性 Top-1 漏定案例。</div>
</div>

<h1>6. 预训练合规说明与可复现性指南</h1>
<h2>6.1 赛前非医学开源预训练权重合规登记</h2>
<p>本方案严格仅在官方数据集 A（637 张）上进行模型训练与五折交叉验证，<b>不使用任何外部医学或非医学训练数据，亦不对测试集 B 进行任何人工标注或修正</b>。全部 5 项初始预训练权重均公开发布于比赛启动日（2026-10-10）之前且 100% 源自通用自然场景图像数据集，来源、协议与 SHA-256 校验值见表 4（完整微调权重校验清单随代码附于 <code>weights/weights_manifest.json</code> 与 <code>docs/checkpoints_compliance.md</code>）。</p>

<div class="cap-t">表 4 全部初始预训练权重合规来源与 SHA-256 校验登记（均早于 2026-10-10 且严格非医学）</div>
<table>
  <thead>
    <tr><th>阶段与角色</th><th>开源预训练权重</th><th>发布日期</th><th>非医学预训练数据源</th><th>协议 / 条款</th><th>SHA-256（前 16 位）</th></tr>
  </thead>
  <tbody>
    <tr><td>Stage 1-流 1</td><td><code>yolov8m.pt</code> (Ultralytics <code>v8.3.0</code>)</td><td>2024-09-29</td><td>MS COCO 2017（自然检测）</td><td>AGPL-3.0</td><td><code>5d4a90cdc7a21786...</code></td></tr>
    <tr><td>Stage 1-流 2</td><td><code>rtdetr-l.pt</code> (Ultralytics <code>v8.3.0</code>)</td><td>2024-09-29</td><td>MS COCO 2017（自然检测）</td><td>Apache-2.0 / AGPL</td><td><code>6de60b10d4bc566f...</code></td></tr>
    <tr><td>Stage 1-流 3/4</td><td><code>dfine_l_obj2coco_e25.pth</code> (<code>v1.0</code>)</td><td>2024-10-30</td><td>Objects365 → COCO（自然）</td><td>代码 Apache-2.0（注）</td><td><code>c913aef6dc89c327...</code></td></tr>
    <tr><td>Stage 2-分支 1/2/3</td><td><code>convnext_small.fb_in22k</code><br><code>_ft_in1k_384</code></td><td>2022-12-13</td><td>ImageNet-22K → 1K（自然）</td><td>Apache-2.0</td><td><code>17e4aa3c6ba437a7...</code></td></tr>
    <tr><td>Stage 2-分支 4</td><td><code>swin_base_patch4_window12_384</code><br><code>.ms_in22k_ft_in1k</code></td><td>2023-03-18</td><td>ImageNet-22K → 1K（自然）</td><td>MIT</td><td><code>7ff88869f8609f09...</code></td></tr>
  </tbody>
</table>
<p style="font-size: 7.4pt; color: #475569; margin-top: -2pt;">注：<code>D-FINE</code> 源码采用 Apache-2.0 许可，其官方 Objects365→COCO 权重同时遵循上游 README 载明的 Objects365 数据集学术使用条款，不含任何医学预训练数据。</p>

<h2 class="pb">6.2 测试集 B 预测结果统计与离线可复现运行说明</h2>
<p>模型参数冻结后，在测试集 B 全部 160 张图像（<code>001.Jpg</code>–<code>160.Jpg</code>）上完成一次性全自动推理并生成 <code>predictions.csv</code>（SHA-256 前 16 位 <code>{tb_sha}...</code>）：覆盖全部 <b><code>{tb_sum['images_with_pred_all']}/160</code></b> 张图像（零缺失、零未知编号、零重复行、零越界/NaN 坐标，<code>@conf≥0.25</code> 空检出率为 0）；共输出 <code>{tb_sum['total_rows_exported']}</code> 条候选预测（<code>@conf≥0.25</code> 共 <code>{tb_sum['boxes_at_025']}</code> 框，均 <code>1.01</code> 框/图）；Top-1 类别分布为良性 <b><code>{tb_sum['top1_benign']}</code></b> 例、恶性 <b><code>{tb_sum['top1_malignant']}</code></b> 例（恶性占比 <b><code>{mal_pct_b:.2f}%</code></b>，与数据集 A 先验 21.7% 高度吻合），在测试集 B 上 <code>M6</code> 与 <code>M1</code> 预测结果的 Top-1 类别一致率为 <b><code>{testb_sanity['top1_class_agreement_vs_r5ab']}</code></b>、预测框中位 IoU 一致度达 <b><code>{testb_sanity['top1_bbox_median_iou_vs_r5ab']:.4f}</code></b>。在相同推理脚本下以 FP16 导出权重复现数据集 A 全量 637 图五折 OOF，评测总分为 <code>{rp_ult:.3f}</code>（与全精度实验仅差 <code>{rp_diff:.4f}</code> 分，精度几乎无损）。</p>

<p><b>离线一键复现命令（完整依赖与运行注释详见随附 <code>README.md</code> 及 <code>src/infer_testB.py</code>）：</b></p>
<div class="code-box"># 1. 安装运行环境（Python 3.10+, PyTorch 2.4+ CUDA, ultralytics==8.4.216, timm, safetensors, opencv-python, numpy, scipy, PyYAML）
pip install -r requirements.txt

# 2. 离线一键复现测试集 B 预测结果 predictions.csv（支持 HF_HUB_OFFLINE=1 纯断网运行）
HF_HUB_OFFLINE=1 python src/infer_testB.py --test-dir /path/to/datasetB/images \\
    --out-dir ./reproduced_testB --weights-root ./weights --mode primary --device cuda:0 --save-vis

# 3. 离线复现数据集 A 637 张图像五折折外（OOF）验证（--no-bias-calib 切零参数版；--mode primary_1cls 输出单框 1Cls）
HF_HUB_OFFLINE=1 python src/infer_testB.py --test-dir /path/to/datasetA_train/images \\
    --out-dir ./oof_reproduce --weights-root ./weights --fold-map-csv splits/splits_5fold.csv --mode primary</div>

<h1>参考文献</h1>
<div class="refs">
  <p>[1] Jocher G, Chaurasia A, Qiu J. Ultralytics YOLOv8 (v8.3.0)[CP/OL]. GitHub, 2023. https://github.com/ultralytics/ultralytics.</p>
  <p>[2] Jocher G, Qiu J. Ultralytics YOLO11 (v8.3.0)[CP/OL]. GitHub, 2024. https://github.com/ultralytics/ultralytics.</p>
  <p>[3] Zhao Y, Lv W, Xu S, et al. DETRs Beat YOLOs on Real-Time Object Detection[C]//<i>IEEE/CVF CVPR</i>, 2024: 16965–16974. DOI: 10.1109/CVPR52733.2024.01605.</p>
  <p>[4] Peng Y, Li H, Wu P, et al. D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement[C]//<i>ICLR</i>, 2025. arXiv:2410.13842.</p>
  <p>[5] He Y, Zhu C, Wang J, et al. Bounding Box Regression With Uncertainty for Accurate Object Detection[C]//<i>IEEE/CVF CVPR</i>, 2019: 2888–2897. DOI: 10.1109/CVPR.2019.00300.</p>
  <p>[6] Liu Z, Mao H, Wu C Y, et al. A ConvNet for the 2020s[C]//<i>IEEE/CVF CVPR</i>, 2022: 11966–11976. DOI: 10.1109/CVPR52688.2022.01167.</p>
  <p>[7] Liu Z, Lin Y, Cao Y, et al. Swin Transformer: Hierarchical Vision Transformer using Shifted Windows[C]//<i>IEEE/CVF ICCV</i>, 2021: 9992–10002. DOI: 10.1109/ICCV48922.2021.00986.</p>
  <p>[8] Verma V, Lamb A, Beckham C, et al. Manifold Mixup: Better Representations by Interpolating Hidden States[C]//<i>ICML</i>, 2019, 97: 6438–6447.</p>
  <p>[9] Solovyev R, Wang W, Gabruseva T. Weighted boxes fusion: Ensembling boxes from different object detection models[J]. <i>Image and Vision Computing</i>, 2021, 107: 104117.</p>
  <p>[10] Jiang B, Luo R, Mao J, et al. Acquisition of Localization Confidence for Accurate Object Detection[C]//<i>ECCV</i>, 2018, 11218: 816–832.</p>
  <p>[11] Zhang H, Wang Y, Dayoub F, et al. VarifocalNet: An IoU-aware Dense Object Detector[C]//<i>IEEE/CVF CVPR</i>, 2021: 8510–8519.</p>
  <p>[12] Chen Y, Chen Q, Sun P, et al. Enhancing Your Trained DETRs with Box Refinement[EB/OL]. arXiv:2307.11828, 2023.</p>
  <p>[13] Daoud M I, Al-Ali A, Alazrai R, et al. An Edge-Based Selection Method for Improving Regions-of-Interest Localizations Obtained Using Multiple Deep Learning Object-Detection Models in Breast Ultrasound Images[J]. <i>Sensors</i>, 2022, 22(18): 6721.</p>
  <p>[14] Fan Z, Gong P, Tang S, et al. Joint localization and classification of breast masses on ultrasound images using an auxiliary attention-based framework[J]. <i>Medical Image Analysis</i>, 2023, 90: 102960.</p>
  <p>[15] Cui W, Peng Y, Yuan G, et al. FMRNet: A fused network of multiple tumoral regions for breast tumor classification with ultrasound images[J]. <i>Medical Physics</i>, 2022, 49(1): 144–157.</p>
  <p>[16] Wang H, Hu Y, Lu Y, et al. The uncertainty of boundary can improve the classification accuracy of BI-RADS 4A ultrasound image[J]. <i>Medical Physics</i>, 2022, 49(5): 3314–3324.</p>
  <p>[17] Tupper A, Gagné C. Revisiting Data Augmentation for Ultrasound Images[J]. <i>Transactions on Machine Learning Research</i>, 2025.</p>
  <p>[18] Vállez N, Mateos-Aparicio-Ruiz I, Rienda M Á, et al. Comparative analysis of deep learning methods for breast ultrasound lesion detection and classification[J]. <i>Physica Medica</i>, 2025, 134: 104993.</p>
  <p>[19] Stavros A T, Thickman D, Rapp C L, et al. Solid breast nodules: use of sonography to distinguish between benign and malignant lesions[J]. <i>Radiology</i>, 1995, 196(1): 123–134.</p>
  <p>[20] Mendelson E B, Böhm-Vélez M, Berg W A, et al. ACR BI-RADS Ultrasound[M]//<i>ACR BI-RADS Atlas</i>, 5th ed. Reston, VA: American College of Radiology, 2013.</p>
  <p>[21] Lin T Y, Maire M, Belongie S, et al. Microsoft COCO: Common Objects in Context[C]//<i>ECCV</i>, 2014, 8693: 740–755.</p>
</div>

</body></html>"""
    return html


def main():
    replay_eval = json.load(open(REPLAY_EVAL, "r", encoding="utf-8"))
    testb_meta = json.load(open(TESTB_META, "r", encoding="utf-8"))
    testb_sanity = json.load(open(TESTB_SANITY, "r", encoding="utf-8"))

    html = build_html(replay_eval, testb_meta, testb_sanity)
    arch = pymupdf.Archive("/usr/share/fonts/opentype/noto")
    arch.add("/usr/share/fonts/truetype/dejavu")
    arch.add(FIG_DIR)

    raw_pdf = "/tmp/technical_report_r6_v2_raw.pdf"
    story = pymupdf.Story(html=html, archive=arch)
    writer = pymupdf.DocumentWriter(raw_pdf)
    mediabox = pymupdf.paper_rect("a4")  # 595 x 842 pt
    content_rect = mediabox + (36, 38, -36, -38)
    more = 1
    page_no = 0
    while more:
        page_no += 1
        dev = writer.begin_page(mediabox)
        more, filled = story.place(content_rect)
        story.draw(dev)
        writer.end_page()
        print(f"Page {page_no}: filled y1={filled[3]:.1f} pt")
    writer.close()

    doc = pymupdf.open(raw_pdf)
    n_pages = len(doc)
    font_sc = pymupdf.Font(fontfile="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    for idx, page in enumerate(doc):
        page.wrap_contents()
        tw_hdr = pymupdf.TextWriter(page.rect)
        tw_hdr.append((36, 23), "ISICDM 2026 挑战赛赛道二：乳腺超声结节识别与良恶性分类技术报告", font=font_sc, fontsize=7.4)
        tw_hdr.write_text(page, color=(0.45, 0.50, 0.58))
        page.draw_line((36, 27), (559, 27), color=(0.82, 0.85, 0.90), width=0.5)

        footer_txt = f"第 {idx + 1} 页 / 共 {n_pages} 页"
        tw_ftr = pymupdf.TextWriter(page.rect)
        tw_ftr.append((265, 823), footer_txt, font=font_sc, fontsize=7.8)
        tw_ftr.write_text(page, color=(0.40, 0.45, 0.52))
        page.draw_line((36, 810), (559, 810), color=(0.82, 0.85, 0.90), width=0.5)

    doc.set_metadata({"title": "ISICDM 2026 Challenge 2 Technical Report", "author": "", "creator": ""})
    all_txt = "\n".join(p.get_text() for p in doc)
    # Strict anonymity + internal-jargon guard!
    for bad in ("/home/stu1", "juicehey", "zhaopeizhuo", "□", "\ufffd", "保底", "R5ab", "E4-v2", "E5-A", "落盘", "回读", "轻量化", "蒸馏"):
        assert bad.lower() not in all_txt.lower(), f"Forbidden token in PDF: {bad}"
    assert 3 <= n_pages <= 8, f"Page count {n_pages} violates official 3-8 page limit!"
    doc.save(OUT_PDF, garbage=4, deflate=True)
    doc.close()
    sha = hashlib.sha256(open(OUT_PDF, "rb").read()).hexdigest()
    print(f"[SUCCESS] Compiled {OUT_PDF} | {n_pages} pages | {os.path.getsize(OUT_PDF):,} bytes | SHA256={sha}")


if __name__ == "__main__":
    main()
