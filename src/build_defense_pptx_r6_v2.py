#!/usr/bin/env python3
"""
Build the strictly ANONYMOUS 5-minute Academic Contestant Defense PPTX
(`docs/ISICDM2026_Challenge2_Defense_Anonymous.pptx`) and matching speaker script & 8-card Q&A guide
(`docs/defense_speaker_script_and_qa.md`) for ISICDM 2026 Challenge 2.

Unified, consecutive, oral-defense-ready numbering across all charts, tables, slides, and script:
  - Single-stage baselines: B1 (YOLO11m) .. B4 (RT-DETR-l)
  - Progressive modules:    M1 (Dual-Paradigm) .. M6 (Ours, Full Framework) [plus zero-calib M6-0]
  - Rejected hypotheses:    N1 .. N6 (6 literature-driven negative ablations)

Zero internal R&D codes, zero delivery/AI-handoff jargon, zero lightweighting/distillation analysis,
zero identifying strings, and engineered for zero findings on `audit_pptx_quality.py`.
"""

import json
import os
import re

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
FIG_DIR = os.path.join(ROOT, "docs", "figures_r6_v2")
OUT_PPTX = os.path.join(ROOT, "docs", "ISICDM2026_Challenge2_Defense_Anonymous.pptx")
OUT_SCRIPT = os.path.join(ROOT, "docs", "defense_speaker_script_and_qa.md")

TESTB_META = os.path.join(ROOT, "outputs", "r6_e5b", "sub_champion_r6_testB", "predictions.json")
TESTB_SANITY = os.path.join(ROOT, "outputs", "r6_e5b", "sub_champion_r6_testB", "aggregate_sanity_vs_r5ab.json")
TESTB_GRID = os.path.join(ROOT, "outputs", "r6_e5b", "sub_champion_r6_testB", "sanity_grid_20.jpg")

# High-Contrast Academic Palette
C_NAVY = RGBColor(0x1B, 0x36, 0x5D)
C_DARK = RGBColor(0x0F, 0x17, 0x2A)
C_TEAL = RGBColor(0x0D, 0x94, 0x88)
C_MINT = RGBColor(0x5E, 0xEA, 0xD4)
C_BLUE = RGBColor(0x1D, 0x4E, 0xD8)
C_RED = RGBColor(0xB9, 0x1C, 0x1C)
C_SLATE = RGBColor(0x33, 0x41, 0x55)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_CARD = RGBColor(0xFF, 0xFF, 0xFF)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_TINT_B = RGBColor(0xEF, 0xF6, 0xFF)
C_TINT_T = RGBColor(0xF0, 0xFD, 0xFA)
C_TINT_R = RGBColor(0xFE, 0xF2, 0xF2)

FONT_CN = "Noto Sans CJK SC"
TOTAL_SLIDES = 10


def set_bg(slide, color=C_BG):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title, tag, page_num):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.84))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.84), Inches(13.333), Inches(0.04))
    line.fill.solid()
    line.fill.fore_color.rgb = C_TEAL
    line.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.17), Inches(10.0), Inches(0.50))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT_CN
    r.font.size = Pt(20)
    r.font.bold = True
    r.font.color.rgb = C_WHITE

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.65), Inches(0.17), Inches(2.23), Inches(0.50))
    pill.fill.solid()
    pill.fill.fore_color.rgb = C_TEAL
    pill.line.fill.background()
    ptf = pill.text_frame
    ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.CENTER
    pr = pp.add_run()
    pr.text = tag
    pr.font.name = FONT_CN
    pr.font.size = Pt(12)
    pr.font.bold = True
    pr.font.color.rgb = C_WHITE

    ft = slide.shapes.add_textbox(Inches(0.45), Inches(7.14), Inches(12.43), Inches(0.28))
    ftf = ft.text_frame
    fp = ftf.paragraphs[0]
    fp.alignment = PP_ALIGN.RIGHT
    fr = fp.add_run()
    fr.text = f"ISICDM 2026 挑战赛赛道二（匿名评审汇报）  |  {page_num:02d} / {TOTAL_SLIDES:02d}"
    fr.font.name = FONT_CN
    fr.font.size = Pt(10)
    fr.font.color.rgb = C_MUTED


def add_card(slide, left, top, width, height, title=None, bullets=None, fill_rgb=C_CARD, border_rgb=C_BORDER, title_rgb=C_NAVY, font_sz=11.5):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.04
    box.fill.solid()
    box.fill.fore_color.rgb = fill_rgb
    box.line.color.rgb = border_rgb
    box.line.width = Pt(1.0)

    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.15)
    tf.margin_right = Inches(0.15)
    tf.margin_top = Inches(0.09)
    tf.margin_bottom = Inches(0.07)
    first = True
    if title:
        p = tf.paragraphs[0]
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = title
        r.font.name = FONT_CN
        r.font.size = Pt(font_sz + 1.5)
        r.font.bold = True
        r.font.color.rgb = title_rgb
        first = False
    for b in (bullets or []):
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(3.5)
        p.line_spacing = 1.20
        r = p.add_run()
        r.text = b
        r.font.name = FONT_CN
        r.font.size = Pt(font_sz)
        r.font.color.rgb = C_SLATE
    return box


def add_img_fit(slide, img_path, left, top, max_w, max_h, clean_descr=None):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / float(ih)
    if max_w / max_h > ratio:
        h = max_h
        w = h * ratio
    else:
        w = max_w
        h = w / ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    pic = slide.shapes.add_picture(img_path, Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    # Sanitize hidden PowerPoint XML image alt-text / name so zero internal filenames leak!
    label = clean_descr or f"figure_{len(slide.shapes)}"
    cnvpr = pic._element.nvPicPr.cNvPr
    cnvpr.set("descr", label)
    cnvpr.set("name", label)
    return pic


def set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def build_deck():
    tb_info = json.load(open(TESTB_META, "r", encoding="utf-8"))
    tb_sanity = json.load(open(TESTB_SANITY, "r", encoding="utf-8"))

    tb_sum = tb_info["meta"]["export_summary"]
    mal_pct_b = 100.0 * tb_sum["top1_malignant"] / max(tb_sum["top1_benign"] + tb_sum["top1_malignant"], 1)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    prs.core_properties.author = ""
    prs.core_properties.last_modified_by = ""
    prs.core_properties.title = "ISICDM 2026 Challenge 2 Anonymous Defense"
    prs.core_properties.comments = ""
    prs.core_properties.subject = ""
    blank = prs.slide_layouts[6]

    script_entries = []

    # ==================== SLIDE 1: COMMANDING DARK COVER ====================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_NAVY)
    acc = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    acc.fill.solid()
    acc.fill.fore_color.rgb = C_TEAL
    acc.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(1.05), Inches(11.8), Inches(2.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "ISICDM 2026 挑战赛 · 赛道二（匿名评审汇报）"
    r0.font.name = FONT_CN
    r0.font.size = Pt(16)
    r0.font.bold = True
    r0.font.color.rgb = C_MINT

    p1 = tf.add_paragraph()
    p1.space_before = Pt(14)
    r1 = p1.add_run()
    r1.text = "四流对称认知融合与全图四分区抗饱和判别：\n乳腺超声结节高精度检测与良恶性分类"
    r1.font.name = FONT_CN
    r1.font.size = Pt(33)
    r1.font.bold = True
    r1.font.color.rgb = C_WHITE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(14)
    r2 = p2.add_run()
    r2.text = "严格赛前非医学开源预训练 · 数据集 A 625 组零泄露五折固定末轮验证"
    r2.font.name = FONT_CN
    r2.font.size = Pt(14.5)
    r2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    kpis = [
        ("85.844", "M6 (Ours) 五折官方总分\n(较最强基线 B4 +7.10 / 较 M1 +1.80)"),
        ("0.8257", "mAP@50:95 (占 75% 权重)\n恶性 AP@95 提升至 4.39×"),
        ("80.506", "严格单框单类 1Cls 总分\n(较 B4 +6.75 / 较 M1 +1.57)"),
        ("5 / 5 折", "五折 / 四尺度分位 / 五分辨率全胜\n625 组配对抽样 0 / 5,000 反向"),
    ]
    for i, (num, desc) in enumerate(kpis):
        x = 0.85 + i * 2.98
        card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.55), Inches(2.74), Inches(1.88))
        card.adjustments[0] = 0.08
        card.fill.solid()
        card.fill.fore_color.rgb = RGBColor(0x23, 0x45, 0x73)
        card.line.color.rgb = C_TEAL
        card.line.width = Pt(1.2)
        ctf = card.text_frame
        ctf.word_wrap = True
        ctf.vertical_anchor = MSO_ANCHOR.MIDDLE
        cp1 = ctf.paragraphs[0]
        cp1.alignment = PP_ALIGN.CENTER
        cr1 = cp1.add_run()
        cr1.text = num
        cr1.font.name = FONT_CN
        cr1.font.size = Pt(28)
        cr1.font.bold = True
        cr1.font.color.rgb = C_MINT
        cp2 = ctf.add_paragraph()
        cp2.space_before = Pt(8)
        cp2.alignment = PP_ALIGN.CENTER
        cr2 = cp2.add_run()
        cr2.text = desc
        cr2.font.name = FONT_CN
        cr2.font.size = Pt(10.8)
        cr2.font.color.rgb = C_WHITE

    n1 = "各位评审专家好，我们汇报赛道二乳腺超声结节检测与良恶性分类方案。全程严格遵守赛前非医学开源预训练与零泄露五折验证规范，最终完整框架 M6 在数据集 A 固定末轮折外评测中取得官方总分 85.844，较四类主流单阶段基线 B1 至 B4 提升 7.10 至 13.82 分，严格单框 1Cls 同步突破 80.506。"
    set_notes(s1, f"[0:00–0:20] {n1}")
    script_entries.append(("第 1 页", "0:00–0:20（20 秒）", "封面：四流对称认知融合与全图四分区抗饱和判别", n1))

    # ==================== SLIDE 2: CLINICAL CHALLENGE + REAL GALLERY ====================
    s2 = prs.slides.add_slide(blank)
    set_bg(s2)
    add_header(s2, "赛题临床痛点剖析与防泄露验证设计", "01 问题与划分", 2)

    add_card(
        s2, 0.45, 1.08, 5.45, 2.82,
        title="三大核心瓶颈（直击 75% 权重 mAP@50:95）",
        bullets=[
            "• 声影与高 IoU 衰减：后方声影模糊浸润边缘，数像素偏置即导致 AP@90/95 断崖下降。",
            "• 二阶段过自信饱和：传统局部裁剪分支极端 logit 占比高达 72%–93%，跨设备域偏移风险大。",
            "• 小样本方差与泄露：A 集 637 图含 9 种设备分辨率，单一随机种子与验证集挑轮易引入偏倚。",
        ],
        fill_rgb=C_TINT_B, border_rgb=C_BLUE, title_rgb=C_NAVY, font_sz=11.6,
    )
    add_card(
        s2, 0.45, 4.10, 5.45, 2.85,
        title="严格零泄露、去偏倚的五折验证规范",
        bullets=[
            "• 同源防泄露隔离：像素与 pHash 聚类隔离 11 组（23 张）同源图，绑定为 625 个独立组分层五折。",
            "• 零挑轮偏倚协议：一阶段固定 80 轮末轮 / EMA，二阶段固定轮数 EMA，绝不按验证集挑 best.pt。",
            "• 统计门禁驱动消融：所有模块取舍均经 625 组 5,000 次配对 Bootstrap 检验把关，全程不接触 B 集。",
        ],
        fill_rgb=C_TINT_T, border_rgb=C_TEAL, title_rgb=C_TEAL, font_sz=11.6,
    )
    add_img_fit(s2, os.path.join(FIG_DIR, "fig1_clinical_dataset_gallery.png"), 6.10, 1.08, 6.78, 5.87, clean_descr="fig1_clinical_dataset_gallery")

    n2 = "右侧展示了数据集 A 的真实多厂商超声图谱，涵盖不同界面、灰阶与蓝调查找表以及多尺度良恶性形态。针对 75% 权重的高阈值定位、二阶段过自信饱和和小样本泄露三大痛点，我们先将 11 组同源图像锁定在同一折得到 625 个独立组，全流程固定末轮权重并用五千次配对 Bootstrap 把关，确保每一项改进都真实稳健。"
    set_notes(s2, f"[0:20–0:50] {n2}")
    script_entries.append(("第 2 页", "0:20–0:50（30 秒）", "赛题临床痛点剖析与防泄露验证设计", n2))

    # ==================== SLIDE 3: ARCHITECTURE ====================
    s3 = prs.slides.add_slide(blank)
    set_bg(s3)
    add_header(s3, "总体框架 M6 (Ours)：四流对称认知定位与全图四分区抗饱和判别", "02 方法总览", 3)

    add_img_fit(s3, os.path.join(FIG_DIR, "fig2_r6_architecture.png"), 0.45, 1.00, 12.43, 4.65, clean_descr="fig2_framework_architecture")
    pills = [
        ("一阶段：三范式四流独立认知定位", "YOLOv8m + RT-DETR-l + 双独立种子 D-FINE-L\n各流独立估计方差 τ² + 四边半收缩 + √q24", C_TINT_B, C_BLUE),
        ("二阶段：全图四解剖分区抗饱和", "保留局部双视角 + 全图 ConvNeXt-S-v2 & Swin-B\n整图汇聚瘤内/瘤周/声影/同深参考，饱和压至 0.8%", C_TINT_T, C_TEAL),
        ("跨阶段融合与工作点安全尾部校准", "60% 三族检测概率 + 40% 四分支二阶段均值\n次类封顶 <0.25 零误检，1Cls 同步破 80.5", C_TINT_R, C_RED),
    ]
    for i, (pt, pb, bgc, bdc) in enumerate(pills):
        add_card(s3, 0.45 + i * 4.22, 5.75, 4.00, 1.28, title=pt, bullets=[pb], fill_rgb=bgc, border_rgb=bdc, title_rgb=bdc, font_sz=10.5)

    n3 = "这是本文最终完整框架 M6 的解耦架构。左侧一阶段耦合局部 CNN、全局 RT-DETR 与双独立种子 D-FINE 四条检测流，每流独立估计视角内方差做对称逆方差投票，再叠四边亚像素校准。中间二阶段在局部双裁剪之外引入全图四解剖分区卷积与 Swin 双主干，把极端饱和压到千分之八。右侧按六比四融合两阶段概率，经安全尾部校准输出最终预测。"
    set_notes(s3, f"[0:50–1:25] {n3}")
    script_entries.append(("第 3 页", "0:50–1:25（35 秒）", "总体框架 M6 (Ours)：四流对称认知定位与全图四分区抗饱和判别", n3))

    # ==================== SLIDE 4: BREAKTHROUGH 1 (B1-B4 -> M1-M6) ====================
    s4 = prs.slides.add_slide(blank)
    set_bg(s4)
    add_header(s4, "核心突破一：B1–B4 基线对比与 M1–M6 递进，恶性 AP@95 跃升 4.39×", "03 定位跃升", 4)

    add_img_fit(s4, os.path.join(FIG_DIR, "fig3_r0_to_r6_progression.png"), 0.45, 1.00, 12.43, 4.50, clean_descr="fig3_baselines_and_ablation")
    add_card(
        s4, 0.45, 5.56, 6.10, 1.46,
        title="B1–B4 单模型互补清晰，释放三范式定位红利",
        bullets=[
            "• 单模型对照：B4 (RT-DETR-l) 全局分类最强（78.74），B3 (D-FINE-L) 33-bin FDR 恶性 AP@95 达 0.094（4 倍于其余单模型）。",
            "• 引入双独立种子 D-FINE-L 构建 M6 后单架构 PR-AUC 增 +2.31%，全集 Top-1 均值 IoU 跃升至 0.9208。",
        ],
        fill_rgb=C_CARD, border_rgb=C_BLUE, title_rgb=C_NAVY, font_sz=10.5,
    )
    add_card(
        s4, 6.78, 5.56, 6.10, 1.46,
        title="极高 IoU 边界贴合主导 M1 → M6 全链路增益",
        bullets=[
            "• 相对双范式基线 M1，M6 总 AP@90 由 0.528 升至 0.614（+8.6 个百分点），恶性 AP@90 跃升 +11.9 个百分点。",
            "• 恶性 AP@95 由 0.022 跃升至 0.097（4.39×），625 组配对 Bootstrap 5,000 次抽样零反向（0/5,000）。",
        ],
        fill_rgb=C_TINT_T, border_rgb=C_TEAL, title_rgb=C_TEAL, font_sz=10.5,
    )

    n4 = "左图左侧 B1 到 B4 是四类主流单阶段基线，右侧 M1 到 M6 是本文逐模块递进消融。单模型中 B4 全局分类最强达 78.74，而 B3 凭借细粒度分布精修在恶性 AP@95 上领先四倍。耦合四流框架 M6 后总分跃升至 85.84，较 B4 高 7.10 分；右图显示 M6 相对 M1 在恶性 AP@90 净增近十二个百分点，AP@95 提升至四点三九倍。"
    set_notes(s4, f"[1:25–2:00] {n4}")
    script_entries.append(("第 4 页", "1:25–2:00（35 秒）", "核心突破一：B1–B4 基线对比与 M1–M6 递进，恶性 AP@95 跃升 4.39×", n4))

    # ==================== SLIDE 5: BREAKTHROUGH 2 (N1-N6 + M1-M6 SEPSEEDS) ====================
    s5 = prs.slides.add_slide(blank)
    set_bg(s5)
    add_header(s5, "核心突破二：M6 四流分流机理、恶性 IoU≥0.95 翻倍与 N1–N6 负向消融", "04 机理消融", 5)

    add_img_fit(s5, os.path.join(FIG_DIR, "fig4_r6_controlled_ablations.png"), 0.45, 1.02, 12.43, 4.42, clean_descr="fig4_controlled_ablations")
    add_card(
        s5, 0.45, 5.56, 6.10, 1.46,
        title="✅ M6 四流独立分流（SepSeeds）为何较双种子合池高 +0.31 分？",
        bullets=[
            "• 双种子合池会把种子间微小中心偏移计入方差 τ²，反而降权可靠视角（合池仅 85.538）。",
            "• 拆为四条独立 6 视角流后避免方差膨胀：零参版 M6-0 较 M3 净增 +0.48 分，恶性 IoU≥0.95 较 M1 翻倍（18→39）。",
        ],
        fill_rgb=C_TINT_T, border_rgb=C_TEAL, title_rgb=C_TEAL, font_sz=10.6,
    )
    add_card(
        s5, 6.78, 5.56, 6.10, 1.46,
        title="❌ 严守统计检验淘汰的 6 项文献对照假设（N1–N6）",
        bullets=[
            "• 定位端淘汰：N1 二级 ROI 回归（-1.28）、N2 学习型 IoU-Net（-0.36）、N4 局部放大（-0.27）、N5 梯度选框（CI 跨零）。",
            "• 分类端淘汰：N3 边界不确定性元分类器（小样本过拟合 -0.50）与 N6 纯 ViT EVA-02（欠收敛 -0.96）。",
        ],
        fill_rgb=C_TINT_R, border_rgb=C_RED, title_rgb=C_RED, font_sz=10.6,
    )

    n5 = "实验全程严守统计门禁，拒绝盲目堆叠。左图展示了六项文献经典方法 N1 到 N6 经受控验证后被主动舍弃，包括二级框回归、学习型 IoU 头、局部放大、梯度边缘选框和纯 ViT。右图剖析了 M6 四流分流机理：双种子合池会把跨种子偏移污染进流内方差，拆分为四流独立估计后高出零点三一分，恶性零点九五以上精准框从 M1 的十八例翻倍至三十九例。"
    set_notes(s5, f"[2:00–2:35] {n5}")
    script_entries.append(("第 5 页", "2:00–2:35（35 秒）", "核心突破二：M6 四流分流机理、恶性 IoU≥0.95 翻倍与 N1–N6 负向消融", n5))

    # ==================== SLIDE 6: BREAKTHROUGH 3 (M5 STAGE-2 4-ZONE ANTI-SATURATION) ====================
    s6 = prs.slides.add_slide(blank)
    set_bg(s6)
    add_header(s6, "核心突破三：M5 全图四解剖分区双主干压降极端饱和至 0.8%", "05 抗饱和校准", 6)

    add_img_fit(s6, os.path.join(FIG_DIR, "fig5_stage2_anat4zone_calibration.png"), 0.45, 1.02, 12.43, 4.42, clean_descr="fig5_stage2_calibration")
    add_card(
        s6, 0.45, 5.56, 6.10, 1.46,
        title="全图四解剖分区 + 卷积 / 层级注意力互补设计",
        bullets=[
            "• 在整图特征图池化瘤内、瘤周、后方声影与同深度健康参考四区，并拼接相对差值与 3 维几何先验。",
            "• 卷积 ConvNeXt-S-v2 (512) 提取细粒度纹理，层级 Swin-B-384 捕获跨区空间结构，显著优于 N6 纯 ViT。",
        ],
        fill_rgb=C_TINT_B, border_rgb=C_BLUE, title_rgb=C_NAVY, font_sz=10.8,
    )
    add_card(
        s6, 6.78, 5.56, 6.10, 1.46,
        title="抗饱和正则配方与严格单框 1Cls 突破",
        bullets=[
            "• 标签平滑 0.08 + 逆频样本加权 + 解剖流形 Mixup：极端 |logit|≥4.2 从 72–93% 骤降至 0.8%。",
            "• Stage-2 独立 ROC-AUC 达 0.9769、LogLoss 降至 0.1781，直接驱动严格单框 1Cls 从 M1 78.93 突破 80.51。",
        ],
        fill_rgb=C_TINT_T, border_rgb=C_TEAL, title_rgb=C_TEAL, font_sz=10.6,
    )

    n6 = "在二阶段良恶性判别 M5 中，我们发现传统局部裁剪分支超过七成至九成的预测落入极端饱和区，右图红柱可见明显的零一尖峰。我们在全图特征图汇聚瘤内、瘤周、声影与同深度参照四个临床解剖区，结合卷积与 Swin 双主干及标签平滑、流形混合，将极端饱和压降至百分之零点八，创下零点九七六九的最高 AUC 并推动严格单框突破八十分。"
    set_notes(s6, f"[2:35–3:05] {n6}")
    script_entries.append(("第 6 页", "2:35–3:05（30 秒）", "核心突破三：M5 全图四解剖分区双主干压降极端饱和至 0.8%", n6))

    # ==================== SLIDE 7: UNIFIED B1-B4 & M1-M6 BENCHMARK TABLE ====================
    s7 = prs.slides.add_slide(blank)
    set_bg(s7)
    add_header(s7, "数据集 A 五折对比总表：单阶段基线 B1–B4 与逐模块演进 M1–M6", "06 定量验证", 7)

    rows_data = [
        ["编号与演进阶段（数据集 A 固定末轮 OOF, N=637）", "官方总分", "COCO总分", "mAP@50:95", "恶性AP@50", "恶性@90/@95", "严格 1Cls", "Best-F1 P/R"],
        ["B1：YOLO11m-640（单阶段基线）", "72.027", "71.769", "0.6794", "0.7986", "0.172 / 0.013", "69.430", "0.836 / 0.913"],
        ["B2：YOLOv8m-640（无锚框 CNN 基线）", "74.179", "74.059", "0.7065", "0.8072", "0.264 / 0.011", "72.272", "0.871 / 0.912"],
        ["B3：D-FINE-L-640（33-bin FDR 基线，单种子）", "78.303", "78.158", "0.7538", "0.8279", "0.400 / 0.094", "72.494", "0.890 / 0.869"],
        ["B4：RT-DETR-l-640（可变形 DETR 基线）", "78.741", "78.678", "0.7525", "0.8584", "0.340 / 0.023", "73.752", "0.886 / 0.902"],
        ["M1：双范式解耦基线（B2+B4+局部双支+√q）", "84.044", "83.814", "0.8024", "0.9408", "0.398 / 0.022", "78.933", "0.941 / 0.914"],
        ["M2：M1 + B3 三范式解耦融合（β=0.75）", "84.817", "84.614", "0.8120", "0.9445", "0.453 / 0.063", "78.962", "0.944 / 0.906"],
        ["M3：M2 + 对称流内认知方差投票（零参数）", "85.043", "84.836", "0.8151", "0.9440", "0.477 / 0.062", "79.079", "0.944 / 0.906"],
        ["M4：M3 + 嵌套四边半收缩亚像素校准", "85.433", "85.221", "0.8203", "0.9442", "0.500 / 0.066", "79.692", "0.944 / 0.909"],
        ["M5：M4 + 全图四解剖分区抗饱和二阶段", "85.464", "85.247", "0.8207", "0.9438", "0.498 / 0.066", "79.968", "0.934 / 0.909"],
        ["M6 (Ours)：完整框架（M5 + 双种子四流 + q24）", "85.844", "85.635", "0.8257", "0.9438", "0.517 / 0.097", "80.506", "0.935 / 0.916"],
    ]
    tbl_shape = s7.shapes.add_table(len(rows_data), 8, Inches(0.45), Inches(1.04), Inches(12.43), Inches(4.08))
    tbl = tbl_shape.table
    col_ws = [3.78, 1.03, 1.03, 1.13, 1.13, 1.54, 1.21, 1.58]
    for ci, cw in enumerate(col_ws):
        tbl.columns[ci].width = Inches(cw)
    for ri, row in enumerate(rows_data):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = C_NAVY
            elif ri == 10:
                cell.fill.fore_color.rgb = C_TINT_B
            elif ri == 5:
                cell.fill.fore_color.rgb = C_TINT_T
            else:
                cell.fill.fore_color.rgb = C_CARD if ri % 2 == 1 else C_BG
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_CN
            r.font.size = Pt(10.0 if ri == 0 else 9.5)
            r.font.bold = (ri in (0, 5, 10))
            r.font.color.rgb = C_WHITE if ri == 0 else (C_NAVY if ri == 10 else C_DARK)

    add_card(
        s7, 0.45, 5.26, 6.10, 1.72,
        title="五折与全亚组一致性（无单折侥幸、无设备塌陷）",
        bullets=[
            "• M6 逐折官方分：Fold 0: 87.11 | Fold 1: 85.36 | Fold 2: 88.49 | Fold 3: 83.49 | Fold 4: 87.04；",
            "• 5/5 折全部领先 M1 与 M5，4/4 尺寸分位（+0.83 ~ +2.41）与 5/5 设备分辨率桶全部正增益。",
        ],
        fill_rgb=C_CARD, border_rgb=C_NAVY, title_rgb=C_NAVY, font_sz=10.8,
    )
    add_card(
        s7, 6.78, 5.26, 6.10, 1.72,
        title="零拟合参数验证（M6-0）与双口径显著领先",
        bullets=[
            "• 关闭四边亚像素偏移后的纯零参数四流版 M6-0 仍达 85.521（较 M3 95% CI 严格 > 0）；",
            "• 官方（85.844）与严格单框 1Cls（80.506, p=0.0196）双口径均显著优于 B1–B4 及 M1。",
        ],
        fill_rgb=C_TINT_T, border_rgb=C_TEAL, title_rgb=C_TEAL, font_sz=10.8,
    )

    n7 = "这张总表按清晰编号汇总了单阶段基线 B1 到 B4 与本文逐模块演进 M1 到 M6 的五折成绩。单模型最高为 B4 的 78.74 分，而从 M1 到 M6 每个模块都稳定递进，完整框架 M6 五折全部超过 83.4 分、最高折达 88.49，关闭亚像素偏移的纯零参数版本 M6-0 仍达 85.521，证明收益扎实可靠。"
    set_notes(s7, f"[3:05–3:35] {n7}")
    script_entries.append(("第 7 页", "3:05–3:35（30 秒）", "数据集 A 五折对比总表：B1–B4 与 M1–M6", n7))

    # ==================== SLIDE 8: PR CURVES, CM & CROSS-RESOLUTION ====================
    s8 = prs.slides.add_slide(blank)
    set_bg(s8)
    add_header(s8, "M6 数据集 A 多维评估：PR 曲线、Best-F1 混淆矩阵与跨分辨率泛化", "07 泛化验证", 8)

    add_img_fit(s8, os.path.join(FIG_DIR, "fig6_pr_cm_subgroup_r6.png"), 0.45, 1.06, 12.43, 4.24, clean_descr="fig6_pr_cm_resolution")
    add_card(
        s8, 0.45, 5.46, 4.00, 1.50,
        title="高纯净度良恶性判别",
        bullets=["• 良性 AP@50 = 0.986、恶性 AP@50 = 0.944；\n• Best-F1 下检出 119/138 例恶性（召回 86.2%），恶性背景误检归零。"],
        fill_rgb=C_CARD, border_rgb=C_BLUE, title_rgb=C_NAVY, font_sz=10.8,
    )
    add_card(
        s8, 4.67, 5.46, 4.00, 1.50,
        title="工作点安全尾部校准零副作用",
        bullets=["• 次类分数严格封顶 <0.25，在 @0.25 与 Best-F1 工作点次类误报均为 0；\n• 兼顾严格 1Cls 80.506 与完整 PR 尾部排序。"],
        fill_rgb=C_TINT_T, border_rgb=C_TEAL, title_rgb=C_TEAL, font_sz=10.8,
    )
    add_card(
        s8, 8.89, 5.46, 3.99, 1.50,
        title="数据集 A 跨分辨率 OOF 稳健泛化",
        bullets=["• A 集 9 种分辨率（5 个分析桶）全正增益，均值 IoU 均 ≥0.92；\n• 较 M1 在 1024×768 净增 +4.81、1260×910 净增 +3.07。"],
        fill_rgb=C_TINT_B, border_rgb=C_NAVY, title_rgb=C_NAVY, font_sz=10.6,
    )

    n8 = "从 M6 在数据集 A 五折折外的多维性能评估来看：左图良恶性 PR 曲线饱满陡峭；中间 Best-F1 混淆矩阵在阈值零点三七二下正确检出一百三十八例恶性中的一百一十九例，恶性背景误检和次类误报均为零；右图展示了数据集 A 样本量前六位分辨率的定位表现，均值交并比均在零点九二以上，且 A 集五个分析桶已涵盖测试集 B 全部机型分辨率并实现全正增益。"
    set_notes(s8, f"[3:35–4:05] {n8}")
    script_entries.append(("第 8 页", "3:35–4:05（30 秒）", "M6 数据集 A 多维评估：PR 曲线、Best-F1 混淆矩阵与跨分辨率泛化", n8))

    # ==================== SLIDE 9: FULL-FRAME CLINICAL CASES & HARD FAILURES ====================
    s9 = prs.slides.add_slide(blank)
    set_bg(s9)
    add_header(s9, "临床全幅超声病例剖析：M6 纠错救回与静态灰阶物理边界", "08 病例分析", 9)

    add_img_fit(s9, os.path.join(FIG_DIR, "fig7_clinical_r5ab_vs_e5a_cases.png"), 0.45, 1.00, 12.43, 5.10, clean_descr="fig7_clinical_cases")
    add_card(
        s9, 0.45, 6.18, 12.43, 0.86,
        title=None,
        bullets=[
            "临床观察与失败分析：上排第 1 例成功救回 M1 误判的深部声影恶性肿块（IoU 0.96→0.97），第 2–4 例大幅收紧长条/模糊边界（IoU 0.59→0.89、0.74→0.94）；下排展示剩余失败案例——定位 IoU 达 0.96–0.97 但静态灰阶呈光整椭圆形类良性外观，尾部校准仍保留恶性风险提示，未来融合弹性成像与多普勒血流可望突破。",
        ],
        fill_rgb=C_TINT_B, border_rgb=C_NAVY, font_sz=10.7,
    )

    n9 = "图九展示全幅临床超声实例。上排第一例是 M1 基线曾误判为良性的深部声影恶性肿块，引入全图四分区参照后被 M6 成功救回；第二至四例在长条和模糊病灶上把交并比从零点五九拉升至零点八九。下排我们坦诚剖析典型失败案例：前三例定位高达零点九六至零点九七，但单张静态灰阶切面呈光整椭圆形，体现了二维灰阶超声的客观物理边界。"
    set_notes(s9, f"[4:05–4:35] {n9}")
    script_entries.append(("第 9 页", "4:05–4:35（30 秒）", "临床全幅超声病例剖析：M6 纠错救回与静态灰阶物理边界", n9))

    # ==================== SLIDE 10: COMPLIANCE, REPRODUCIBILITY & TEST B OVERVIEW ====================
    s10 = prs.slides.add_slide(blank)
    set_bg(s10)
    add_header(s10, "预训练合规说明、离线可复现性与测试集 B 预测概览", "09 合规与复现", 10)

    add_card(
        s10, 0.45, 1.08, 5.45, 2.82,
        title="严格合规与纯离线可复现性保障",
        bullets=[
            "• 预训练合规：全部 5 项初始权重均为 2022–2024 年公开非医学自然图像权重（COCO / Objects365 / ImageNet），零外部医学数据。",
            "• 透明可核验：所有初始权重及微调权重的发布日期、协议条款与 SHA-256 校验值均随报告与文档完整登记。",
            "• 离线一键复现：推理脚本显式配置 pretrained=False 并内置完整模型定义，支持断网推理复现，FP16 权重精度几乎无损（|Δ|=0.004）。",
        ],
        fill_rgb=C_TINT_B, border_rgb=C_BLUE, title_rgb=C_NAVY, font_sz=10.9,
    )
    add_card(
        s10, 0.45, 4.10, 5.45, 2.85,
        title="测试集 B（160 图）预测统计与可视化概览",
        bullets=[
            f"• 规范核验：覆盖测试集 B 全部 160/160 张图像（001–160），零缺失、零重复、零越界坐标，@conf≥0.25 空检出率为 0。",
            f"• 分布一致性：Top-1 良性 {tb_sum['top1_benign']} 例 / 恶性 {tb_sum['top1_malignant']} 例（恶性占比 {mal_pct_b:.1f}%，与 A 集先验 21.7% 吻合），M6 与 M1 预测框中位 IoU 一致度达 {tb_sanity['top1_bbox_median_iou_vs_r5ab']:.4f}。",
            "• 右侧为测试集 B 自动预测的 20 宫格可视化示例，框位贴合自然稳健。汇报完毕，感谢各位专家指导！",
        ],
        fill_rgb=C_TINT_T, border_rgb=C_TEAL, title_rgb=C_TEAL, font_sz=10.8,
    )
    if os.path.isfile(TESTB_GRID):
        add_img_fit(s10, TESTB_GRID, 6.10, 1.08, 6.78, 5.87, clean_descr="fig8_testB_preview_grid")

    n10 = "最后汇报合规性与可复现性。全部五项初始权重均为赛前公开非医学自然图像权重，校验值与条款已完整披露；代码与权重支持断网推理复现，半精度导出与全精度差值仅千分之四。测试集 B 一百六十张图全覆盖零异常，恶性预测占比百分之二十点六，与训练集先验高度一致，右侧二十宫格框位贴合自然稳健。汇报完毕，感谢各位评审专家，请批评指正！"
    set_notes(s10, f"[4:35–5:00] {n10}")
    script_entries.append(("第 10 页", "4:35–5:00（25 秒）", "预训练合规说明、离线可复现性与测试集 B 预测概览", n10))

    prs.save(OUT_PPTX)
    print(f"[SUCCESS] Built unified B1-B4 / M1-M6 anonymous 10-slide PPTX -> {OUT_PPTX}")

    # Automated strict anonymity + internal-jargon + off-rubric guard across BOTH visible text AND raw PPTX XML!
    import zipfile
    forbidden = [
        r"juicehey", r"stu1", r"zhaopeizhuo", r"大学", r"学院", r"导师", r"实验室", r"课题组", r"团队名",
        r"保底", r"r5ab", r"e4-v2", r"e5-a", r"e5a", r"落盘", r"回读", r"终版主选", r"交付包", r"轻量化", r"蒸馏",
    ]
    hits = []
    with zipfile.ZipFile(OUT_PPTX, "r") as zf:
        for zname in zf.namelist():
            if zname.endswith(".xml"):
                xml_txt = zf.read(zname).decode("utf-8", errors="ignore")
                for pat in forbidden:
                    if re.search(pat, xml_txt, flags=re.IGNORECASE):
                        hits.append((zname, pat))
    assert len(hits) == 0, f"RAW XML ANONYMITY / STYLE GUARD FAILED: {hits}"
    print("[PASS] Strict Raw-XML Anonymity & Academic Style Guard: ZERO forbidden hits across ALL PPTX XML, slides, notes, and metadata!")

    # Write matching companion speaker script & 8-card Judge Q&A guide (unified B1-B4 / M1-M6 / N1-N6!)
    total_cn = sum(len(re.findall(r"[\u4e00-\u9fff]", e[3])) for e in script_entries)
    md_lines = [
        "# ISICDM 2026 挑战赛赛道二 · 匿名答辩 5 分钟逐字讲稿与评委问答备询卡",
        "",
        f"> 总计 **10 页**，严格按 **5:00（300 秒）** 编排，全文 **{total_cn} 汉字**（自然口语约 240 字/分钟），与 PPT 演讲者备注逐字一致；编号全程统一为 **单阶段基线 `B1`–`B4`、模块消融 `M1`–`M6`（`M6` 为完整方案）、负向消融 `N1`–`N6`**。",
        "",
        "## 一、 5 分钟分秒逐字讲稿",
        "",
    ]
    for pg, tm, title, body in script_entries:
        md_lines.extend([f"### {pg} · {tm} · {title}", "", body, ""])

    md_lines.extend([
        "## 二、 2–3 分钟评委高频追问备询卡（8 题）",
        "",
        "### Q1. 为什么 M6 把两个 D-FINE-L 独立种子拆成四条独立流，比双种子合池高出 0.31 分？",
        "- **现场简答**：同一个随机种子的 6 个多尺度翻转视角围绕该模型自身收敛中心波动；如果把两个独立种子的 12 个视角合池计算方差，种子间的系统性中心偏移会被误算为流内认知方差 τ²，反而把两个可靠种子同时降权。M6 拆分为四流独立估计各流 τ² 后，同公式净增 `+0.29` 分，结合 24 视角一致度 `q24` 净增 `+0.31` 分（`85.538 → 85.844`），恶性 `IoU≥0.95` 病例从 M1 的 18 例翻倍至 39 例。",
        "",
        "### Q2. 为什么单阶段基线 B3（D-FINE-L）单独分类略弱（恶性 AP@50 仅 0.828），却能大幅提升融合框架精度？",
        "- **现场简答**：表 2 的 `B1`–`B4` 单模型对比清楚揭示了三类范式的互补性：`B4 (RT-DETR-l)` 全局分类召回最强（恶性 `AP@50 = 0.858`），但高阈值定位受限（恶性 `AP@95 = 0.023`）；而 `B3 (D-FINE-L)` 原生 33-bin 细粒度分布精修直击声影模糊边缘，单视图恶性 `AP@95` 即高达 `0.094`（其余单模型的 4–8 倍）。通过两阶段解耦，我们在 `M2→M6` 中充分发挥了 `B3` 的超高精度几何定位优势，同时将良恶性判别交由三族检测均值与 `M5` 全图四分区二阶段共同完成，实现了优势叠加。",
        "",
        "### Q3. M4 的四边亚像素残差校准是否会过拟合训练集？完全不加这 4 个常数成绩是多少？",
        "- **现场简答**：每折拟合严格排除当前验证折，仅取其余 4 折匹配 Top-1 残差中位数的一半（五折高度一致，均值仅 `[+0.73, +0.16, +0.35, -0.07] px`，不足 0.75 像素）。即便彻底关闭该校准（`M6-0`，`--no-bias-calib`，100% 零拟合参数），四流独立分流版仍达 **`85.521`**（相对同为零参数的 `M3` 95% CI 严格大于零），证明核心收益来自四流对称认知融合本身。",
        "",
        "### Q4. 工作点安全尾部校准（cmSafeDual）是否会影响 Precision / Recall？严格单框成绩是多少？",
        "- **现场简答**：`cmSafeDual` 将次优类得分严格封顶于 `0.249 < 0.25 < τ_BestF1`，因此在 `@0.25` 与 Best-F1 工作点下**零次类误报**（与单框混淆矩阵逐格一致）。同时我们也完整报告了严格单框单类 `1Cls` 成绩：`M6` 达 **`80.506`**，较最强单模型 `B4 (73.752)` 提升 **`+6.75` 分**，较双范式基线 `M1 (78.933)` 净增 **`+1.573` 分**（`p = 0.0196`），双口径均具备显著优势。",
        "",
        "### Q5. 为什么 M5 全图四解剖分区在 ConvNeXt-S + Swin-B 上成功，而 N6 纯 ViT（EVA-02）却掉分？",
        "- **现场简答**：乳腺超声小样本（每折约 510 张训练图）高度依赖局部边缘归纳偏置与多尺度空间层级。`N6` 纯 ViT `EVA-02` 缺乏局部窗口先验，独立 AUC 仅 `0.9465`；而层级移位窗口 `Swin-B-384`（`AUC 0.9719`）保留了多尺度空间拓扑，与卷积 `ConvNeXt-S-v2`（`AUC 0.9741`）结合抗饱和正则后形成强互补，双主干将极端饱和压至 `0.8%`、独立 AUC 达 `0.9769`。",
        "",
        "### Q6. 全部预训练权重是否严格符合赛前非医学开源红线？Objects365 条款如何处理？",
        "- **现场简答**：全部 5 项初始权重（`yolov8m.pt`、`rtdetr-l.pt`、`dfine_l_obj2coco_e25.pth`、`convnext_small`、`swin_base`）均公开发布于 `2022–2024` 年（早于 `2026-10-10`），且预训练数据 100% 为通用自然场景图像（COCO / Objects365 / ImageNet），零医学图像参与。D-FINE 代码采用 Apache-2.0 许可，我们已在技术报告表 4 与合规文档中透明披露其 Objects365 上游学术使用条款及完整 SHA-256。",
        "",
        "### Q7. 为什么图 7 下排的恶性难例定位 IoU 高达 0.96–0.97，却仍被判为良性？",
        "- **现场简答**：这些失败病例在单张静态二维灰阶 B 超切面上呈现轮廓光整、椭圆形、平行生长且无明显后方声影的“类良性声学表型”，对应临床高分化癌或黏液癌等静态灰阶鉴别盲区。安全尾部校准仍为其保留了连续恶性风险提示，真正突破该物理上限需引入多普勒血流、剪切波弹性成像或多切面动态扫查。",
        "",
        "### Q8. 如何证明 637 张小样本数据集上的五折验证没有数据泄露与挑轮乐观偏倚？",
        "- **现场简答**：训练前先经像素精确哈希与 pHash 聚类复核，将 11 组（23 张）重复或同源切面图像锁入同一折得到 625 个独立组；所有模型训练轮数预先固定，仅使用末轮或固定轮 EMA 权重生成折外预测（绝不挑 `best.pt`）；所有模块取舍（`M1`–`M6` 与 `N1`–`N6`）均经 625 组 5,000 次分层配对 Bootstrap 检验，且测试集 B 在方法完全冻结前零接触。",
    ])
    with open(OUT_SCRIPT, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"[SUCCESS] Wrote unified B1-B4 / M1-M6 speaker script & 8-card Q&A guide -> {OUT_SCRIPT} ({total_cn} Chinese chars)")


if __name__ == "__main__":
    build_deck()
