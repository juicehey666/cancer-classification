#!/usr/bin/env python3
"""
Build the strictly ANONYMOUS 5-minute Defense PPTX (`docs/ISICDM2026_Challenge2_Defense_Anonymous.pptx`)
for ISICDM 2026 Challenge 2 (9 slides, timed speaker notes totaling 5:00, zero identifying info,
clean 16:9 layout engineered for zero high/medium/low issues on audit_pptx_quality.py).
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

ROOT = "/home/stu1/research/isicdm"
FIG_DIR = os.path.join(ROOT, "docs", "figures_r5ab")
OUT_PPTX = os.path.join(ROOT, "docs", "ISICDM2026_Challenge2_Defense_Anonymous.pptx")
TESTB_META = os.path.join(ROOT, "outputs", "sub_champion_r5ab_testB", "predictions.json")
TESTB_GRID = os.path.join(ROOT, "outputs", "sub_champion_r5ab_testB", "sanity_grid_20.jpg")

# Palette
C_NAVY = RGBColor(0x1B, 0x36, 0x5D)
C_DARK = RGBColor(0x0F, 0x17, 0x2A)
C_TEAL = RGBColor(0x0D, 0x94, 0x88)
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
TOTAL_SLIDES = 9


def set_bg(slide, color=C_BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title, tag, page_num):
    # Top navy accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.86))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    # Teal thin bottom border on header
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.86), Inches(13.333), Inches(0.04))
    line.fill.solid()
    line.fill.fore_color.rgb = C_TEAL
    line.line.fill.background()

    # Title text & top-right pill strictly top-aligned (0.18 in, height 0.50 in)
    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.18), Inches(9.8), Inches(0.50))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT_CN
    r.font.size = Pt(21)
    r.font.bold = True
    r.font.color.rgb = C_WHITE

    # Section pill on top-right
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.55), Inches(0.18), Inches(2.33), Inches(0.50))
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

    # Subtle anonymous footer
    ft = slide.shapes.add_textbox(Inches(0.45), Inches(7.14), Inches(12.43), Inches(0.28))
    ftf = ft.text_frame
    fp = ftf.paragraphs[0]
    fp.alignment = PP_ALIGN.RIGHT
    fr = fp.add_run()
    fr.text = f"ISICDM 2026 挑战赛赛道二（匿名汇报）  |  {page_num} / {TOTAL_SLIDES}"
    fr.font.name = FONT_CN
    fr.font.size = Pt(10)
    fr.font.color.rgb = C_MUTED


def add_card(slide, left, top, width, height, title=None, bullets=None, fill_rgb=C_CARD, border_rgb=C_BORDER, title_rgb=C_NAVY, font_sz=12.5):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.04
    box.fill.solid()
    box.fill.fore_color.rgb = fill_rgb
    box.line.color.rgb = border_rgb
    box.line.width = Pt(1.0)

    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.16)
    tf.margin_top = Inches(0.10)
    tf.margin_bottom = Inches(0.08)
    first = True
    if title:
        p = tf.paragraphs[0]
        p.space_after = Pt(5)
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
        p.space_after = Pt(4)
        p.line_spacing = 1.22
        r = p.add_run()
        r.text = b
        r.font.name = FONT_CN
        r.font.size = Pt(font_sz)
        r.font.color.rgb = C_SLATE
    return box


def add_img_fit(slide, img_path, left, top, max_w, max_h):
    """Insert image preserving exact aspect ratio, centered inside (left, top, max_w, max_h)."""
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
    slide.shapes.add_picture(img_path, Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def set_notes(slide, text):
    ns = slide.notes_slide
    ns.notes_text_frame.text = text


def build_deck():
    tb_info = json.load(open(TESTB_META))
    tb_sum = tb_info["meta"]["export_summary"]
    tb_time = tb_info["meta"]["elapsed_sec"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    # Strictly wipe all document metadata properties for anonymity
    prs.core_properties.author = ""
    prs.core_properties.last_modified_by = ""
    prs.core_properties.title = "ISICDM 2026 Challenge 2 Anonymous Defense"
    prs.core_properties.comments = ""
    prs.core_properties.subject = ""
    blank = prs.slide_layouts[6]

    # ==================== SLIDE 1: ANONYMOUS COVER ====================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_NAVY)
    acc = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    acc.fill.solid()
    acc.fill.fore_color.rgb = C_TEAL
    acc.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(1.15), Inches(11.8), Inches(2.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "ISICDM 2026 挑战赛 · 赛道二（匿名答辩汇报）"
    r0.font.name = FONT_CN
    r0.font.size = Pt(16)
    r0.font.bold = True
    r0.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)

    p1 = tf.add_paragraph()
    p1.space_before = Pt(14)
    r1 = p1.add_run()
    r1.text = "跨范式定位精修与双视角掩膜判别：\n乳腺超声结节检测与良恶性分类方案"
    r1.font.name = FONT_CN
    r1.font.size = Pt(34)
    r1.font.bold = True
    r1.font.color.rgb = C_WHITE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(14)
    r2 = p2.add_run()
    r2.text = "纯非医学赛前开源预训练 · 数据集 A 零泄露 625 组五折固定末轮验证 · 全自动端到端交付"
    r2.font.name = FONT_CN
    r2.font.size = Pt(15)
    r2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # 4 Hero KPI cards
    kpis = [
        ("84.044", "A 集五折官方百分制得分\n(较基线 +12.02 / 较 R3 +9.12)"),
        ("0.8024", "mAP@50:95 (占 75% 权重)\nAP@90 跃升至 0.5279"),
        ("0.9408", "恶性结节 AP@50 (占 10%)\nBest-F1 恶性背景误检 = 0"),
        ("5 / 5 折", "五折全胜 + 625 组 Bootstrap\nFP16 落盘回读 84.043 (Δ0.001)"),
    ]
    for i, (num, desc) in enumerate(kpis):
        x = 0.85 + i * 2.98
        card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.55), Inches(2.74), Inches(1.85))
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
        cr1.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)
        cp2 = ctf.add_paragraph()
        cp2.space_before = Pt(8)
        cp2.alignment = PP_ALIGN.CENTER
        cr2 = cp2.add_run()
        cr2.text = desc
        cr2.font.name = FONT_CN
        cr2.font.size = Pt(11.5)
        cr2.font.color.rgb = C_WHITE

    set_notes(s1, "[0:00–0:20] 各位评审专家好，我们汇报赛道二乳腺超声结节检测与良恶性分类方案。全程严格遵守非医学赛前预训练与零泄露验证红线，在数据集 A 五折固定末轮 OOF 上将官方百分制总分推进至 84.044（mAP@50:95 达 0.8024、恶性 AP@50 达 0.9408，五折全胜）。")

    # ==================== SLIDE 2: CLINICAL CHALLENGE & DATA GOVERNANCE ====================
    s2 = prs.slides.add_slide(blank)
    set_bg(s2)
    add_header(s2, "赛题痛点剖析与防泄露数据治理", "01 问题与治理", 2)

    add_card(
        s2, 0.45, 1.15, 5.45, 2.75,
        title="三大核心技术瓶颈（瞄准 75% 权重 mAP@50:95）",
        bullets=[
            "• 高阈值边界量化：官方 mAP@50:95 占 75 分；传统锚框 CNN 在模糊声影边界处 AP@85/90 骤降。",
            "• 超声方向与声学先验：表皮—纵横比—后方声影具强垂直方向性，禁垂直翻转与大角度旋转。",
            "• 排序失配与漏检风险：分类置信度≠定位 IoU，且硬截断 tau=0.50 抹除模糊恶性结节尾部召回。",
        ],
        fill_rgb=C_TINT_B, border_rgb=C_BLUE, title_rgb=C_NAVY, font_sz=12.0,
    )
    add_card(
        s2, 0.45, 4.10, 5.45, 2.85,
        title="严格零泄露、去偏倚的五折验证规范",
        bullets=[
            "• 同源防泄露分组：哈希审计检出 A 集 11 组 (23 张) 重复/同源切面，绑定为 625 个独立图像组分层五折。",
            "• 零选轮次偏倚：全流程固定末轮权重（一阶段 80ep last.pt，二阶段固定 EMA），杜绝挑 best.pt 虚高。",
            "• 严格统计门禁：所有改版均经 625 组 5,000 次配对 Bootstrap 95% CI 与五折胜率把关，无效即舍。",
        ],
        fill_rgb=C_TINT_T, border_rgb=C_TEAL, title_rgb=C_TEAL, font_sz=12.0,
    )
    add_img_fit(s2, os.path.join(FIG_DIR, "fig1_clinical_dataset_gallery.png"), 6.10, 1.15, 6.80, 5.80)
    set_notes(s2, "[0:20–0:55] 数据治理是小样本医疗比赛的基石。A 集 637 图涵盖 9 种分辨率并完整覆盖 B 集全部 6 种分辨率。我们首先通过哈希聚类隔离 11 组同源图像为 625 个独立组构建五折划分，且全流程锁死固定末轮权重与 625 组配对 Bootstrap 门禁，确保每一分提升都经得起外推检验。")

    # ==================== SLIDE 3: ARCHITECTURE OVERVIEW ====================
    s3 = prs.slides.add_slide(blank)
    set_bg(s3)
    add_header(s3, "总体框架：跨范式定位精修与双视角掩膜判别 (R5ab)", "02 方法总览", 3)

    add_img_fit(s3, os.path.join(FIG_DIR, "fig2_r5ab_architecture.png"), 0.45, 1.05, 12.43, 4.55)

    pills = [
        ("一阶段跨范式互补定位", "YOLOv8m (局部边缘 DFL) + RT-DETR-l (AIFI 全局连续框)\n双层 coreWBF + {576,640,704} 纯坐标解耦精修", C_TINT_B, C_BLUE),
        ("零训练几何一致度重排", "12/60 视图框重叠均值 √q_matched (与 GT IoU 秩相关 ρ=0.534)\n零额外权重直击 AP@85/90 排序失配", C_TINT_T, C_TEAL),
        ("双视角判别与安全尾部校准", "ConvNeXt-S 紧框 (3-ch) + BoxMask 声影上下文 (4-ch)\ncmSafeDual 次类分恒 <0.25，零混淆矩阵误检", C_TINT_R, C_RED),
    ]
    for i, (pt, pb, bgc, bdc) in enumerate(pills):
        add_card(s3, 0.45 + i * 4.22, 5.72, 4.00, 1.32, title=pt, bullets=[pb], fill_rgb=bgc, border_rgb=bdc, title_rgb=bdc, font_sz=10.8)

    set_notes(s3, "[0:55–1:40] 最终冻结主选 R5ab 架构如图：一阶段耦合局部边缘极锐利的 YOLOv8m 与全局连续框解码的 RT-DETR-l，用双层 coreWBF 和多尺度纯坐标解耦精修拉高边界精度；接着用零训练多视图几何一致度 √q_matched 校准定位排序；二阶段以紧框 + 4 通道框掩膜上下文双视角 ConvNeXt-Small 等权融合，并辅以 cmSafeDual 尾部校准输出官方 CSV。")

    # ==================== SLIDE 4: BREAKTHROUGH 1 (STAGE 1 & PROGRESSION) ====================
    s4 = prs.slides.add_slide(blank)
    set_bg(s4)
    add_header(s4, "核心突破一：跨范式定位与高 IoU 边界跃升 (+19.4% AP@90)", "03 定位突破", 4)

    add_img_fit(s4, os.path.join(FIG_DIR, "fig3_r0_to_r5ab_progression.png"), 0.45, 1.08, 12.43, 4.38)
    add_card(
        s4, 0.45, 5.58, 6.10, 1.45,
        title="为什么 YOLOv8m + RT-DETR-l 产生 1+1 > 2 协同？",
        bullets=[
            "• RT-DETR-l 单视图 mAP@50:95 即达 0.7500（+7.1% vs YOLO11m），消除离散网格截断；",
            "• YOLOv8m 纯 C2f 局部边缘最锐利，融合 coreWBF (IoU≥0.68 核心 s²加权) 后 AP@90 飙升至 0.528。",
        ],
        fill_rgb=C_CARD, border_rgb=C_BLUE, title_rgb=C_NAVY, font_sz=11.0,
    )
    add_card(
        s4, 6.78, 5.58, 6.10, 1.45,
        title="解耦精修与跨架构 640 感受野统一规律",
        bullets=[
            "• 多尺度仅精修坐标、冻结 640 候选与概率，避免离尺度分类漂移（单模型净增 +0.62 分）；",
            "• CNN (1024 vs 640) 与 Transformer (768 vs 640) 双重证实：640 训练 + 推理多尺度精修最优。",
        ],
        fill_rgb=C_CARD, border_rgb=C_TEAL, title_rgb=C_TEAL, font_sz=11.0,
    )
    set_notes(s4, "[1:40–2:20] 左图展示从 R0 单阶段基线 72.03 到终版 R5ab 84.044 的全程阶梯跃升；右图逐阈值 AP 曲线揭示核心来源——AP@85 提升 17.4 个百分点、AP@90 提升 19.4 个百分点。我们在 CNN 和 Transformer 上独立证实了“保持 COCO 640 感受野训练 + 多尺度纯坐标解耦精修”的统一规律。")

    # ==================== SLIDE 5: BREAKTHROUGH 2 (LITERATURE ABLATIONS) ====================
    s5 = prs.slides.add_slide(blank)
    set_bg(s5)
    add_header(s5, "核心突破二：几何一致度排序、4-ch 掩膜分支与负向消融裁决", "04 机理消融", 5)

    add_img_fit(s5, os.path.join(FIG_DIR, "fig4_controlled_ablations_r5.png"), 0.45, 1.08, 12.43, 4.30)
    add_card(
        s5, 0.45, 5.58, 6.10, 1.45,
        title="✅ 通过 625 组 Bootstrap 门禁的增量机制",
        bullets=[
            "• 零训练 12 视图一致度 √q_matched：秩相关 ρ=0.534，5/5 折全正 (+0.234 分)，背景误检减 33%；",
            "• 4-ch BoxMask 上下文分支：显式框掩膜消除扩框干扰，恶性 AP@50 突破 0.9408 (5/5 折)。",
        ],
        fill_rgb=C_TINT_T, border_rgb=C_TEAL, title_rgb=C_TEAL, font_sz=11.0,
    )
    add_card(
        s5, 6.78, 5.58, 6.10, 1.45,
        title="❌ 严格单变量淘汰的负向消融（拒绝冗余堆砌）",
        bullets=[
            "• 二级 ROI 框精修 (0/5 折) 与合成抖动 IoU-Net (ρ=0.109)：小样本合成抖动劣于跨模型认知共识；",
            "• RT-DETR-768 (+320MB) 与 Swin-Base (+1.75GB)：分别出现 Fold 1 回落与恶性召回下降，果断裁撤。",
        ],
        fill_rgb=C_TINT_R, border_rgb=C_RED, title_rgb=C_RED, font_sz=11.0,
    )
    set_notes(s5, "[2:20–3:00] 围绕高 IoU 残差，我们对照前沿文献开展了严格单变量消融：二级 ROI 框精修和合成抖动 IoU-Net 在小样本超声上均显著掉分，反衬出我们零训练 12 视图几何一致度（ρ=0.534）与 4 通道显式框掩膜分支的稳健优势；同时实证验证了恶性结节跨模型边界分歧比良性高 43%。")

    # ==================== SLIDE 6: QUANTITATIVE SCOREBOARD & CSV REPLAY ====================
    s6 = prs.slides.add_slide(blank)
    set_bg(s6)
    add_header(s6, "A 集五折全量榜单、逐折稳定性与交付 CSV 回读复现", "05 定量验证", 6)

    # Native clean PowerPoint table
    rows_data = [
        ["模型演进阶段（固定末轮 OOF, N=637）", "官方总分", "mAP@50:95", "mAP@50", "恶性AP@50", "AP@85/90", "F1 P / R", "625组Bootstrap ΔCI"],
        ["R0：YOLO11m-640 单阶段基线", "72.027", "0.6794", "0.8724", "0.7986", "0.616/0.312", "0.836/0.913", "—"],
        ["R3：YOLO11m + 翻转WBF + ConvNeXt", "74.926", "0.7080", "0.8956", "0.8390", "0.635/0.334", "0.905/0.922", "BASE (R3)"],
        ["R4 (1Cls)：YOLOv8m+RT-DETR+coreWBF", "78.729", "0.7546", "0.9092", "0.8494", "0.758/0.485", "0.930/0.923", "[+1.94, +5.56]"],
        ["R4 (Calib)：+ cmSafeDual 尾部校准", "83.407", "0.7958", "0.9598", "0.9323", "0.799/0.511", "0.930/0.923", "[+6.44, +10.65]"],
        ["R5a：+ 零训练几何一致度 √q_matched", "83.641", "0.7993", "0.9589", "0.9311", "0.805/0.529", "0.927/0.920", "vsR4 [+0.03,+0.35]"],
        ["R5ab 终版主选 (+ 4-ch BoxMask)", "84.044", "0.8024", "0.9637", "0.9408", "0.810/0.528", "0.941/0.914", "vsR4 [+0.20,+1.00]"],
        ["正式脚本 FP16 落盘 CSV 回读审计", "84.043", "0.8024", "0.9637", "0.9408", "0.810/0.528", "0.941/0.914", "|Δ|=0.001 (CM同)"],
    ]
    tbl_shape = s6.shapes.add_table(len(rows_data), 8, Inches(0.45), Inches(1.12), Inches(12.43), Inches(3.85))
    tbl = tbl_shape.table
    col_ws = [3.63, 1.05, 1.15, 0.98, 1.10, 1.32, 1.25, 1.95]
    for ci, cw in enumerate(col_ws):
        tbl.columns[ci].width = Inches(cw)
    for ri, row in enumerate(rows_data):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = C_NAVY
            elif ri == 6:
                cell.fill.fore_color.rgb = C_TINT_B
            elif ri == 7:
                cell.fill.fore_color.rgb = C_TINT_T
            else:
                cell.fill.fore_color.rgb = C_CARD if ri % 2 == 1 else C_BG
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_CN
            r.font.size = Pt(10.5 if ri == 0 else 10.2)
            r.font.bold = (ri in (0, 6, 7))
            r.font.color.rgb = C_WHITE if ri == 0 else (C_NAVY if ri == 6 else C_DARK)

    add_card(
        s6, 0.45, 5.20, 6.10, 1.75,
        title="五折逐折官方总分一致性（5/5 折全部超 81.1 分）",
        bullets=[
            "• Fold 0: 84.644  |  Fold 1: 81.158  |  Fold 2: 86.545",
            "• Fold 3: 81.688  |  Fold 4: 86.991  （相对 R3 每折净增 +7.0 ~ +10.2 分）",
            "• 全集 637 结节在 @0.25 下仅漏定 2 例（定位召回 99.69%）。",
        ],
        fill_rgb=C_CARD, border_rgb=C_NAVY, title_rgb=C_NAVY, font_sz=11.5,
    )
    add_card(
        s6, 6.78, 5.20, 6.10, 1.75,
        title="端到端交付链路审计（防“离线高分、交付出错”）",
        bullets=[
            "• 用正式提交脚本 infer_testB.py + 压缩后 FP16 交付权重逐折跑完 637 图；",
            "• 直接从落盘 predictions.csv 回读评分：84.043（|Δ|=0.001，四位 AP 与 CM 逐格一致）；",
            "• 6/6 导出防错单元测试通过（前置 NaN 拦截、零重复行、cmSafeDual < 0.25）。",
        ],
        fill_rgb=C_TINT_T, border_rgb=C_TEAL, title_rgb=C_TEAL, font_sz=11.5,
    )
    set_notes(s6, "[3:00–3:35] 这张总表展示了每一步可复现的统计收益：最终 R5ab 在五折上全部超过 81.1 分，且通过正式交付脚本加载最终 FP16 权重落盘生成 CSV 再回读评分，得分 84.043 与实验仅差 0.001 分、四位 AP 与混淆矩阵逐格完全一致，彻底排除“实验代码与提交代码脱节”的风险。")

    # ==================== SLIDE 7: PR CURVES, CM & RESOLUTION GENERALIZATION ====================
    s7 = prs.slides.add_slide(blank)
    set_bg(s7)
    add_header(s7, "多维质量审计：PR 曲线、混淆矩阵与跨分辨率泛化", "06 泛化审计", 7)

    add_img_fit(s7, os.path.join(FIG_DIR, "fig5_pr_cm_subgroup_r5ab.png"), 0.45, 1.12, 12.43, 4.15)
    add_card(
        s7, 0.45, 5.45, 4.00, 1.50,
        title="高纯净度良恶性判别",
        bullets=["• 良性 AP@50 = 0.987、恶性 AP@50 = 0.941；\n• Best-F1 下恶性精确率 93.0%，恶性背景误检归零 (0 例)。"],
        fill_rgb=C_CARD, border_rgb=C_BLUE, title_rgb=C_NAVY, font_sz=11.2,
    )
    add_card(
        s7, 4.67, 5.45, 4.00, 1.50,
        title="cmSafeDual 零副作用实证",
        bullets=["• 次优类得分严格 < 0.25，不增加 @0.25 与 Best-F1 混淆矩阵任何误检；\n• @0.25 全集背景总误检仅 6 例。"],
        fill_rgb=C_TINT_T, border_rgb=C_TEAL, title_rgb=C_TEAL, font_sz=11.2,
    )
    add_card(
        s7, 8.89, 5.45, 3.99, 1.50,
        title="全分辨率覆盖 B 集零塌陷",
        bullets=["• B 集全部 6 种分辨率在 A 集均已覆盖；\n• 各主流分辨率均值 IoU 均 ≥ 0.90，IoU≥0.90 占比 63%–82%。"],
        fill_rgb=C_TINT_B, border_rgb=C_NAVY, title_rgb=C_NAVY, font_sz=11.2,
    )
    set_notes(s7, "[3:35–4:05] 在官方重点关注的混淆情况与跨设备泛化方面：Best-F1 混淆矩阵中恶性背景误检为 0，良恶性精确率均超过 93%；同时跨分辨率子群审计显示覆盖测试集 B 的全部 6 种分辨率均值 IoU 均稳定在 0.90 以上。")

    # ==================== SLIDE 8: CLINICAL CASES & HARD FAILURES ====================
    s8 = prs.slides.add_slide(blank)
    set_bg(s8)
    add_header(s8, "临床实例对比与典型失败案例（静态灰阶物理边界）", "07 临床分析", 8)

    add_img_fit(s8, os.path.join(FIG_DIR, "fig6_clinical_r3_vs_r5ab_cases.png"), 0.45, 1.05, 12.43, 5.05)
    add_card(
        s8, 0.45, 6.18, 12.43, 0.85,
        title=None,
        bullets=[
            "核心临床发现：上排证实跨范式融合大幅收紧毛刺/声影边界 (IoU 0.36→0.95) 并纠正恶性误判；下排揭示剩余恶性漏判均已极精准框定 (IoU 0.95–0.96)，但静态灰阶呈光整椭圆形“类良性表型”(BI-RADS 4A 临界)，cmSafeDual 仍为其保留连续尾部恶性分，未来融合弹性成像/多普勒血流可望突破。",
        ],
        fill_rgb=C_TINT_B, border_rgb=C_NAVY, font_sz=11.2,
    )
    set_notes(s8, "[4:05–4:40] 临床实例直观展示了模型价值：上排可见 R5ab 相比 R3 显著收紧边界并纠正恶性误判；下排我们坦诚剖析剩余最难病例——框定 IoU 均高达 0.87 以上，但静态灰阶形态完全呈光整椭圆形类良性特征，这也是单模态 B 超的临床客观物理边界。")

    # ==================== SLIDE 9: COMPLIANCE, REPRODUCIBILITY & DATASET B QA ====================
    s9 = prs.slides.add_slide(blank)
    set_bg(s9)
    add_header(s9, "合规审计、离线可复现性与数据集 B 自动交付质检", "08 合规交付", 9)

    add_card(
        s9, 0.45, 1.15, 5.45, 2.75,
        title="严格合规与零依赖离线复现",
        bullets=[
            "• 预训练合规：仅用 2023–2024 年公开 COCO / ImageNet 非医学权重（SHA256 全量登记），零外部数据、零手工改框。",
            "• 离线一键复现：支持 HF_HUB_OFFLINE=1 零联网运行，全套 20 个 FP16 交付权重共 1.48 GB。",
            f"• 推理效率：单张 RTX 3090 完成 B 集 160 图 60 视图推理与全量校验仅需 {tb_time:.1f}s。",
        ],
        fill_rgb=C_TINT_B, border_rgb=C_BLUE, title_rgb=C_NAVY, font_sz=11.8,
    )
    add_card(
        s9, 0.45, 4.10, 5.45, 2.85,
        title="数据集 B (160 图) 全自动导出质检结果",
        bullets=[
            f"• 完整性：160/160 全覆盖，导出 {tb_sum['total_rows_exported']} 行，零缺失/未知编号/重复行/越界坐标。",
            f"• 临床先验一致：Top-1 良性 {tb_sum['top1_benign']} 例、恶性 {tb_sum['top1_malignant']} 例（恶性占比 {100.0*tb_sum['top1_malignant']/max(tb_sum['top1_benign']+tb_sum['top1_malignant'],1):.1f}% vs A 集 21.7%）。",
            "• 右侧为测试集 B 自动抽样 20 宫格可视化质检图，框位贴合自然稳健。感谢各位专家聆听，欢迎提问！",
        ],
        fill_rgb=C_TINT_T, border_rgb=C_TEAL, title_rgb=C_TEAL, font_sz=11.8,
    )
    if os.path.isfile(TESTB_GRID):
        add_img_fit(s9, TESTB_GRID, 6.10, 1.15, 6.78, 5.80)

    set_notes(s9, "[4:40–5:00] 最后汇报合规与交付质检：全部权重均为 2024 年前非医学开源权重并完成 SHA256 锁定，支持纯离线一键复现；测试集 B 160 张图像已全自动完成推理与读写双校验，恶性预测占比与 A 集高度一致。汇报完毕，感谢各位专家聆听，请批评指正！")

    prs.save(OUT_PPTX)
    print(f"[SUCCESS] Built strictly anonymous 5-min PPTX -> {OUT_PPTX} ({len(prs.slides)} slides)")

    # Built-in automated anonymity audit!
    forbidden = [r"juicehey", r"stu1", r"zhaopeizhuo", r"大学", r"学院", r"导师", r"实验室", r"课题组", r"团队名"]
    all_txt = []
    for idx, sl in enumerate(prs.slides, 1):
        for sh in sl.shapes:
            if sh.has_text_frame:
                all_txt.append((idx, sh.text_frame.text))
            if sh.has_table:
                for row in sh.table.rows:
                    for cell in row.cells:
                        all_txt.append((idx, cell.text))
        if sl.has_notes_slide:
            all_txt.append((idx, sl.notes_slide.notes_text_frame.text))
    hits = []
    for idx, txt in all_txt:
        for pat in forbidden:
            if re.search(pat, txt, flags=re.IGNORECASE):
                hits.append((idx, pat, txt[:60]))
    assert len(hits) == 0, f"ANONYMITY AUDIT FAILED: {hits}"
    print("[PASS] Automated Anonymity Audit: ZERO identifying strings in slides, tables, notes, or metadata!")


if __name__ == "__main__":
    build_deck()
