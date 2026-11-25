#!/usr/bin/env python3
"""
Builds the editable 14-slide Nanchang Final Defense PPTX deck for
ISICDM 2026 Challenge 2 following nature-paper2ppt design & quality rules:
  - Methods (problem-to-solution) narrative arc
  - Conclusion-style slide titles, restrained Nature-style light aesthetic
  - Rich clinical ultrasound visuals (Fig 1, Fig 8, Fig 9) + vector architecture (Fig 3)
    + full quantitative ablation/statistical slides (Fig 2, Fig 4-7)
  - Native editable tables, exact Terminology Ledger consistency, zero AI-template phrases
  - Full Chinese speaker notes on every slide for an 8-10 minute defense
"""

import os
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path("/home/stu1/research/isicdm")
FIG_DIR = ROOT / "docs" / "figures"
ASSET_CROP_DIR = ROOT / "outputs" / "ppt_crops"
OUT_PPTX = ROOT / "docs" / "ISICDM2026_Challenge2_Defense_Slides_v90.pptx"

# Restrained Nature-style palette
C_BG = RGBColor(0xFF, 0xFF, 0xFF)
C_SOFT = RGBColor(0xF8, 0xFA, 0xFC)
C_NAVY = RGBColor(0x1B, 0x36, 0x5D)
C_TEAL = RGBColor(0x0D, 0x94, 0x88)
C_RED = RGBColor(0xDC, 0x26, 0x26)
C_INK = RGBColor(0x0F, 0x17, 0x2A)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
C_AMBER_BD = RGBColor(0xD9, 0x77, 0x06)
C_TEAL_BG = RGBColor(0xF0, 0xFD, 0xFA)
C_BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)

FONT_CN = "Microsoft YaHei"  # Cross-platform Office-safe CJK fallback on Windows/Mac/Linux
FONT_EN = "Arial"

# Stable layout guides (16:9 widescreen: 13.333 x 7.5 in)
SW, SH = 13.333, 7.5
ML, MR = 0.45, 0.45
CONTENT_W = SW - ML - MR  # 12.433 in
TITLE_Y = 0.24
LINE_Y = 0.88
FOOTER_Y = 7.12


def prepare_panel_crops():
    """Create crisp high-res panel crops where a single subpanel tells a focused story."""
    ASSET_CROP_DIR.mkdir(parents=True, exist_ok=True)
    # Crop Panel B (top-right) of fig5_negative_ablations.png for Slide 6 (Cluster-Max Pre-NMS)
    img5 = Image.open(FIG_DIR / "fig5_negative_ablations.png")
    w, h = img5.size
    crop_5b = img5.crop((int(w * 0.49), int(h * 0.045), w, int(h * 0.515)))
    crop_5b.save(ASSET_CROP_DIR / "fig5_panelB_prenms.png", dpi=(300, 300))

    # Crop Top-Left pair (Scenario 1 benign 44 dual-box) from fig8 for Slide 4 problem diagnosis
    img8 = Image.open(FIG_DIR / "fig8_prediction_effect_comparison.png")
    w8, h8 = img8.size
    crop_8_r0 = img8.crop((0, int(h8 * 0.055), int(w8 * 0.50), int(h8 * 0.505)))
    crop_8_r0.save(ASSET_CROP_DIR / "fig8_scen1_dualbox.png", dpi=(300, 300))


def set_slide_bg(slide, color=C_BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title_text, tag_text, slide_num, total_slides=14):
    # Top thin navy accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(SW), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    # Section tag (aligned cleanly to TITLE_Y baseline)
    tb_tag = slide.shapes.add_textbox(Inches(SW - MR - 2.6), Inches(TITLE_Y), Inches(2.6), Inches(0.32))
    tf_t = tb_tag.text_frame
    tf_t.word_wrap = False
    tf_t.margin_left = tf_t.margin_right = tf_t.margin_top = tf_t.margin_bottom = 0
    p_t = tf_t.paragraphs[0]
    p_t.alignment = PP_ALIGN.RIGHT
    r_t = p_t.add_run()
    r_t.text = tag_text
    r_t.font.name = FONT_CN
    r_t.font.size = Pt(10.5)
    r_t.font.bold = True
    r_t.font.color.rgb = C_TEAL

    # Conclusion-style title
    tb = slide.shapes.add_textbox(Inches(ML), Inches(TITLE_Y), Inches(CONTENT_W - 2.65), Inches(0.56))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title_text
    r.font.name = FONT_CN
    r.font.size = Pt(20)
    r.font.bold = True
    r.font.color.rgb = C_NAVY

    # Clean horizontal divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(ML), Inches(LINE_Y), Inches(CONTENT_W), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = C_BORDER
    line.line.fill.background()

    # Footer baseline
    tb_f = slide.shapes.add_textbox(Inches(ML), Inches(FOOTER_Y), Inches(9.5), Inches(0.26))
    tf_f = tb_f.text_frame
    tf_f.margin_left = tf_f.margin_right = tf_f.margin_top = tf_f.margin_bottom = 0
    pf = tf_f.paragraphs[0]
    rf = pf.add_run()
    rf.text = "ISICDM 2026 挑战赛赛道二：乳腺超声结节识别与良恶性分类  |  固定末轮权重 · 625 独立组 5 折验证"
    rf.font.name = FONT_CN
    rf.font.size = Pt(9.5)
    rf.font.color.rgb = C_MUTED

    tb_n = slide.shapes.add_textbox(Inches(SW - MR - 1.2), Inches(FOOTER_Y), Inches(1.2), Inches(0.26))
    tf_n = tb_n.text_frame
    tf_n.margin_left = tf_n.margin_right = tf_n.margin_top = tf_n.margin_bottom = 0
    pn = tf_n.paragraphs[0]
    pn.alignment = PP_ALIGN.RIGHT
    rn = pn.add_run()
    rn.text = f"{slide_num} / {total_slides}"
    rn.font.name = FONT_EN
    rn.font.size = Pt(10)
    rn.font.bold = True
    rn.font.color.rgb = C_NAVY


def add_picture_fit(slide, img_path, left, top, max_w, max_h, center_h=True, center_v=True):
    """Insert image preserving exact aspect ratio inside [left, top, max_w, max_h]."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ar = iw / float(ih)
    box_ar = max_w / float(max_h)
    if ar >= box_ar:
        w = max_w
        h = w / ar
    else:
        h = max_h
        w = h * ar
    x = left + (max_w - w) / 2.0 if center_h else left
    y = top + (max_h - h) / 2.0 if center_v else top
    pic = slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    return pic, (x, y, w, h)


def add_strip(slide, text, left, top, width, height, bg_color=C_SOFT, border_color=C_BORDER, font_size=11.5, bold_prefix=None):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = bg_color
    box.line.color.rgb = border_color
    box.line.width = Pt(1.0)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.14)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.05)
    tf.margin_bottom = Inches(0.05)
    p = tf.paragraphs[0]
    if bold_prefix:
        r0 = p.add_run()
        r0.text = bold_prefix
        r0.font.name = FONT_CN
        r0.font.size = Pt(font_size)
        r0.font.bold = True
        r0.font.color.rgb = C_NAVY
    r = p.add_run()
    r.text = text
    r.font.name = FONT_CN
    r.font.size = Pt(font_size)
    r.font.color.rgb = C_INK
    return box


def add_bullets(slide, items, left, top, width, height, font_size=13, space_after=8):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run()
            r1.text = "• " + lead
            r1.font.name = FONT_CN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = C_NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_CN
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = C_INK
        else:
            r = p.add_run()
            r.text = "• " + item
            r.font.name = FONT_CN
            r.font.size = Pt(font_size)
            r.font.color.rgb = C_INK
    return tb


def set_notes(slide, text):
    notes = slide.notes_slide
    tf = notes.notes_text_frame
    tf.text = text


def style_table_cell(cell, text, font_size=10.5, bold=False, color=C_INK, bg=None, align=PP_ALIGN.CENTER):
    if bg is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.06)
    cell.margin_right = Inches(0.06)
    cell.margin_top = Inches(0.04)
    cell.margin_bottom = Inches(0.04)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_CN
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color


def build_deck():
    prepare_panel_crops()
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    blank = prs.slide_layouts[6]

    # ================================================================
    # Slide 1: Cover Slide (Dominant Typographic + Clinical Visual)
    # ================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, C_BG)
    # Left solid navy spine accent
    spine = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.32), Inches(SH))
    spine.fill.solid(); spine.fill.fore_color.rgb = C_NAVY; spine.line.fill.background()
    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.32), Inches(0), Inches(0.08), Inches(SH))
    accent.fill.solid(); accent.fill.fore_color.rgb = C_TEAL; accent.line.fill.background()

    # Competition label
    tb_c = s1.shapes.add_textbox(Inches(0.85), Inches(0.85), Inches(7.8), Inches(0.4))
    p = tb_c.text_frame.paragraphs[0]
    r = p.add_run(); r.text = "ISICDM 2026 挑战赛赛道二 · 决赛答辩汇报（90% 预演版）"
    r.font.name = FONT_CN; r.font.size = Pt(14); r.font.bold = True; r.font.color.rgb = C_TEAL

    # Main title
    tb_m = s1.shapes.add_textbox(Inches(0.85), Inches(1.42), Inches(7.4), Inches(2.2))
    tf = tb_m.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "物理对称驱动的两阶段解耦与\nCluster-Max Pre-NMS 连续分融合\n乳腺超声结节识别分类方法"
    r.font.name = FONT_CN; r.font.size = Pt(28); r.font.bold = True; r.font.color.rgb = C_NAVY

    # Subtitle / Core metric highlight
    tb_s = s1.shapes.add_textbox(Inches(0.85), Inches(3.95), Inches(7.1), Inches(1.2))
    tf = tb_s.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "A 集 5 折折外主选（严格固定末轮权重，N = 637 / 625 独立组）：\nmAP@50 = 0.8917  |  mAP@50:95 = 0.7059  |  恶性 AP@50 = 0.8356\n同等 88.4% 恶性召回下，假阳性由 47 降至 21（-55.3%，McNemar p = 3.03×10⁻⁶）"
    r.font.name = FONT_CN; r.font.size = Pt(13); r.font.color.rgb = C_INK

    # Compliance & date strip
    add_strip(s1, "严格遵守官方红线：零外部训练数据 · 零医学预训练权重 · 逐文件 SHA256 合规审计  |  2026 年 12 月 · 南昌",
              0.85, 5.75, 7.2, 0.62, bg_color=C_SOFT, border_color=C_BORDER, font_size=11)

    # Right dominant visual: clinical R0 vs R3 preview crop
    add_picture_fit(s1, FIG_DIR / "fig8_prediction_effect_comparison.png", 8.25, 0.75, 4.75, 6.0)
    tb_cap = s1.shapes.add_textbox(Inches(8.25), Inches(6.75), Inches(4.75), Inches(0.35))
    p = tb_cap.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = "图：R0 双框基线与 R3 严格单框输出临床效果对比（详见 P10）"
    r.font.name = FONT_CN; r.font.size = Pt(9.5); r.font.color.rgb = C_MUTED

    set_notes(s1, "各位评委老师好！今天汇报我们团队在 ISICDM 2026 赛道二《乳腺超声结节识别与良恶性分类》中的算法方案。我们在严格遵守零外部数据、零医学预训练权重红线的前提下，提出物理对称驱动的两阶段解耦与 Cluster-Max Pre-NMS 连续分融合框架，在严格固定末轮权重验证下取得 mAP@50 0.8917、mAP@50:95 0.7059，在同等恶性召回下将恶性假阳性削减 55.3%。")

    # ================================================================
    # Slide 2: Clinical Visual Diversity (Figure-Dominant)
    # ================================================================
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2)
    add_header(s2, "多厂商异构界面伪影与 BI-RADS 形态重叠构成核心临床难点", "01 临床数据探查", 2)
    add_picture_fit(s2, FIG_DIR / "fig1_clinical_dataset_gallery.png", ML, 0.96, CONTENT_W, 5.25)
    add_strip(
        s2,
        "涵盖至少 5 家超声设备与 9 种分辨率，四周含 25–45% 黑色 UI 与测量游标；二维超声表皮至胸壁方向固定，垂直翻转与 90° 旋转破坏后方声影物理规律（全程禁用），水平翻转严格合法。",
        ML, 6.28, CONTENT_W, 0.72, bg_color=C_BLUE_BG, border_color=C_NAVY, font_size=11.5, bold_prefix="临床与物理洞察："
    )
    set_notes(s2, "先看真实临床超声图像。数据集 A 共 637 张图、499 良性、138 恶性。上排展示四类主流厂商设备全图，分辨率横跨 768×576 到 1552×873，伴有大面积 UI 侧栏、游标和灰阶伪彩 LUT。下排展示典型 BI-RADS 形态谱系：良性多呈横向椭圆伴后方回声增强，典型恶性呈纵径大于横径伴后方声影，但病灶面积跨度达两个数量级。后方声影的方向性决定了垂直翻转和 90° 旋转违背声学物理规律，全程禁用，仅保留水平翻转。")

    # ================================================================
    # Slide 3: Statistical EDA + Homologous Split + Compliance Table
    # ================================================================
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3)
    add_header(s3, "625 独立组 5 折划分与逐文件非医学权重审计筑牢可信基线", "01 验证与合规", 3)
    add_picture_fit(s3, FIG_DIR / "fig2_eda_data_profile.png", ML, 1.00, CONTENT_W, 3.35)

    # Bottom compact compliance table (native editable!)
    tbl_shape = s3.shapes.add_table(4, 5, Inches(ML), Inches(4.52), Inches(CONTENT_W), Inches(2.42))
    tbl = tbl_shape.table
    col_ws = [2.1, 3.1, 1.85, 2.2, 3.18]
    for i, cw in enumerate(col_ws):
        tbl.columns[i].width = Inches(cw)
    headers = ["阶段与角色", "开源非医学初始权重", "公开/提交日", "非医学预训练源", "SHA256 前 16 位及采纳状态"]
    for j, h in enumerate(headers):
        style_table_cell(tbl.cell(0, j), h, font_size=10.5, bold=True, color=C_BG, bg=C_NAVY)
    rows_comp = [
        ["Stage 1 主选检测器", "yolo11m.pt (Ultralytics v8.3.0)", "2024-09-30", "MS COCO 2017", "d5ffc1a674953a08 · 主选采纳（固定 80ep last.pt）"],
        ["Stage 2 主选分类器", "convnext_small.fb_in22k_ft_in1k_384", "2023-03-31*", "ImageNet-22K→1K", "17e4aa3c6ba437a7 · 主选采纳（固定 25ep EMA）"],
        ["Stage 2 消融对照", "SwinB-384 / DINOv2-B/14", "2021-03 / 2023-09", "IN22K→1K / LVD-142M", "7ff88869... / c24ecfb4... · 对照留档未入主选"],
    ]
    for i, rdata in enumerate(rows_comp, start=1):
        bg = C_TEAL_BG if i <= 2 else C_SOFT
        for j, val in enumerate(rdata):
            style_table_cell(tbl.cell(i, j), val, font_size=10.0, bold=(j == 0), bg=bg, align=PP_ALIGN.LEFT if j in (1, 4) else PP_ALIGN.CENTER)

    set_notes(s3, "数据治理与合规层面我们严守三条底线：第一，通过像素 MD5 与深度特征检索加目视复核，查出 11 组共 23 张精确重复或疑似同源图像，全部锁定在同一折内构成 625 独立组 5 折分层划分；同时诚实说明因缺少患者 ID，验证口径界定为按重复或疑似同源图像分组验证。第二，全面采用固定训练轮数（Stage 1 固定 80 轮用 last.pt，Stage 2 固定 25 轮用末轮 EMA），消除首轮 best.pt 引入的选轮乐观偏差。第三，全部权重均为开赛前公开的非医学权重并逐文件登记 SHA256。")

    # ================================================================
    # Slide 4: Problem Diagnosis (Error Decomposition + Visual Proof)
    # ================================================================
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4)
    add_header(s4, "误差三分解定位核心瓶颈：87.5% 恶性漏检源于分类错分与双框押注", "02 问题诊断", 4)

    # Left column: native diagnostic table + 3 sharp bullets
    tbl_d = s4.shapes.add_table(5, 3, Inches(ML), Inches(1.12), Inches(6.05), Inches(2.65)).table
    for i, cw in enumerate([2.35, 1.55, 2.15]):
        tbl_d.columns[i].width = Inches(cw)
    for j, h in enumerate(["基线 R0 (640 last.pt) 诊断项", "实测数值 (@0.25)", "指向的算法改进"]):
        style_table_cell(tbl_d.cell(0, j), h, font_size=10.5, bold=True, color=C_BG, bg=C_NAVY)
    diag_rows = [
        ["全集定位覆盖率 (IoU≥0.50)", "631 / 637 (99.1%)", "Stage 1 定位已强，无需换重型检测器"],
        ["恶性漏检分解 (FN = 16)", "14 分类错 / 2 漏定位", "87.5% 漏检来自高 IoU 框错分为良性"],
        ["恶性假阳性 (FP = 47)", "47 例（Precision 72.2%）", "类内 NMS 叠画双框造成大量误报"],
        ["1 对 1 首框恶性 TP", "仅 115 / 138", "其余 7 例全靠同位双框押注凑齐 122"],
    ]
    for i, rd in enumerate(diag_rows, 1):
        bg = C_SOFT if i % 2 == 1 else C_BG
        for j, v in enumerate(rd):
            style_table_cell(tbl_d.cell(i, j), v, font_size=10.2, bold=(j == 1), color=(C_RED if j == 1 and i >= 2 else C_INK), bg=bg, align=PP_ALIGN.LEFT if j != 1 else PP_ALIGN.CENTER)

    add_bullets(s4, [
        ("核心判断：", "单一检测器同时兼顾全图定位与微细纹理判别存在表示冲突。"),
        ("解耦思路：", "Stage 1 专注全局定位与粗判，Stage 2 专注局部高分辨率纹理精判。"),
        ("单框约束：", "强制每框单类输出，彻底杜绝同一结节同时报良性与恶性的临床歧义。"),
    ], ML, 4.02, 6.05, 2.85, font_size=12.5, space_after=10)

    # Right column: real clinical proof crop (benign 44 R0 dual-box vs R3 single-box)
    add_picture_fit(s4, ASSET_CROP_DIR / "fig8_scen1_dualbox.png", 6.72, 1.10, 6.15, 4.65)
    add_strip(s4, "左图 R0 对同一良性结节同时输出 Mal 0.81 与 Ben 0.38 双框触发假阳性；右图 R3 融合后输出清晰单一良性框（Ben 0.68，IoU = 0.83）。",
              6.72, 5.88, 6.15, 1.02, bg_color=C_AMBER_BG, border_color=C_AMBER_BD, font_size=11, bold_prefix="实景例证：")

    set_notes(s4, "为什么一定要做两阶段解耦？我们用严格固定轮数的基线 R0 做了误差三分解：全集定位覆盖率已超 99%，但在 16 例恶性漏检中有 14 例（87.5%）已经框准了病灶，仅仅是分类错判为良性；同时 R0 的类内 NMS 允许在同一结节叠画良/恶双框，导致 47 例恶性假阳性——右侧真实超声图直观展示了 benign (44) 中 R0 同时报出 0.81 恶性和 0.38 良性双框的矛盾现象。更关键的是，按 1 对 1 首框匹配口径，R0 仅清晰检出 115 例恶性，其余 7 例全靠双框押注才凑齐 122 例。")

    # ================================================================
    # Slide 5: Overall Architecture (Process-Wide Full-Width Vector)
    # ================================================================
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5)
    add_header(s5, "物理对称驱动的两阶段解耦与零调参连续分融合总体架构", "03 方法总览", 5)
    add_picture_fit(s5, FIG_DIR / "fig3_architecture_pipeline.png", ML, 1.02, CONTENT_W, 5.05)
    add_strip(
        s5,
        "① 原图+水平翻转双视图检测（last.pt）→ ② Cluster-Max Pre-NMS 恢复连续恶性分 → ③ 多视图 WBF 框融合（OOF 2-View / 测试集 B 10-View）→ ④ Tight 1.20× Letterbox ConvNeXt-S 精判 → ⑤ 零调参 50/50 融合与严格单框单类输出。",
        ML, 6.18, CONTENT_W, 0.80, bg_color=C_TEAL_BG, border_color=C_TEAL, font_size=11.2, bold_prefix="全链路五步："
    )
    set_notes(s5, "这是我们方法的完整矢量架构图。浅蓝色框代表合规的非医学预训练骨干，深青色框代表我们提出的两项零额外训练参数核心模块：Cluster-Max Pre-NMS 跨锚框两类连续概率重建与物理对称多视图 WBF。Stage 2 采用 1.20× 紧凑 Letterbox 裁剪送入固定 25 轮 EMA 的 ConvNeXt-Small，最后与全局分支执行零调参 50/50 等权融合，全程不在验证折调参，杜绝过拟合。")

    # ================================================================
    # Slide 6: Innovation 1 — Cluster-Max Pre-NMS (Mechanism + Panel B)
    # ================================================================
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6)
    add_header(s6, "创新一：Cluster-Max Pre-NMS 消除 92.9% 二值概率塌缩", "03 核心创新", 6)

    # Left: clean mechanism steps + exact equation box
    add_bullets(s6, [
        ("问题发现（后 NMS 二值塌缩）：", "传统融合取 NMS 后置信度算 c1/(c0+c1)，848/913（92.9%）候选框仅剩单类分数，退化为 0 或 1 脉冲，局部分类器难以纠偏。"),
        ("陷阱排查（单锚框为何退化）：", "YOLO11 采用独立类 BCE，相邻锚框存在良/恶分化，仅取单个最高分锚框反而使 mAP@50 由 0.8693 降至 0.8549。"),
        ("解决方案（跨锚框簇最大聚合）：", "在 NMS 前收集与保留框 IoU ≥ 0.55 的原始锚框簇，分别取两类最大原始概率归一化。"),
    ], ML, 1.08, 6.15, 3.45, font_size=12.5, space_after=10)

    # Clean formula highlight box
    eq_box = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(ML), Inches(4.65), Inches(6.15), Inches(1.15))
    eq_box.adjustments[0] = 0.08
    eq_box.fill.solid(); eq_box.fill.fore_color.rgb = C_NAVY; eq_box.line.fill.background()
    tf_e = eq_box.text_frame; tf_e.word_wrap = True; tf_e.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_e = tf_e.paragraphs[0]; p_e.alignment = PP_ALIGN.CENTER
    r_e = p_e.add_run()
    r_e.text = "p̃₀(k) = max_{a∈C_k} p₀ʳᵃʷ(a),   p̃₁(k) = max_{a∈C_k} p₁ʳᵃʷ(a)\np_detᶜˡ(k) = p̃₁(k) / (p̃₀(k) + p̃₁(k) + ε)"
    r_e.font.name = FONT_EN; r_e.font.size = Pt(13.5); r_e.font.bold = True; r_e.font.color.rgb = C_BG

    add_strip(s6, "二值退化框 848/913 → 0/913；同框检测器 PR-AUC 0.8252 → 0.8996；翻转审计改对 6 例、改错 2 例，严格单框首次全面反超双框 R0。",
              ML, 5.95, 6.15, 1.00, bg_color=C_TEAL_BG, border_color=C_TEAL, font_size=11.2, bold_prefix="实测收益：")

    # Right: focused high-res Panel B crop
    add_picture_fit(s6, ASSET_CROP_DIR / "fig5_panelB_prenms.png", 6.80, 1.05, 6.08, 5.90)

    set_notes(s6, "第一项核心创新源自对融合输入的逐框诊断。我们统计发现传统 NMS 后有 848/913 个框的检测器概率退化成非 0 即 1，在等权融合里几乎锁死了类别。更有意思的是，只取单一代表锚框的 NMS 前分数反而掉了 1.4 个点，原因是 YOLO11 独立类 BCE 让相邻竞争锚框出现了类别分化。改为在 IoU ≥ 0.55 的原始锚框簇中分别取两类最大值后，二值框彻底归零，同框检测器 PR-AUC 从 0.825 跃升到 0.900，在严格每框单类下首次全面超越原始双框基线。")

    # ================================================================
    # Slide 7: Innovation 2 — fliplr WBF & Pipeline Progression
    # ================================================================
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7)
    add_header(s7, "创新二：零重训水平翻转 WBF 5/5 折一致提分，精准滤除 96.3% 背景噪声", "03 核心创新", 7)
    add_picture_fit(s7, FIG_DIR / "fig4_pipeline_progression.png", ML, 0.98, CONTENT_W, 4.95)
    add_strip(
        s7,
        "单独评估 fliplr 2-View WBF（R2→R3）：5/5 折全正，ΔmAP@50:95 = +0.0239（625 组 Bootstrap 95% CI [+0.0115, +0.0344]），配对 IoU +272/-170，修复 4 例（改错 0 例）；WBF 单视图审计证实 207/215（96.3%）单视图框为背景噪声。诚实披露：相对双框 R0 为 4/5 折正（Fold 4 略低）。",
        ML, 6.02, CONTENT_W, 0.98, bg_color=C_SOFT, border_color=C_BORDER, font_size=11.0, bold_prefix="统计与机理验证："
    )
    set_notes(s7, "第二项核心创新利用乳腺超声水平镜像对称性，零重训引入原图+水平翻转 2-View WBF 框融合。相比无翻转的 R2，三项 AP 在全部 5 折上 5/5 提升，625 独立组 3000 次配对 Bootstrap 显示 mAP@50:95 增量 95% CI 为 +0.0115 到 +0.0344。针对 WBF 视图平均是否会压低弱恶性病灶得分的担忧，我们审计了全部 215 个仅单视图出现的框，发现 96.3%（207 个）是纯背景虚警，所有真恶性均在双视图共识中检出。同时我们在右图诚实标出 Fold 4 上 R0 双框 AP 略高的例外。")

    # ================================================================
    # Slide 8: Main Results & Statistical Table (Comparison)
    # ================================================================
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8)
    add_header(s8, "严格固定末轮口径全指标领先，625 组 Bootstrap 与 McNemar 显著验证", "04 核心结果", 8)

    # Top native Table 2 (Main Progression)
    t_main = s8.shapes.add_table(5, 8, Inches(ML), Inches(1.04), Inches(CONTENT_W), Inches(2.90)).table
    ws_m = [2.65, 1.55, 1.55, 1.55, 1.35, 1.35, 1.30, 1.13]
    for i, cw in enumerate(ws_m):
        t_main.columns[i].width = Inches(cw)
    h_m = ["方案（固定 80ep last.pt / 25ep EMA）", "mAP@50\n(5 折均值±SD)", "mAP@50:95\n(5 折均值±SD)", "恶性 AP@50\n(5 折均值±SD)", "mAP@75\n/ @90", "恶性 P / R\n(@0.25)", "恶性 TP/FP/FN\n(@0.25)", "首框 TP /\n错判数"]
    for j, h in enumerate(h_m):
        style_table_cell(t_main.cell(0, j), h, font_size=9.6, bold=True, color=C_BG, bg=C_NAVY)
    rows_m = [
        ["R0: YOLO11m-640 原始（双框）", "0.8688\n(0.8775±0.0177)", "0.6771\n(0.6902±0.0465)", "0.7956\n(0.8105±0.0374)", "0.8209 /\n0.3126", "0.7219 /\n0.8841", "122 / 47 / 16", "115 / 47"],
        ["R1: + 类无关 NMS (0.55)", "0.8364\n(0.8459±0.0111)", "0.6555\n(0.6676±0.0368)", "0.7487\n(0.7675±0.0256)", "0.7965 /\n0.3054", "0.7823 /\n0.8333", "115 / 32 / 23", "115 / 47"],
        ["R2: + Cluster-Max & ConvNeXt-S", "0.8775\n(0.8848±0.0100)", "0.6820\n(0.6923±0.0376)", "0.8078\n(0.8220±0.0269)", "0.8279 /\n0.3154", "0.8571 /\n0.8696", "120 / 20 / 18", "120 / 34"],
        ["★ R3 主选: + fliplr 2-View WBF", "0.8917\n(0.8986±0.0113)", "0.7059\n(0.7166±0.0293)", "0.8356\n(0.8438±0.0267)", "0.8400 /\n0.3379", "0.8531 /\n0.8841", "122 / 21 / 16", "122 / 31"],
    ]
    for i, rd in enumerate(rows_m, 1):
        bg = C_TEAL_BG if i == 4 else (C_SOFT if i % 2 == 1 else C_BG)
        for j, v in enumerate(rd):
            style_table_cell(t_main.cell(i, j), v, font_size=9.6, bold=(i == 4 and j in (0, 1, 2, 3, 6, 7)), color=(C_NAVY if i == 4 else C_INK), bg=bg, align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)

    # Bottom native Table 3 (625-Group Bootstrap + McNemar)
    tb_sub = s8.shapes.add_textbox(Inches(ML), Inches(4.08), Inches(CONTENT_W), Inches(0.32))
    p = tb_sub.text_frame.paragraphs[0]
    r = p.add_run(); r.text = "可复现 625 独立组分层配对 Bootstrap（B = 3,000, seed = 2026）与 @0.25 精确 McNemar 检验（src/stat_inference.py）"
    r.font.name = FONT_CN; r.font.size = Pt(11); r.font.bold = True; r.font.color.rgb = C_NAVY

    t_stat = s8.shapes.add_table(4, 6, Inches(ML), Inches(4.42), Inches(CONTENT_W), Inches(2.05)).table
    ws_s = [1.85, 2.25, 2.25, 2.25, 1.90, 1.93]
    for i, cw in enumerate(ws_s):
        t_stat.columns[i].width = Inches(cw)
    h_s = ["配对比较", "ΔmAP@50 (95% CI, p)", "ΔmAP@50:95 (95% CI, p)", "ΔMalAP@50 (95% CI, p)", "病灶首框正确率翻转", "含恶性 FP 图像翻转"]
    for j, h in enumerate(h_s):
        style_table_cell(t_stat.cell(0, j), h, font_size=9.5, bold=True, color=C_BG, bg=C_NAVY)
    rows_s = [
        ["R0 → R3 (vs 双框)", "+0.0229 [+0.0042,+0.0421]\n(p = 0.0160)", "+0.0289 [+0.0120,+0.0434]\n(p = 0.0013)", "+0.0400 [+0.0005,+0.0698]\n(p = 0.0480)", "+18 修 / -1 破\n(p = 7.63×10⁻⁵)", "-26 消 / +2 增\n(p = 3.03×10⁻⁶)"],
        ["R1 → R3 (vs 单框)", "+0.0553 [+0.0312,+0.0751]\n(p < 0.0003)", "+0.0505 [+0.0325,+0.0667]\n(p < 0.0003)", "+0.0869 [+0.0429,+0.1191]\n(p < 0.0003)", "+19 修 / -1 破\n(p = 4.01×10⁻⁵)", "-13 消 / +3 增\n(p = 0.0213)"],
        ["R2 → R3 (vs 无翻转)", "+0.0142 [+0.0021,+0.0253]\n(p = 0.0147)", "+0.0239 [+0.0115,+0.0344]\n(p < 0.0003)", "+0.0278 [+0.0019,+0.0432]\n(p = 0.0227)", "+4 修 / -0 破\n(p = 0.125)", "-1 消 / +2 增\n(p = 1.000)"],
    ]
    for i, rd in enumerate(rows_s, 1):
        bg = C_SOFT if i % 2 == 1 else C_BG
        for j, v in enumerate(rd):
            style_table_cell(t_stat.cell(i, j), v, font_size=9.3, bold=(j == 0 or (i == 1 and j >= 4)), color=(C_RED if (i == 1 and j == 5) else C_INK), bg=bg)

    add_strip(s8, "三套口径严格拆清：AP 基于 conf ≥ 0.001 (max_det=100)；P/R 与混淆矩阵固定 conf ≥ 0.25 (IoU ≥ 0.50)；类别切分固定 p_fuse ≥ 0.50。",
              ML, 6.55, CONTENT_W, 0.45, bg_color=C_SOFT, border_color=C_BORDER, font_size=10.2)

    set_notes(s8, "这一页汇总了严格无选轮泄露协议下的主表与统计推断。为消除聚合歧义，我们同步报告 Pooled OOF 和 5 折均值±标准差。对比双框原版 R0，R3 在三项 AP 上的 625 独立组 Bootstrap 95% 置信区间全部严格大于零，5 折标准差明显更小；在固定工作点 0.25 下，病灶首框正确率净修复 +18/-1（p = 7.63×10⁻⁵），恶性假阳性图像数净削减 -26/+2（p = 3.03×10⁻⁶）。")

    # ================================================================
    # Slide 9: PR Curves & Exact Confusion Matrix (Figure-Dominant)
    # ================================================================
    s9 = prs.slides.add_slide(blank)
    set_slide_bg(s9)
    add_header(s9, "恶性 PR 曲线全召回区间包络基线，匹配病灶分类准确率达 95.09%", "04 判别与混淆矩阵", 9)
    add_picture_fit(s9, FIG_DIR / "fig6_pr_curves_and_cm.png", ML, 1.04, CONTENT_W, 4.78)
    add_strip(
        s9,
        "恶性精确率 85.31% [Wilson 95% CI 78.59%–90.19%]，恶性召回率 88.41% [81.99%–92.74%]；匹配病灶分类准确率 601/632 = 95.09% [93.12%–96.52%]，全量标注病灶定位且分类正确率 601/637 = 94.35%。",
        ML, 6.00, CONTENT_W, 0.96, bg_color=C_TEAL_BG, border_color=C_TEAL, font_size=11.5, bold_prefix="赛题核心指标（@0.25）："
    )
    set_notes(s9, "对照官方赛题重点考察的恶性 AP、恶性召回率与混淆矩阵：左图恶性 PR 曲线显示 R3 主选在整个召回区间全面包络 R0 与 R2；右图 3×3 混淆矩阵显示全部 637 个病灶中 601 个定位且分类正确，仅 5 例漏定位、11 例背景误检，匹配病灶分类准确率达到 95.09%。")

    # ================================================================
    # Slide 10: Clinical Visual Prediction Effects (R0 vs R3!)
    # ================================================================
    s10 = prs.slides.add_slide(blank)
    set_slide_bg(s10)
    add_header(s10, "临床预测效果实景对比：消除双框冲突与误报，救回 Q1 微小恶性", "05 临床效果图", 10)
    add_picture_fit(s10, FIG_DIR / "fig8_prediction_effect_comparison.png", ML, 0.94, CONTENT_W, 5.45)
    add_strip(
        s10,
        "左上 benign (44) 与右下 benign (196)：消除 R0 恶性占优双框假阳性；右上 malignant (41)：化解良/恶双框冲突；左下 malignant (14)：将面积仅 6,643 px² 的 Q1 微小恶性从 0.87 良性错判成功逆转。",
        ML, 6.44, CONTENT_W, 0.62, bg_color=C_BLUE_BG, border_color=C_NAVY, font_size=10.8, bold_prefix="逐景解读："
    )
    set_notes(s10, "为了让大家更直观地感受模型在临床阅片上的实际效果，这一页展示四组 R0 原版（每组左图）与 R3 主选（每组右图）的真实检测对比。可以看到，R0 频繁出现红蓝双框叠画、甚至良性结节上恶性框分更高的误报；而 R3 不仅彻底清除了双框冲突，还将左下角 Q1 微小恶性病灶 malignant (14) 从 R0 的 0.87 良性漏判精准逆转为恶性真阳性。")

    # ================================================================
    # Slide 11: Negative Ablations (Figure-Dominant)
    # ================================================================
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11)
    add_header(s11, "五项受控负向消融印证‘少即是多’，果断剪枝无效复杂度", "06 受控消融", 11)
    add_picture_fit(s11, FIG_DIR / "fig5_negative_ablations.png", ML, 0.94, CONTENT_W, 5.42)
    add_strip(
        s11,
        "全部经 5 折受控实验剪枝：① 1.80× 下扩框未超 Tight；② 拼接 log(AR) 反而退化；③ pos_weight=sqrt 导致 5/5 折回退；④ 1024 分辨率在 mAP@90 崩塌 -0.085 且小病灶配对 IoU +54/-78；⑤ 双骨干（SwinB/DINOv2）融合未超单一 ConvNeXt-S。",
        ML, 6.42, CONTENT_W, 0.64, bg_color=C_SOFT, border_color=C_BORDER, font_size=10.6, bold_prefix="剪枝清单："
    )
    set_notes(s11, "科研竞赛中，知道什么不该做同样关键。我们没有盲目堆模型，而是对五个直觉合理的想法做了严格单变量 5 折对照：1.80 倍向下扩框、拼接像素宽高比、正类加权、1024 高分辨率以及 SwinB/DINOv2 双骨干集成。结果证明在小样本超声数据上，1024 导致 mAP@90 暴跌 8.5 个百分点，pos_weight=sqrt 让 5/5 折全部回退，双骨干也未能超越单一 ConvNeXt-Small。我们全部用数据果断剪枝，保持主选方案极致精炼。")

    # ================================================================
    # Slide 12: Subgroup Robustness & Engineering Replay
    # ================================================================
    s12 = prs.slides.add_slide(blank)
    set_slide_bg(s12)
    add_header(s12, "5/5 分辨率桶与 4/4 病灶尺度分位全面正收益，工程链路完全复现", "06 稳健性与工程", 12)
    add_picture_fit(s12, FIG_DIR / "fig7_subgroup_audit.png", ML, 1.00, CONTENT_W, 4.70)
    add_strip(
        s12,
        "跨设备跨尺度不偏科：在全部 5 个分辨率桶与 4 个病灶面积分位上均为正 ΔAP（Q1 小病灶 mAP@50:95 +0.057、MalAP@50 +0.060；标注 * 子组样本较小，看重全局方向一致）。\n工程交付复现：正式提交脚本 infer_testB.py 完成 637 图磁盘 .txt 回读复算（0.8917 / 0.7056，误差 ≤ 0.0003），并通过过滤前 NaN/有限性单元测试。",
        ML, 5.82, CONTENT_W, 1.18, bg_color=C_TEAL_BG, border_color=C_TEAL, font_size=11.0, bold_prefix="泛化与复现验证："
    )
    set_notes(s12, "进一步拆解子组稳健性：无论按 5 个分辨率桶还是 4 个病灶面积四分位划分，R3 相对 R0 全部取得正向 ΔAP 提升，尤其在最难的 Q1 小病灶上 mAP@50:95 提升 +0.057。工程侧，我们将正式提交程序限制为单折回放全部 637 图并从磁盘回读 txt 打分，实现 0.8917 / 0.7056 的近乎零误差复现，并加固了过滤前有限性校验单测。")

    # ================================================================
    # Slide 13: Clinical Error Boundary (Benign-Mimicking Malignant FNs)
    # ================================================================
    s13 = prs.slides.add_slide(blank)
    set_slide_bg(s13)
    add_header(s13, "临床深层复盘：残余 15 例共同漏检呈典型良性表型，触及静态 B 超边界", "07 临床边界分析", 13)
    add_picture_fit(s13, FIG_DIR / "fig9_clinical_error_boundary.png", ML, 0.94, CONTENT_W, 5.38)
    add_strip(
        s13,
        "残余 16 例恶性漏检中 15 例已获精准定位（14/15 例 IoU = 0.78–0.97），但两阶段共同判良（p_fuse ≤ 0.415）；下排实拍可见光滑横向椭圆与明亮后方回声增强——属典型良性表型恶性癌（黏液癌/髓样癌/三阴性癌），临床需 CDFI/弹性成像鉴别，合理解释为何应适时冻结模型。",
        ML, 6.38, CONTENT_W, 0.68, bg_color=C_AMBER_BG, border_color=C_AMBER_BD, font_size=10.6, bold_prefix="临床归因："
    )
    set_notes(s13, "最后来看我们对剩余误差的深度临床复盘。上排展示了 Stage 2 如何通过局部边缘侵袭救回 Stage 1 错判；而下排聚焦剩余的 15 例两阶段共同漏检恶性结节——它们几乎全部框得非常准，IoU 达 0.78 到 0.97，但声像图呈现典型的光滑横椭圆加后方回声增强，正是临床上最容易酷似纤维腺瘤的黏液癌、髓样癌或三阴性癌，在单模态静态灰阶 B 超上已触及物理鉴别极限，需要多普勒血流或弹性成像辅助。这一临床发现让我们理性选择在 A 集上适时冻结模型，避免盲目调阈值引发海量误报。")

    # ================================================================
    # Slide 14: Limitations, Dataset B Plan & Summary (Open Discussion)
    # ================================================================
    s14 = prs.slides.add_slide(blank)
    set_slide_bg(s14)
    add_header(s14, "诚实局限声明、11/30 测试集 B 交付就绪清单与总结", "08 总结与展望", 14)

    # Left open block: Limitations & Methodology Summary
    tb_l = s14.shapes.add_textbox(Inches(ML), Inches(1.10), Inches(5.85), Inches(0.42))
    r = tb_l.text_frame.paragraphs[0].add_run()
    r.text = "方法局限性与诚实边界声明"
    r.font.name = FONT_CN; r.font.size = Pt(15); r.font.bold = True; r.font.color.rgb = C_NAVY

    add_bullets(s14, [
        ("缺少患者 ID：", "已隔离全部 11 组可见重复/同源图，但无法排除同患者跨切面关联。"),
        ("多轮选型共用 OOF：", "虽全程固定轮数且零调参融合，真实泛化仍以测试集 B 盲测为准。"),
        ("视图数差异说明：", "A 集 OOF 为单折 2-View，B 集部署为 5 折 10-View WBF + 5 折 EMA，并保留 R0 作对照备选。"),
        ("未来多模态方向：", "引入 CDFI 血流与弹性成像（SWE）是攻克良性表型恶性癌的根本路径。"),
    ], ML, 1.62, 5.85, 3.60, font_size=12.2, space_after=12)

    # Vertical subtle divider (aligned to header top 1.10)
    vline = s14.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.55), Inches(1.10), Inches(0.02), Inches(5.65))
    vline.fill.solid(); vline.fill.fore_color.rgb = C_BORDER; vline.line.fill.background()

    # Right open block: Dataset B 11/30 placeholder table
    tb_r = s14.shapes.add_textbox(Inches(6.85), Inches(1.10), Inches(6.0), Inches(0.42))
    r = tb_r.text_frame.paragraphs[0].add_run()
    r.text = "测试集 B（160 张）交付核查卡（待 11/30 实测回填）"
    r.font.name = FONT_CN; r.font.size = Pt(15); r.font.bold = True; r.font.color.rgb = C_TEAL

    t_b = s14.shapes.add_table(5, 2, Inches(6.85), Inches(1.62), Inches(6.02), Inches(3.25)).table
    t_b.columns[0].width = Inches(2.25)
    t_b.columns[1].width = Inches(3.77)
    style_table_cell(t_b.cell(0, 0), "核查维度", font_size=10.5, bold=True, color=C_BG, bg=C_NAVY)
    style_table_cell(t_b.cell(0, 1), "11/30 实测填入项", font_size=10.5, bold=True, color=C_BG, bg=C_NAVY)
    b_rows = [
        ["数据完整性与分辨率", "[待填：160/160 完整度、分辨率分布]"],
        ["主选 10-View 推理耗时", "[待填：总耗时 s / 单图 ms]"],
        ["输出框分布与恶性占比", "[待填：总框数 / 空图数 / 恶性占比 %]"],
        ["落盘回读与提交包 SHA256", "[待填：PASS / SHA256 校验值]"],
    ]
    for i, (k, v) in enumerate(b_rows, 1):
        bg = C_SOFT if i % 2 == 1 else C_BG
        style_table_cell(t_b.cell(i, 0), k, font_size=10.2, bold=True, bg=bg, align=PP_ALIGN.LEFT)
        style_table_cell(t_b.cell(i, 1), v, font_size=10.2, color=C_MUTED, bg=bg, align=PP_ALIGN.LEFT)

    add_strip(s14, "感谢各位评委老师聆听与指导！欢迎就算法机理、合规审计与临床病例分析提出宝贵问题。",
              ML, 5.60, 5.85, 1.15, bg_color=C_NAVY, border_color=C_NAVY, font_size=12.5)
    # Set white text on navy thank-you box
    p_th = s14.shapes[-1].text_frame.paragraphs[0]
    p_th.alignment = PP_ALIGN.CENTER
    for run in p_th.runs:
        run.font.color.rgb = C_BG
        run.font.bold = True

    add_strip(s14, "交付时间节点：11/30 盲测推理核验 → 12/09 报告与结果提交 → 12/11 南昌现场决赛答辩。",
              6.85, 5.60, 6.02, 1.15, bg_color=C_TEAL_BG, border_color=C_TEAL, font_size=11.5, bold_prefix="赛程冲刺：\n")

    set_notes(s14, "最后我们诚实汇报本工作的三项边界局限，并展示 11 月 30 日测试集 B 发放后 30 分钟即可完成的一键交付核查卡。我们的核心成果可归结为：严守非医学权重合规红线、以超声物理先验和 Cluster-Max Pre-NMS 零参数创新实现严格单框全指标反超与恶性误检减半。感谢各位评委老师聆听，请批评指正！")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved 14-slide defense deck: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    build_deck()
