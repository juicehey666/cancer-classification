#!/usr/bin/env python3
"""
Generate a concise, publication-clean Word (.docx) progress report for the academic advisor:
  docs/ISICDM2026_挑战赛进度汇报.docx

Designed for 3 balanced A4 pages with native East Asian typography (Microsoft YaHei / Calibri),
academic three-line tables, embedded high-res progression & Dataset B QA figures, and exact
disk-verified metrics matching the frozen R5ab submission bundle.
"""

import json
import os
import zipfile
import xml.etree.ElementTree as ET

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DOCX = os.path.join(ROOT, "docs", "ISICDM2026_挑战赛进度汇报.docx")
FIG_PROG = os.path.join(ROOT, "docs", "figures_r5ab", "fig3_r0_to_r5ab_progression.png")
FIG_GRID = os.path.join(ROOT, "outputs", "sub_champion_r5ab_testB", "sanity_grid_20.jpg")
TESTB_META = os.path.join(ROOT, "outputs", "sub_champion_r5ab_testB", "predictions.json")

# Color Palette (Academic Navy & Teal)
HEX_NAVY = "1B365D"
HEX_TEAL = "0F766E"
HEX_SLATE = "334155"
HEX_MUTED = "64748B"
HEX_HDR_BG = "F1F5F9"
HEX_HL_BG = "EFF6FF"
HEX_BOX_BG = "F8FAFC"
HEX_BORDER = "CBD5E1"

RGB_NAVY = RGBColor(0x1B, 0x36, 0x5D)
RGB_TEAL = RGBColor(0x0F, 0x76, 0x6E)
RGB_DARK = RGBColor(0x0F, 0x17, 0x2A)
RGB_TEXT = RGBColor(0x1E, 0x29, 0x3B)
RGB_MUTED = RGBColor(0x64, 0x74, 0x8B)

FONT_CN = "微软雅黑"
FONT_EN = "Calibri"


def set_run_font(run, size_pt=10.0, bold=False, color=RGB_TEXT, cn_font=FONT_CN, en_font=FONT_EN):
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)
    rFonts.set(qn("w:eastAsia"), cn_font)
    rFonts.set(qn("w:cs"), en_font)


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=65, bottom=65, left=85, right=85):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        if spec is None:
            continue
        el = tcBorders.find(qn(f"w:{side}"))
        if el is None:
            el = OxmlElement(f"w:{side}")
            tcBorders.append(el)
        if spec == "none":
            el.set(qn("w:val"), "none")
        else:
            val, sz, color = spec
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)


def set_row_cant_split(row, is_header=False):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))
    if is_header:
        trPr.append(OxmlElement("w:tblHeader"))


def add_field(paragraph, field_name, size_pt=8.5, color=RGB_MUTED):
    run = paragraph.add_run()
    set_run_font(run, size_pt=size_pt, color=color)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_name} "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def add_section_heading(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    # Subtle bottom accent line under section heading
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="2" w:color="{HEX_BORDER}"/></w:pBdr>'
    )
    pPr.append(pBdr)
    r = p.add_run(text)
    set_run_font(r, size_pt=11.5, bold=True, color=RGB_NAVY)
    return p


def add_bullet(doc, lead_bold, body_text, size_pt=9.5, space_after=3.0):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.45)
    p.paragraph_format.first_line_indent = Cm(-0.32)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.28

    r_dot = p.add_run("▪ ")
    set_run_font(r_dot, size_pt=size_pt, bold=True, color=RGB_TEAL)
    r_lead = p.add_run(lead_bold)
    set_run_font(r_lead, size_pt=size_pt, bold=True, color=RGB_DARK)
    r_body = p.add_run(body_text)
    set_run_font(r_body, size_pt=size_pt, bold=False, color=RGB_TEXT)
    return p


def add_three_line_table(doc, headers, rows, col_widths_cm, highlight_rows=None, align_left_cols=(0,)):
    highlight_rows = set(highlight_rows or [])
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Clear default table borders
    tblPr = tbl._tbl.tblPr
    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(tblBorders)

    # Header row
    hdr_row = tbl.rows[0]
    set_row_cant_split(hdr_row, is_header=True)
    for ci, (h_txt, w_cm) in enumerate(zip(headers, col_widths_cm)):
        cell = hdr_row.cells[ci]
        cell.width = Cm(w_cm)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, HEX_HDR_BG)
        set_cell_margins(cell, top=70, bottom=70, left=75, right=75)
        set_cell_borders(
            cell,
            top=("single", 12, HEX_NAVY),
            bottom=("single", 8, HEX_NAVY),
            left="none",
            right="none",
        )
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci in align_left_cols else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(h_txt)
        set_run_font(r, size_pt=8.5, bold=True, color=RGB_NAVY)

    # Body rows
    n_rows = len(rows)
    for ri, row_vals in enumerate(rows):
        row = tbl.rows[ri + 1]
        set_row_cant_split(row, is_header=False)
        is_hl = ri in highlight_rows
        is_last = ri == n_rows - 1
        for ci, (val, w_cm) in enumerate(zip(row_vals, col_widths_cm)):
            cell = row.cells[ci]
            cell.width = Cm(w_cm)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if is_hl:
                set_cell_shading(cell, HEX_HL_BG)
            set_cell_margins(cell, top=55, bottom=55, left=75, right=75)
            set_cell_borders(
                cell,
                top="none",
                bottom=("single", 12, HEX_NAVY) if is_last else ("single", 4, "E2E8F0"),
                left="none",
                right="none",
            )
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci in align_left_cols else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(val)
            set_run_font(r, size_pt=8.3, bold=is_hl, color=RGB_NAVY if is_hl else RGB_TEXT)

    return tbl


def add_figure_block(doc, img_path, width_cm, caption_text):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(img_path, width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(6)
    p_cap.paragraph_format.line_spacing = 1.18
    r = p_cap.add_run(caption_text)
    set_run_font(r, size_pt=8.2, bold=False, color=RGB_MUTED)


def build_report():
    tb_info = json.load(open(TESTB_META, "r", encoding="utf-8"))
    tb_sum = tb_info["meta"]["export_summary"]
    tb_time = tb_info["meta"]["elapsed_sec"]
    tb_mal_pct = 100.0 * tb_sum["top1_malignant"] / max(tb_sum["top1_benign"] + tb_sum["top1_malignant"], 1)

    doc = Document()

    # Page Setup: A4, crisp balanced margins (usable width = 16.6 cm)
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.9)
    sec.bottom_margin = Cm(1.9)
    sec.left_margin = Cm(2.2)
    sec.right_margin = Cm(2.2)
    sec.header_distance = Cm(1.0)
    sec.footer_distance = Cm(1.0)

    # Normal style defaults
    normal = doc.styles["Normal"]
    normal.font.name = FONT_EN
    normal.font.size = Pt(9.5)
    normal.font.color.rgb = RGB_TEXT

    # Running Header & Centered Page-Number Footer
    hdr_p = sec.header.paragraphs[0]
    hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_h = hdr_p.add_run("ISICDM 2026 挑战赛赛道二 · 阶段工作进度汇报")
    set_run_font(r_h, size_pt=8.0, color=RGB_MUTED)

    ftr_p = sec.footer.paragraphs[0]
    ftr_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_f1 = ftr_p.add_run("第 ")
    set_run_font(r_f1, size_pt=8.0, color=RGB_MUTED)
    add_field(ftr_p, "PAGE", size_pt=8.0, color=RGB_MUTED)
    r_f2 = ftr_p.add_run(" 页 / 共 ")
    set_run_font(r_f2, size_pt=8.0, color=RGB_MUTED)
    add_field(ftr_p, "NUMPAGES", size_pt=8.0, color=RGB_MUTED)
    r_f3 = ftr_p.add_run(" 页")
    set_run_font(r_f3, size_pt=8.0, color=RGB_MUTED)

    # ==================== TITLE BANNER ====================
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(3)
    rt = p_title.add_run("ISICDM 2026 挑战赛赛道二阶段进度汇报")
    set_run_font(rt, size_pt=16.5, bold=True, color=RGB_NAVY)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(6)
    rs = p_sub.add_run("赛题：乳腺超声结节识别与良恶性分类  ｜  状态：正式保底交付闭环已就绪")
    set_run_font(rs, size_pt=9.5, bold=True, color=RGB_TEAL)

    # Compact metadata strip (single-row borderless shaded table)
    meta_tbl = doc.add_table(rows=1, cols=4)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_tbl.autofit = False
    meta_items = [
        ("汇报日期", "2026年12月2日"),
        ("提交截稿", "12月9日 12:00"),
        ("答辩安排", "12月11日 14:00 (5+3分)"),
        ("当前 A 集五折总分", "84.044 / 100"),
    ]
    meta_ws = [3.6, 3.6, 4.8, 4.6]
    for ci, ((k, v), w_cm) in enumerate(zip(meta_items, meta_ws)):
        cell = meta_tbl.rows[0].cells[ci]
        cell.width = Cm(w_cm)
        set_cell_shading(cell, HEX_BOX_BG)
        set_cell_margins(cell, top=55, bottom=55, left=60, right=60)
        set_cell_borders(
            cell,
            top=("single", 10, HEX_NAVY),
            bottom=("single", 10, HEX_NAVY),
            left="none",
            right="none",
        )
        mp = cell.paragraphs[0]
        mp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        mp.paragraph_format.space_before = Pt(0)
        mp.paragraph_format.space_after = Pt(0)
        rk = mp.add_run(f"{k}：")
        set_run_font(rk, size_pt=8.4, bold=False, color=RGB_MUTED)
        rv = mp.add_run(v)
        set_run_font(rv, size_pt=8.6, bold=True, color=RGB_NAVY if ci == 3 else RGB_DARK)

    # ==================== SECTION 1: EXECUTIVE SUMMARY ====================
    add_section_heading(doc, "一、当前阶段核心进展摘要")

    # Executive callout box
    call_tbl = doc.add_table(rows=1, cols=1)
    call_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    call_tbl.autofit = False
    cc = call_tbl.rows[0].cells[0]
    cc.width = Cm(16.6)
    set_cell_shading(cc, HEX_HL_BG)
    set_cell_margins(cc, top=80, bottom=80, left=130, right=110)
    set_cell_borders(
        cc,
        top=("single", 4, "BFDBFE"),
        bottom=("single", 4, "BFDBFE"),
        left=("single", 24, HEX_NAVY),
        right=("single", 4, "BFDBFE"),
    )
    cp = cc.paragraphs[0]
    cp.paragraph_format.space_before = Pt(0)
    cp.paragraph_format.space_after = Pt(0)
    cp.paragraph_format.line_spacing = 1.30
    r_c1 = cp.add_run("核心结论：")
    set_run_font(r_c1, size_pt=9.4, bold=True, color=RGB_NAVY)
    r_c2 = cp.add_run(
        "截至目前，已完成赛题防泄露建模、五轮受控算法攻关、测试集 B（160 张）全自动推理及官方必交材料的完整封装，"
        "形成“预测 CSV + 6 页技术报告 PDF + 匿名 5 分钟答辩 PPT + 离线源码与 20 个权重”的正式交付闭环（队名.zip，1.51 GB）。"
        "在官方评分口径（75% mAP@50:95 + 15% mAP@50 + 10% 恶性 AP@50）下，最终冻结方案 R5ab 在数据集 A 五折折外验证中取得 "
        "84.044 分（较单阶段基线净增 +12.02 分，五折全胜且经 625 组配对 Bootstrap 显著性检验通过），并完成独立异地离线冷启动复现核验。"
    )
    set_run_font(r_c2, size_pt=9.3, bold=False, color=RGB_TEXT)

    # ==================== SECTION 2: METHOD & QUANTITATIVE PROGRESSION ====================
    add_section_heading(doc, "二、方法攻关要点与数据集 A 五折验证结果")

    add_bullet(
        doc,
        "1. 严格零泄露、去选轮偏倚的数据治理：",
        "通过哈希与感知哈希（pHash）审计检出 A 集（637 张）中 11 组（23 张）重复或同源切面，强制绑定为 625 个独立图像组分层五折；"
        "全程严格采用固定轮数末轮权重（一阶段 80 ep last.pt、二阶段固定 25/30 ep EMA），杜绝挑 best.pt 偏倚，且严禁触碰 B 集调参。",
    )
    add_bullet(
        doc,
        "2. 瞄准 75% 权重高 IoU 的跨范式定位精修：",
        "结合超声垂直方向物理先验（禁用垂直翻转与 90° 旋转），将局部边缘锐利的无锚框 CNN（YOLOv8m-640）与全局连续框解码的 "
        "Transformer（RT-DETR-l-640，过滤 <0.025 背景底噪查询）跨范式耦合；采用双层核心框融合（coreWBF）与 {576, 640, 704} "
        "多尺度纯坐标解耦精修，将极高阈值 AP@90 由 0.334 跃升至 0.528（+19.4 个百分点）。",
    )
    add_bullet(
        doc,
        "3. 文献驱动的正/负向受控消融（有增有减）：",
        "围绕高 IoU 残差引入两项经 625 组 Bootstrap 门禁检验的增量机制——① 零训练 12 视图几何一致度排序（√q_matched，与真实 GT IoU "
        "秩相关 ρ=+0.534，0 权重增耗，背景误检再降 33%）；② 4 通道 RGB+BoxMask 非对称上下文分支（捕获瘤周晕环与后方声影，恶性 AP@50 达 0.9408），"
        "配合工作点一致的贝叶斯尾部校准（cmSafeDual，次类分恒 <0.25，零混淆矩阵副作用）。同期依据单变量消融果断淘汰了二级 ROI 框精修（0/5 折）、"
        "合成抖动 IoU-Net（ρ=0.109）、RT-DETR-768 及 Swin-Base-384 等负向或低性价比改动。",
    )

    p_t1 = doc.add_paragraph()
    p_t1.paragraph_format.space_before = Pt(4)
    p_t1.paragraph_format.space_after = Pt(2)
    p_t1.paragraph_format.keep_with_next = True
    rt1 = p_t1.add_run("表 1  数据集 A 五折固定末轮 OOF 全流程阶梯演进与正式 FP16 交付回读复现（N=637，625 独立组）")
    set_run_font(rt1, size_pt=8.8, bold=True, color=RGB_NAVY)

    t1_headers = [
        "方案演进阶段（固定末轮 OOF）",
        "官方总分\n(Ultralytics)",
        "mAP@50:95\n(75分)",
        "mAP@50\n(15分)",
        "恶性AP@50\n(10分)",
        "AP@85 / 90",
        "Best-F1\nP / R",
        "CM@0.25\n背景误检",
    ]
    t1_rows = [
        ["R0：YOLO11m-640 单阶段基线", "72.027", "0.6794", "0.8724", "0.7986", "0.616 / 0.312", "0.836 / 0.913", "44"],
        ["R3：YOLO11m + 翻转WBF + ConvNeXt", "74.926", "0.7080", "0.8956", "0.8390", "0.635 / 0.334", "0.905 / 0.922", "10"],
        ["R4 (1Cls)：YOLOv8m+RT-DETR+coreWBF", "78.729", "0.7546", "0.9092", "0.8494", "0.758 / 0.485", "0.930 / 0.923", "9"],
        ["R4 (Calib)：+ cmSafeDual 尾部校准", "83.407", "0.7958", "0.9598", "0.9323", "0.799 / 0.511", "0.930 / 0.923", "9"],
        ["R5a：+ 零训练几何一致度 √q_matched", "83.641", "0.7993", "0.9589", "0.9311", "0.805 / 0.529", "0.927 / 0.920", "6"],
        ["R5ab 最终冻结主选 (+ 4-ch BoxMask)", "84.044", "0.8024", "0.9637", "0.9408", "0.810 / 0.528", "0.941 / 0.914", "6"],
        ["正式脚本 FP16 落盘 CSV 回读审计", "84.043", "0.8024", "0.9637", "0.9408", "0.810 / 0.528", "0.941 / 0.914", "6"],
    ]
    add_three_line_table(doc, t1_headers, t1_rows, [5.15, 1.65, 1.55, 1.35, 1.45, 2.05, 1.95, 1.45], highlight_rows={5})

    p_stat = doc.add_paragraph()
    p_stat.paragraph_format.space_before = Pt(3)
    p_stat.paragraph_format.space_after = Pt(2)
    p_stat.paragraph_format.line_spacing = 1.24
    r_s1 = p_stat.add_run("统计稳健性与链路核验：")
    set_run_font(r_s1, size_pt=8.8, bold=True, color=RGB_DARK)
    r_s2 = p_stat.add_run(
        "R5ab 五折逐折官方总分为 84.64 / 81.16 / 86.55 / 81.69 / 86.99（5/5 折全胜 R3 与 R4，相对 R4 配对 Bootstrap 95% CI "
        "[+0.197, +0.999]）；Best-F1 下恶性精确率 93.0% 且恶性背景误检为 0 例；覆盖 B 集全部 6 种分辨率的均值 IoU 均稳定在 0.90–0.92。"
        "使用正式交付脚本与压缩后 FP16 权重在 A 集逐折落盘回读，得分 84.043（|Δ|=0.001，四位 AP 与混淆矩阵逐格完全一致）。"
    )
    set_run_font(r_s2, size_pt=8.8, bold=False, color=RGB_TEXT)

    if os.path.isfile(FIG_PROG):
        add_figure_block(
            doc,
            FIG_PROG,
            width_cm=15.4,
            caption_text="图 1  数据集 A 五折 OOF 阶梯演进（R0 → R5ab 净增 +12.02 分）及 IoU 0.50–0.95 逐阈值 AP 对比（AP@85 +17.4%、AP@90 +19.4%）。",
        )

    # ==================== SECTION 3: DELIVERABLES & COMPLIANCE QA ====================
    add_section_heading(doc, "三、正式提交材料清单、测试集 B 质检与合规核验")

    p_t2 = doc.add_paragraph()
    p_t2.paragraph_format.space_before = Pt(2)
    p_t2.paragraph_format.space_after = Pt(2)
    p_t2.paragraph_format.keep_with_next = True
    rt2 = p_t2.add_run("表 2  ISICDM 2026 官方必交材料完成状态与端到端质检汇总")
    set_run_font(rt2, size_pt=8.8, bold=True, color=RGB_NAVY)

    t2_headers = ["官方必交项", "交付文件与规格", "已完成核验与质量状态"]
    t2_rows = [
        [
            "测试集 B 预测结果",
            "predictions.csv\n(1,576 行，79 KB)",
            f"160/160 全覆盖（001–160 零缺失/重复/越界）；@0.25 零漏检（均值 1.02 框/图）；"
            f"Top-1 良性 {tb_sum['top1_benign']} / 恶性 {tb_sum['top1_malignant']}（恶性占比 {tb_mal_pct:.1f}%，与 A 集 21.7% 一致）；"
            f"单张 RTX 3090 全量 60 视图推理耗时 {tb_time:.1f}s。",
        ],
        [
            "正式技术报告",
            "technical_report.pdf\n(6 页，符合 3–8 页)",
            "严格遵守官方 3–8 页正文规范，覆盖方法、训练/推理配置、A 集验证、正负向消融、典型失败案例剖析、"
            "预训练合规表与复现命令；已逐页渲染核验（零拆表、零乱码、6 张 300-DPI 配图全嵌）。",
        ],
        [
            "匿名答辩 PPT",
            "defense_slides_anonymous.pptx\n(9 页，5 分钟计时讲稿)",
            "专为 5 分钟汇报 + 2–3 分钟问答设计；PPTX 布局质量审计 high=0 / medium=0 / low=0；"
            "自动匿名扫描零命中（正文、表格、讲稿、文件元数据均不含队伍名/姓名/单位/导师标识）。",
        ],
        [
            "源码、权重与打包",
            "队名.zip (1.51 GB)\n含 20 个 FP16 权重",
            "内含 9 个去个人路径的精简源码、splits、README 与 requirements；20 个交付权重（YOLOv8m×5、RT-DETR-l×5、"
            "ConvNeXt Tight/BoxMask 各×5）已记录 SHA256；异地解压纯离线（HF_HUB_OFFLINE=1）冷启动复现与 6/6 单元测试全过。",
        ],
        [
            "合规红线审计",
            "checkpoints_compliance.md",
            "100% 仅用官方数据集 A 训练，零外部数据、零 B 集人工修改；全部初始权重（yolov8m.pt、rtdetr-l.pt、"
            "convnext_small）均为 2023–2024 年公开 COCO/ImageNet 非医学权重并登记 SHA256。",
        ],
    ]
    add_three_line_table(doc, t2_headers, t2_rows, [3.1, 4.1, 9.4], align_left_cols=(0, 1, 2))

    if os.path.isfile(FIG_GRID):
        add_figure_block(
            doc,
            FIG_GRID,
            width_cm=15.0,
            caption_text="图 2  测试集 B（160 张）自动均匀抽样 20 宫格可视化质检：良性包膜（蓝框）与恶性毛刺/纵横比/声影（红框）定位贴合自然准确。",
        )

    # ==================== SECTION 4: NEXT STEPS ====================
    add_section_heading(doc, "四、截稿前收尾与后续工作计划")

    add_bullet(
        doc,
        "1. 保底交付安全锁死（已完成）：",
        "当前 84.044 分 R5ab 方案的完整交付包（队名.zip）及代码/文档均已归档至 Git 仓库，随时可重命名正式队名后直接提交，确保零延期风险。",
    )
    add_bullet(
        doc,
        "2. 可选增量提分探索（12 月 2 日–12 月 6 日，锦上添花）：",
        "在保底交付不受任何影响的前提下，拟结合剩余静态灰阶类良性表型恶性难例的误差诊断，做小步受控探索；"
        "严格执行 625 组 Bootstrap 95% CI 与五折一致性门禁——仅在确认统计显著正增益时才刷新权重与交付材料，否则维持当前冻结版本。",
    )
    add_bullet(
        doc,
        "3. 正式提交与答辩准备（12 月 7 日–12 月 11 日）：",
        "拟于 12 月 7–8 日请老师审阅最终技术报告与匿名答辩 PPT，随后将压缩包重命名为正式队名并于 12 月 9 日 12:00 前发送至官方指定邮箱 "
        "（wuyuting@zjnu.edu.cn）；12 月 9–10 日完成 5 分钟限时答辩演练与评审高频问题预案，迎接 12 月 11 日 14:00 正式答辩。",
    )

    os.makedirs(os.path.dirname(OUT_DOCX), exist_ok=True)
    doc.save(OUT_DOCX)

    # Structural XML integrity & content audit
    with zipfile.ZipFile(OUT_DOCX, "r") as zf:
        assert zf.testzip() is None, "Corrupted DOCX archive!"
        xml_bytes = zf.read("word/document.xml")
    ET.fromstring(xml_bytes)  # verify well-formed XML
    size_mb = os.path.getsize(OUT_DOCX) / (1024 * 1024)
    print(f"[SUCCESS] Generated advisor progress report -> {OUT_DOCX} ({size_mb:.2f} MB)")
    print(f"          Paragraphs={len(doc.paragraphs)}, Tables={len(doc.tables)}, InlineShapes={len(doc.inline_shapes)}")


if __name__ == "__main__":
    build_report()
