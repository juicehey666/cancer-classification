#!/usr/bin/env python3
"""Build and verify the anonymous, five-minute Challenge 2 defense."""

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unicodedata
from xml.etree import ElementTree as ET
from zipfile import ZipFile

os.environ['CUDA_VISIBLE_DEVICES'] = ''

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
FIGURES = DOCS / 'figures_r6'
PPTX = DOCS / 'ISICDM2026_Challenge2_Defense_Anonymous.pptx'
SCRIPT = DOCS / 'defense_speaker_script_and_qa.md'
FIGURE_NAMES = (
    'fig1_r6_architecture', 'fig2_r0_to_e5a_progression', 'fig3_epistemic_ablation_forest',
    'fig4_stage2_anat4zone_calibration', 'fig5_subgroup_fold_cm_r6',
    'fig6_clinical_r5ab_vs_e5a_cases',
)
WIDTH, HEIGHT = 13.333, 7.5
LEFT, RIGHT = .55, 12.783
WHITE, PALE, NAVY = 'FFFFFF', 'F8FAFC', '1B365D'
TEAL, CRIMSON, SLATE, MUTED = '0D9488', 'B91C1C', '334155', '64748B'
DARK_TEAL, RULE, TINT = '0B6B63', 'CBD5E1', 'E7F5F2'
CJK, LATIN = 'Noto Sans CJK SC', 'DejaVu Sans'
BASE, BETA1, BETA075 = 'BASE_R5ab', 'cmSafeDual_beta1.0', 'cmSafeDual_beta0.75'
E3A, E3C = 'E3a_SymEpistemic_VV', 'E3c_NestedOOF_BiasCalib_SymEpistemic_lam0.5'
E2 = 'E2_Decoupled_VarVoting_R5abSeed_Tri18v_q18_beta0.75'
SEP, BAL = 'E5a_4Stream_SepSeeds_SymEpistemic', 'E5a_Bal3Fam_DF12v_SymEpistemic'
CAL, FUSION = '_BiasCalib_lam0.5', 'Det60_All4S2_40'

TITLES = (
    '四流对称认知融合与全图四分区校准',
    '高 IoU 评分放大边界误差，分组五折约束验证偏倚',
    'R6 解耦架构以四流定位、全图四分区判别良恶性',
    '四流独立投票抑制方差膨胀，恶性 IoU≥0.95 病例翻倍',
    '全图四解剖分区双主干将极端饱和率压降至 0.8%',
    '从 72.03 到 85.844，恶性 AP@95 提升至 4.39 倍',
    '严守统计门禁，六项文献假设经受控验证后淘汰',
    '五折、四个尺寸分位与五个分辨率组均获正增益',
    '声影病例定位改善，静态灰阶仍有高 IoU 错分',
    '离线 FP16 回读仅差 0.004 分，测试集 B 通过交付质检',
)
DURATIONS = (20, 30, 35, 40, 35, 35, 30, 30, 25, 20)
NOTES = (
    '各位评审专家好。我们汇报乳腺超声结节定位与良恶性分类。'
    '在数据集 A 五折折外验证中，方案官方分为八十五点八四四，较 R5ab 提高一点八分。'
    '严格单框也达到八十点五零六，五折均取得正增益。',
    '评分中，跨阈值平均精度占百分之七十五。后方声影模糊边界，几像素偏差就可能在高阈值丢分。'
    '旧二阶段的极端置信超过七成。六百三十七张图经感知哈希筛查和复核，'
    '将十一组同源图锁在同一折，得到六百二十五个独立组。各折使用预先规定的末轮权重，'
    '再做五千次按组配对重采样。模型冻结后才推理测试集。',
    '请看流程图。第一阶段是 YOLO、RT-DETR 和两条独立种子的 D-FINE，每流六个视角。'
    '四流在相同候选上融合坐标，先定框，再在原图上提取解剖特征。'
    '分类端结合检测器后验和四条分类分支的概率，最后才做排序。'
    '这样可以冻结分类公式检验定位，也可以在同一批框上审计分类。'
    '投票本身无需训练，主选的坐标校准只增加四个亚像素偏移量。',
    '两个 D-FINE 种子各有盲点。第二个种子追回原先五例恶性漏检中的三例，'
    '双种子集成的查准率召回率曲线下面积增加二点三一个百分点。'
    '合池会把种子之间的系统偏移计入视角内方差，削弱可靠坐标的权重。'
    '固定排序公式后，分流增益为零点二九分。加上二十四视角一致度，主选高零点三一分。'
    '不用偏移量仍有正增益。恶性首框达到零点九五交并比的病例从十八例增至三十九例。',
    '分类端在整图汇聚瘤内、瘤周、后方声影和同深度参照。卷积分支提取局部纹理，层级注意力补充空间关系。'
    '训练时采用标签平滑、类别加权和流形混合。双主干均值将极端置信压到百分之零点八，'
    '对数损失为零点一七八一。右图中的布里尔分数与分箱校准误差略升。融合检测后验后，严格单框得分超过八十。',
    '左图显示官方分从七十二点零三升到八十五点八四四。以 R5ab 的主选输出为对照，'
    '五千次配对重采样中，主选方案没有出现反向差值。右图看恶性结节，'
    '交并比零点九时，平均精度提高十一点九个百分点。阈值升到零点九五后，达到基线的四点三九倍。'
    '同口径的严格单框也提高一点五七三分，配对检验的 p 值为零点零一九六。',
    '我们把每项改动与各自冻结的对照比较。二次框回归在高质量初框上增加波动，'
    '学习型质量头的合成抖动也难以代表声影。局部放大丢失上下文，边缘梯度易被散斑干扰。'
    '梯度方案虽有正点估计，区间跨零，仍予淘汰。表尾保留两项对照证据，'
    '分别支持检测器解耦和四流分种子投票。各项区间按各自对照解读。',
    '逐折比较，五折均高于 R5ab 和 E4-v2。对 R5ab，四个尺寸分位和五个分辨率组的点估计均为正。'
    '一零二四乘七六八组提高四点八一分。在最佳 F1 阈值，检出一百三十八例恶性中的一百一十九例。'
    '未观察到把背景判为恶性的误报，也没有次类框误报。这些结果来自同一数据集的折外评估。',
    '上排第二例的定位交并比增加零点三，第一例则纠正了恶性类别。'
    '下排数例虽然框得很准，仍被判成良性。静态灰阶中，光整椭圆的恶性病灶可与良性外观重叠。'
    '尾部候选保留了恶性提示，主类别仍有判别局限。',
    '五项初始权重的公开日期、非医学来源和校验值均已登记。'
    '交付权重离线回读六百三十七张图，与参考分只差千分之四。'
    '测试集一百六十张全部覆盖。感谢各位评审专家指导，欢迎提问与批评指正。',
)


def archive(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def stage(name):
    return archive(f'outputs/r6_e{name}/e{name}_results.json')


def ablations(e5):
    r5 = archive('outputs/round5b_roi_refiner/round5b_ablation_summary.json')
    report = (DOCS / 'round5_literature_ablation_report.md').read_text(encoding='utf-8')

    def r5_effect(key):
        row = next(row for row in report.splitlines() if row.startswith(f'| `{key}`'))
        low, high = re.search(r'\[([+-]?[\d.]+), ([+-]?[\d.]+)\]', row).groups()
        return r5[key]['coco_score'] - r5['BASE_R4_cmSafeDual']['coco_score'], (float(low), float(high))

    def effect(result, baseline):
        comparison = result['comparisons'][baseline]['score_100']
        return comparison['delta_coco'], comparison['ci95']

    e1, e2, e3, e4 = (stage(n) for n in ('1', '2', '3', '4'))
    meta = e1['variants']['E1b_1_Logits+BoundaryUnc_C=0.1']
    zoom = e3['variants']['E3b_Zoom_Replace_Q1only'][BETA075]
    edge = e3['variants']['E3c_Daoud22_EdgeContrast_Blend'][BETA075]
    eva = e4['detection'][E3C]['E4b_EVA02_ReplaceS2'][BETA075]
    zero = e5['detection'][SEP][FUSION][BETA075]['comparisons'][f'{E3A}/{BETA075}']['coco']['score_100']
    return (
        ('ROI 框精修头', 'R4', r5_effect('5b_A_BoxOnly_1step'), '合成抖动使高质量初框增噪'),
        ('学习型 IoU-Net', 'R4', r5_effect('5b_B_IoUNet_a0.5'), '随机抖动难表征声影误差'),
        ('边界元分类器', 'R5ab', effect(meta, BASE), '边界歧义与类别后验耦合'),
        ('局部放大替换 E3-B', 'E2', effect(zoom, E2), '裁剪削弱后方与周边语境'),
        ('梯度边缘 E3-C1', 'E2', effect(edge, E2), '散斑可产生强伪边缘，区间跨零'),
        ('纯 ViT EVA-02', 'E3c', effect(eva, f'{E3C}/{BETA075}'), '固定轮次下区分度偏低'),
        ('D-FINE-L 解耦融合', 'R5ab', effect(e2['variants'][E2 + '_cmSafe'], BASE), '跨架构共识补充边界证据'),
        ('四流独立种子（零参）', 'E3a', (zero['delta'], zero['ci95']), '分流估计过滤种子间偏移'),
    )


def baseline_malignant_ious(folds):
    archived = archive('outputs/round5b_roi_refiner/oof_enriched_round5b.json')
    top = {}
    for candidate in (box for candidates in archived.values() for box in candidates):
        name = candidate['filename']
        if name not in top or candidate['s_loc'] > top[name]['s_loc']:
            top[name] = candidate

    def corners(box):
        x, y, w, h = box
        return x - w / 2, y - h / 2, x + w / 2, y + h / 2

    for row in folds:
        if row['cls'] != '1':
            continue
        name = row['filename']
        label_path = ROOT / 'datasetA_train/labels' / Path(name).with_suffix('.txt').name
        _, *target = map(float, label_path.read_text(encoding='utf-8').split())
        a, b = corners(target), corners(top[name]['ref_bbox'])
        intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
        yield intersection / union


def collect_results():
    e5, e4v2 = stage('5a'), stage('4v2')
    replay = archive('outputs/r6_e5b/replay_audit_r6_fp16/replay_eval_summary.json')
    test_dir = 'outputs/r6_e5b/sub_champion_r6_testB'
    test = archive(f'{test_dir}/predictions.json')
    sanity = archive(f'{test_dir}/aggregate_sanity_vs_r5ab.json')
    weights = archive('outputs/submission_weights_r6/weights_manifest.json')
    figure_qa = archive('docs/figures_r6/figures_qa_summary.json')

    predictions, export = test['predictions'], test['meta']['export_summary']
    with (ROOT / test_dir / 'predictions.csv').open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    assert len({tuple(row.values()) for row in rows}) == len(rows) == sanity['r6_total_rows']
    assert hashlib.sha256((ROOT / test_dir / 'predictions.csv').read_bytes()).hexdigest() == export['csv_sha256']
    image_ids = {Path(name).stem for name in predictions}
    assert len(image_ids) == len(predictions) == sanity['r6_images'] == export['images_with_pred_all']
    assert image_ids == {row['image_id'] for row in rows} == {f'{n:03d}' for n in range(1, 161)}
    top = Counter(max(boxes, key=lambda box: box['conf'])['cls'] for boxes in predictions.values())
    assert top == {0: sanity['r6_top1_benign'], 1: sanity['r6_top1_malignant']}
    exported = sum(min(export['max_det_per_img'], sum(box['conf'] >= export['min_export_conf'] for box in boxes))
                   for boxes in predictions.values())
    assert exported == export['total_rows_exported'] == len(rows)

    with (ROOT / 'splits/splits_5fold.csv').open(newline='', encoding='utf-8') as handle:
        folds = list(csv.DictReader(handle))
    groups = Counter(row['group_id'] for row in folds)
    folds_per_group = defaultdict(set)
    for row in folds:
        folds_per_group[row['group_id']].add(row['fold'])
    assert all(len(assigned) == 1 for assigned in folds_per_group.values())
    assert len(folds) == e5['dataset']['images'] and len(groups) == e5['dataset']['groups']
    prevalence = sum(row['cls'] == '1' for row in folds) / len(folds)

    geometry = e5['q24_control_geometry']
    assert geometry == SEP + CAL
    primary = e5['detection'][geometry][FUSION + '_q24'][BETA075]
    strict = e5['detection'][geometry][FUSION + '_q24']['1Cls']
    base, base_single = (e5['references'][BASE][mode] for mode in (BETA1, '1Cls'))
    gain = primary['comparisons'][f'{BASE}/{BETA1}']['official']['score_100']
    one_gain = strict['comparisons'][f'{BASE}/1Cls']['official']['score_100']
    assert gain['p_boot'] == 0
    pooled = e5['detection'][BAL + CAL][FUSION][BETA075]['ult']['score_100']
    split = e5['detection'][geometry][FUSION][BETA075]['ult']['score_100']
    assert round(primary['ult']['score_100'], 4) == replay['expected_e5a_fp32_ult']
    zero = e5['detection'][SEP][FUSION][BETA075]
    zero_gain = [e5['detection'][SEP][formula][mode]['comparisons'][f'{E3A}/{mode}']['official']['score_100']
                 for formula in (FUSION, 'FrozenOldS2') for mode in (BETA1, BETA075)]
    a1, a2 = (e5['standalone'][key] for key in ('Single_dfinel_s2026', 'Bagged_dfinel_2seed_12v'))
    pr_delta = (a2['classification_common_top1_matched']['pr_auc_average_precision']
                - a1['classification_common_top1_matched']['pr_auc_average_precision'])
    stage2 = e4v2['classification'][E3C]['metrics']
    cold = sum(entry['precision'] == 'fp16' for entry in weights['files'])
    assert weights['count'] == len(weights['files'])
    assert weights['total_bytes'] == sum(entry['bytes'] for entry in weights['files'])
    bn = sum(entry.get('restored_overflow_values', 0) for entry in weights['files'])
    start = re.search(r'<tr><td>R0[^<]*.*?</td><td><code>([\d.]+)</code>',
                      (ROOT / 'src/build_technical_report_pdf.py').read_text(encoding='utf-8'))
    r0 = float(start[1])
    clinical = {record['panel']: record for record in figure_qa['clinical']['cases']}
    mal_iou_count = e5['geometry'][geometry]['top_localization']['malignant']['iou_thresholds']['0.95']['count']
    baseline_mal_iou_count = sum(iou >= .95 for iou in baseline_malignant_ious(folds))
    assert all(round(clinical[key]['new_iou'], 2) in (.96, .97) for key in 'efg')
    assert clinical['a']['primary'] == clinical['a']['truth'] == 1 and clinical['a']['p_old'] < .5
    return dict(
        dataset=e5['dataset'], duplicates=sum(size > 1 for size in groups.values()),
        draws=e5['bootstrap']['resamples'], r0=r0, base=base, primary=primary, strict=strict,
        base_single=base_single, gain=gain, one_gain=one_gain, split_gain=split-pooled,
        split_q24_gain=primary['ult']['score_100']-pooled, zero=zero, zero_gain=zero_gain,
        recovered=len(a2['recovered_e2_malignant_misses']), misses=a1['top_localization']['malignant']['misses_iou_lt_0.50'],
        pr_delta=pr_delta, baseline_mal_iou_count=baseline_mal_iou_count, mal_iou_count=mal_iou_count,
        stage2=stage2, comparisons=ablations(e5), clinical_delta=clinical['b']['new_iou']-clinical['b']['old_iou'],
        replay=replay, weights=weights, fp16=cold, bn=bn, sanity=sanity, prevalence=prevalence, run=test['meta'],
    )


def color(hex_value):
    return RGBColor.from_string(hex_value)


def shape_rect(slide, x, y, w, h, fill):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(fill)
    shape.line.fill.background()
    return shape


def font_run(run, value, size, ink, bold):
    run.text = value
    run.font.name = LATIN
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color(ink)
    props = run._r.get_or_add_rPr()
    props.set('lang', 'zh-CN')
    face = OxmlElement('a:ea')
    face.set('typeface', CJK)
    props.append(face)


def fill_text(frame, value, size, ink, bold=False, align=PP_ALIGN.LEFT):
    frame.clear()
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.word_wrap = False
    for index, line in enumerate(value.split('\n')):
        p = frame.add_paragraph() if index else frame.paragraphs[0]
        p.alignment = align
        p.space_before = p.space_after = Pt(0)
        p.line_spacing = Pt(size * 1.25)
        font_run(p.add_run(), line, size, ink, bold)


def label(slide, x, y, w, h, value, size=14, ink=SLATE, bold=False, align=PP_ALIGN.LEFT):
    frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    fill_text(frame, value, size, ink, bold, align)


def rule(slide, x, y, w, ink=RULE, h=.012):
    shape_rect(slide, x, y, w, h, ink)


def slide_page(prs, index, caption=None, canvas=WHITE):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color(canvas)
    fill_text(slide.notes_slide.notes_text_frame, NOTES[index - 1], 14, SLATE)
    slide.notes_slide.notes_text_frame.word_wrap = True
    if index > 1:
        label(slide, LEFT, .26, RIGHT-LEFT, .52, TITLES[index - 1], 26, NAVY, True)
        rule(slide, LEFT, .83, RIGHT-LEFT)
    if caption:
        label(slide, LEFT, 7.20, 11.2, .20, caption, 9.5, MUTED)
        label(slide, 12.2, 7.20, RIGHT-12.2, .20, f'{index:02d}', 9.5, MUTED, align=PP_ALIGN.RIGHT)
    return slide


def figure(slide, number, x, y, w, description):
    path = FIGURES / f'{FIGURE_NAMES[number-1]}.png'
    with Image.open(path) as png:
        width, height = png.size
    picture = slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w),
                                       height=round(Inches(w) * height / width))
    picture._element.nvPicPr.cNvPr.set('descr', description)


def metric(slide, x, y, w, value, detail, size=23, ink=DARK_TEAL):
    height = max(.43, size * 1.25 / 72 + .025)
    label(slide, x, y, w, height, value, size, ink, True)
    label(slide, x, y + height + .08, w, .30, detail, 13)


def result_table(slide, effects):
    widths = (3.22, 1.05, 1.49, 2.28, 4.193)
    table = slide.shapes.add_table(9, len(widths), Inches(LEFT), Inches(1.20),
                                   Inches(sum(widths)), Inches(5.04)).table
    table.first_row = table.horz_banding = table.vert_banding = False
    for column, width in zip(table.columns, widths):
        column.width = Inches(width)
    rows = [('方案', '对照', 'Δ COCO', '95% CI', '机制解释')]
    for name, baseline, (delta, (low, high)), reason in effects:
        rows.append((name, baseline, f'{delta:+.3f}', f'[{low:+.3f}, {high:+.3f}]', reason))
    for index, (row, values) in enumerate(zip(table.rows, rows)):
        row.height = Inches(.51 if index == 0 else .57)
        for j, value in enumerate(values):
            cell = row.cells[j]
            cell.margin_left = cell.margin_right = Inches(.12)
            cell.margin_top = cell.margin_bottom = 0
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            background = NAVY if index == 0 else TINT if index >= 7 else PALE if index % 2 else WHITE
            cell.fill.fore_color.rgb = color(background)
            ink = SLATE
            if index == 0:
                ink = WHITE
            elif j == 2:
                ink = DARK_TEAL if index >= 7 else CRIMSON if value.startswith('-') else NAVY
            align = PP_ALIGN.CENTER if j in (1, 2, 3) else PP_ALIGN.LEFT
            fill_text(cell.text_frame, value, 13, ink, bold=index == 0 or j == 2, align=align)
            properties = cell._tc.get_or_add_tcPr()
            for position, border in enumerate(('lnL', 'lnR', 'lnT', 'lnB')):
                line = OxmlElement(f'a:{border}')
                line.append(OxmlElement('a:noFill'))
                properties.insert(position, line)


def build(d):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(WIDTH), Inches(HEIGHT)
    core = prs.core_properties
    core.title, core.subject, core.language = TITLES[0], 'ISICDM 2026 挑战赛赛道二', 'zh-CN'
    core.author = core.last_modified_by = core.comments = core.keywords = core.category = ''
    base, main, single = (d[key]['ult'] for key in ('base', 'primary', 'strict'))
    score, strict = main['score_100'], single['score_100']
    delta, single_delta = d['gain']['delta'], d['one_gain']['delta']
    compare = d['primary']['comparisons']
    wins_base = compare[f'{BASE}/{BETA1}']['fold_win_count']
    wins_e4 = compare[f'E4v2_Champion/{BETA075}']['fold_win_count']
    assert wins_base == wins_e4 == d['dataset']['folds']
    subgroups = d['primary']['subgroups']
    subgroup_deltas = {kind: {key: entry['score_100'] - d['base']['subgroups'][kind][key]['score_100']
                              for key, entry in values.items() if key != 'overall'}
                       for kind, values in subgroups.items() if kind in ('size_quartile', 'resolution')}
    quartile_deltas, res_deltas = (subgroup_deltas[k] for k in ('size_quartile', 'resolution'))
    assert len(quartile_deltas) == 4 and len(res_deltas) == 5
    assert all(value > 0 for value in (*quartile_deltas.values(), *res_deltas.values()))
    best_resolution = max(res_deltas, key=res_deltas.get)

    s = slide_page(prs, 1, canvas=PALE)
    shape_rect(s, 0, 0, .19, HEIGHT, NAVY)
    rule(s, .84, 1.32, 1.12, TEAL, .045)
    label(s, .84, 1.70, 11.57, .65, TITLES[0], 28, NAVY, True)
    label(s, .84, 2.63, 11.57, .41, '乳腺超声结节高精度检测与良恶性分类', 20)
    shape_rect(s, .84, 3.69, 11.57, .49, 'EDF2F7')
    label(s, 1.03, 3.82, 11.12, .25, 'ISICDM 2026 挑战赛赛道二 · 匿名评审汇报', 12.5, NAVY)
    rule(s, .84, 5.10, 11.57)
    metric(s, .84, 5.40, 4.48, f'{score:.3f}', f'官方分 · {score-d["r0"]:+.2f} vs R0 / {delta:+.2f} vs R5ab', 28, NAVY)
    metric(s, 5.41, 5.40, 3.14, f'{strict:.3f}', f'严格单框 1Cls · p = {d["one_gain"]["p_boot"]:.4f}', 28)
    metric(s, 8.86, 5.40, 3.55, f'{wins_base} / {d["dataset"]["folds"]} 折', '全胜 · 4/4 分位 · 5/5 分辨率', 28)
    for x in (5.18, 8.63):
        shape_rect(s, x, 5.37, .012, 1.0, RULE)

    s = slide_page(prs, 2, '验证口径  ·  数据集 A 组隔离五折  /  折外预测（OOF）', PALE)
    label(s, LEFT, 1.40, 6.4, .36, '数据集 A 的三项瓶颈', 16, NAVY, True)
    for y, headline, explanatory in (
        (2.04, '75% 评分权重落在 mAP@50:95', '后方声影模糊边界，高 IoU 易失分'),
        (3.40, '72%–93% 极端置信', '旧二阶段输出饱和（|logit| ≥ 4.2）'),
        (4.76, f'N = {d["dataset"]["images"]} 的小样本', '同源图跨折与挑轮均可抬高估计'),
    ):
        label(s, LEFT, y, 6.5, .38, headline, 20, NAVY, True)
        label(s, LEFT, y + .48, 6.5, .33, explanatory, 14)
        rule(s, LEFT, y + .98, 6.1)
    x = 7.48
    shape_rect(s, 7.12, 1.4, .015, 4.95, RULE)
    label(s, x, 1.40, 5.18, .36, '验证治理', 16, NAVY, True)
    for y, headline, explanatory in (
        (2.04, f'{d["duplicates"]} 组同源图 → {d["dataset"]["groups"]} 个独立组', 'pHash 筛查与复核，同源图锁在同折'),
        (3.18, '训练轮数预先固定', '固定末轮或末轮 EMA，禁止挑轮'),
        (4.28, f'{d["draws"]:,} 次按组配对 Bootstrap', '按折与类别分层，保留配对关系'),
        (5.46, '训练仅用官方数据集 A', '零外部医学数据 · B 集仅在冻结后推理'),
    ):
        label(s, x, y, 5.18, .32, headline, 15, DARK_TEAL, True)
        label(s, x, y + .48, 5.18, .31, explanatory, 13)

    s = slide_page(prs, 3, '图 1  ·  数据集 A 五折折外  /  R6 主选配置')
    figure(s, 1, .20, 1.08, 12.933, 'R6 四流定位、四分支分类与输出流程')
    shape_rect(s, LEFT, 6.42, RIGHT-LEFT, .54, PALE)
    label(s, .73, 6.59, 6.05, .29, '定位与分类解耦  ·  先定框，再合成后验', 14, NAVY, True)
    label(s, 7.04, 6.59, 5.55, .29, '投票零参  ·  校准仅四个亚像素常数', 14, NAVY, True)

    s = slide_page(prs, 4, '图 3  ·  数据集 A  /  恶性计数为定位分最高的框')
    figure(s, 3, LEFT, .95, RIGHT-LEFT, '左为受控消融，右为定位阈值计数与种子分流对照')
    rule(s, LEFT, 6.42, RIGHT-LEFT)
    zero_min = min(v['delta'] for v in d['zero_gain'])
    zero_max = max(v['delta'] for v in d['zero_gain'])
    for x, w, first, second in (
        (LEFT, 3.72, f'D-FINE-L 追回 {d["recovered"]}/{d["misses"]} 恶性漏检', f'双种子 PR-AUC {d["pr_delta"]*100:+.2f} 个百分点'),
        (4.58, 3.63, '4 流 × 6 视角独立估计 τ²', f'同公式 {d["split_gain"]:+.2f} · 含 q24 {d["split_q24_gain"]:+.2f} 分'),
        (8.62, 4.16, f'恶性 IoU≥0.95  ·  {d["baseline_mal_iou_count"]} → {d["mal_iou_count"]}（{d["mal_iou_count"]/d["baseline_mal_iou_count"]:.2f}×）',
         f'零参 vs E3a  {zero_min:+.2f} 至 {zero_max:+.2f}（p<0.035）'),
    ):
        label(s, x, 6.55, w, .28, first, 14, NAVY, True)
        label(s, x, 6.88, w, .25, second, 12.5)

    s = slide_page(prs, 5, '图 4  ·  E3c 同框队列  /  极端置信定义为 |logit| ≥ 4.2')
    figure(s, 4, LEFT, 1.04, RIGHT-LEFT, '二阶段分支指标、极端置信比例和可靠性曲线')
    rule(s, LEFT, 6.10, RIGHT-LEFT)
    duo = d['stage2']['p_e4v2ab_mean']
    for x, w, headline, first, second in (
        (LEFT, 3.55, '全图四个解剖区', '瘤内 / 瘤周 / 后方声影', '同深度乳腺组织作参考'),
        (4.23, 4.16, 'ConvNeXt-S-v2 + Swin-B-384', '标签平滑 · 逆频加权', '流形 Mixup 保留特征语境'),
        (8.65, 4.13, '双主干均值', f'ROC-AUC {duo["roc_auc"]:.4f}  /  LogLoss {duo["log_loss"]:.4f}', f'端到端严格 1Cls  {strict:.3f}'),
    ):
        label(s, x, 6.22, w, .28, headline, 14, NAVY, True)
        label(s, x, 6.56, w, .25, first, 12.5)
        label(s, x, 6.86, w, .25, second, 12.5)

    s = slide_page(prs, 6, '图 2  ·  官方分按各轮主选输出  /  高阈值 AP 以 R5ab 为对照')
    figure(s, 2, LEFT, 1.04, RIGHT-LEFT, '主选官方分迭代与不同 IoU 阈值的恶性 AP')
    rule(s, LEFT, 6.11, RIGHT-LEFT, TEAL, .023)
    ap90, ap95 = ([entry['ap_by_iou'][iou]['malignant'] for entry in (base, main)] for iou in ('0.90', '0.95'))
    for x, w, title, value, detail in (
        (LEFT, 3.82, '官方分', f'{d["r0"]:.2f} → {base["score_100"]:.3f} → {score:.3f}', f'{delta:+.3f} · 0/{d["draws"]:,} 反向'),
        (4.57, 2.36, '恶性 AP@90', f'{ap90[0]:.3f} → {ap90[1]:.3f}', f'{100*(ap90[1]-ap90[0]):+.1f} 个百分点'),
        (7.10, 2.36, '恶性 AP@95', f'{ap95[0]:.3f} → {ap95[1]:.3f}', f'{ap95[1]/ap95[0]:.2f}×'),
        (9.72, 3.06, '严格单框 1Cls', f'{d["base_single"]["ult"]["score_100"]:.3f} → {strict:.3f}', f'{single_delta:+.3f} · p = {d["one_gain"]["p_boot"]:.4f}'),
    ):
        label(s, x, 6.22, w, .22, title, 10.5, MUTED)
        label(s, x, 6.49, w, .32, value, 15, NAVY, True)
        label(s, x, 6.87, w, .25, detail, 12.5, DARK_TEAL)

    s = slide_page(prs, 7, '数据集 A  ·  按组配对 Bootstrap  /  逐项 95% CI 未作多重比较校正')
    result_table(s, d['comparisons'])
    rule(s, LEFT, 6.57, RIGHT-LEFT)
    label(s, LEFT, 6.72, RIGHT-LEFT, .31, '保留依据  ·  解耦 D-FINE-L 与独立种子投票的配对区间均高于零', 14, NAVY, True)

    s = slide_page(prs, 8, '图 5  ·  亚组均为数据集 A 的点估计  /  分辨率包含合并的其他组')
    figure(s, 5, .18, 1.14, 12.973, '五折官方分、尺寸及分辨率亚组增益与最佳 F1 混淆矩阵')
    rule(s, LEFT, 5.87, RIGHT-LEFT)
    metric(s, LEFT, 6.02, 3.95, f'{wins_base}/{d["dataset"]["folds"]} 折均领先', '对照 R5ab 与 E4-v2', 20)
    metric(s, 4.66, 6.02, 3.75, f'{res_deltas[best_resolution]:+.2f} 分',
           f'{best_resolution.replace("x", "×")} 组最高 · 4/4 分位 · 5/5 分组', 20)
    recall = d['primary']['pr_at_exact_best_f1']['malignant']['recall']
    cm_bg_error = d['primary']['cm_best_f1'][1][2]
    tail_error = d['primary']['secondary_predictions_at_operating_points_before_max_det']['best_f1_cm']
    label(s, 8.76, 6.02, 4.02, .43, f'{recall:.1%} 恶性召回', 20, DARK_TEAL, True)
    label(s, 8.76, 6.53, 4.02, .28, f'Best-F1@{main["best_f1_conf"]:.3f}', 13)
    label(s, 8.76, 6.85, 4.02, .24, f'恶性背景误报 {cm_bg_error} · 次类误报 {tail_error}', 12.5)

    s = slide_page(prs, 9)
    figure(s, 6, LEFT, .87, RIGHT-LEFT, '数据集 A 去除设备叠字的灰阶案例，含定位与分类结果')
    rule(s, LEFT, 7.13, RIGHT-LEFT)
    label(s, LEFT, 7.22, 5.55, .26, f'上排  声影病例 IoU {d["clinical_delta"]:+.2f}（b）及恶性纠正（a）', 12.5, NAVY, True)
    label(s, 6.24, 7.22, 6.54, .26, '下排  IoU 0.96–0.97 仍错分，cmSafeDual 保留恶性提示', 12.5)

    s = slide_page(prs, 10, canvas=PALE)
    sanity, replay, weights = (d[key] for key in ('sanity', 'replay', 'weights'))
    for x, w, title, big, lines in (
        (LEFT, 3.70, '公开权重合规核验', '5 项初始权重', (
            '公开日期早于 2026-10-10', 'COCO / Objects365 / ImageNet', 'SHA-256 与上游权重条款登记', '零外部医学数据')),
        (4.79, 3.75, '离线落盘回读', f'{replay["official_score_ult"]:.3f} 分', (
            f'A 集 {d["dataset"]["images"]} 图 · HF_HUB_OFFLINE=1', f'{weights["count"]} 权重 · {weights["total_bytes"]/2**30:.2f} GiB',
            f'{d["fp16"]} 项新转 FP16 · {weights["count"]-d["fp16"]} 项原格式',
            f'保留 {d["bn"]} 项 D-FINE BN 溢出值', f'较 {score:.3f} 差 {replay["abs_diff_ult"]:.3f} 分')),
        (9.02, 3.76, '测试集 B 聚合质检', f'{sanity["r6_images"]}/{sanity["r6_images"]} 图', (
            f'{sanity["r6_total_rows"]} 行 · 零缺图、零重复行',
            f'良/恶 {sanity["r6_top1_benign"]}/{sanity["r6_top1_malignant"]} · 恶性占比 {sanity["r6_top1_mal_pct"]:.1f}%',
            f'A 集恶性先验 {d["prevalence"]:.1%}',
            f'与 R5ab 类别一致率 {sanity["top1_class_agreement_vs_r5ab"].split("(")[1][:-1]}',
            f'首框中位 IoU {sanity["top1_bbox_median_iou_vs_r5ab"]:.4f}')),
    ):
        rule(s, x, 1.76, w, TEAL, .035)
        label(s, x, 2.07, w, .36, title, 16, NAVY, True)
        label(s, x, 2.64, w, .47, big, 24, DARK_TEAL, True)
        for idx, line in enumerate(lines):
            label(s, x, 3.43 + idx * .49, w, .30, line, 13)
    rule(s, LEFT, 6.46, RIGHT-LEFT)
    label(s, LEFT, 6.73, RIGHT-LEFT, .34, '感谢各位评审专家指导，欢迎提问与批评指正（匿名评审）', 14, NAVY,
          align=PP_ALIGN.CENTER)
    return prs


def checkpoint_table():
    rows = ['| 初始权重 | 公开日期 | 预训练图像 | SHA-256 |', '| --- | --- | --- | --- |']
    source = (DOCS / 'checkpoints_compliance.md').read_text(encoding='utf-8')
    entries = (
        ('yolov8m.pt', 'COCO'), ('rtdetr-l.pt', 'COCO'),
        ('dfine_l_obj2coco_e25.pth', 'Objects365 → COCO，主干源自 ImageNet'),
        ('convnext_small.fb_in22k_ft_in1k_384', 'ImageNet-22K → ImageNet-1K'),
        ('swin_base_patch4_window12_384.ms_in22k_ft_in1k', 'ImageNet-22K → ImageNet-1K'),
    )
    for name, dataset in entries:
        record = next(row for row in source.splitlines() if row.startswith('|') and f'`{name}`' in row)
        date = re.search(r'20\d{2}-\d{2}-\d{2}', record).group()
        digest = re.search(r'`([0-9a-f]{64})`', record)[1]
        assert date < '2026-10-10'
        rows.append(f'| `{name}` | {date} | {dataset} | `{digest}` |')
    return '\n'.join(rows)


def stamp(seconds):
    minutes, seconds = divmod(seconds, 60)
    return f'{minutes}:{seconds:02d}'


def script_text(d):
    core = ['# ISICDM 2026 挑战赛赛道二 · 匿名答辩讲稿与问答', '',
            '## 五分钟逐字稿', '', '逐段对应幻灯片演讲者备注。按下列时间换页，图上的技术细节留到问答。', '']
    elapsed = 0
    for index, (title, duration, notes) in enumerate(zip(TITLES, DURATIONS, NOTES), 1):
        core.extend((f'### 第 {index} 页 · {stamp(elapsed)}–{stamp(elapsed + duration)}（{duration} 秒）· {title}',
                     '', notes, ''))
        elapsed += duration
    assert elapsed == 300
    single, chosen = (d[key]['ult']['score_100'] for key in ('strict', 'primary'))
    zero = d['zero']['ult']['score_100']
    results = d['one_gain']
    precision = d['primary']['pr_at_exact_best_f1']['malignant']['precision']
    recall = d['primary']['pr_at_exact_best_f1']['malignant']['recall']
    run = d['run']
    archive_minutes = run['elapsed_sec'] / 60
    core.extend(('## 评委问答 · 8 张卡片', '',
                 '每题先用约 15–20 秒回答首段。被追问时再展开复核口径。', ''))
    cards = (
        ('为什么四流拆开种子比合池高 0.31 分？',
         '同一种子的六视角围绕同一模型的定位中心波动。合池会把两个模型的中心偏移混进认知方差，'
         f'造成过度降权。同公式对照是 {d["split_gain"]:+.2f} 分，加上 q24 后主选为 {d["split_q24_gain"]:+.2f} 分。',
         '以同样做四边半收缩的三家族合池 Bal3Fam 为对照。分流改变方差估计的分组，主选还改变了一致度排序。'),
        ('四边亚像素偏移是否过拟合？零参数结果如何？',
         f'每边取其他四折匹配首框的有符号残差中位数，再减半。去掉全部偏移仍有 {zero:.3f} 分。'
         '同口径下较 E3a 增益约零点四八到零点五五分。四流的收益有零参消融支撑。',
         '每折偏移拟合排除了当前验证折。产生其他折折外框的检测器可能见过当前折，故这项校准缺少完整的嵌套隔离。'
         '若评委追问偏移的泛化性，可用全嵌套重训或独立队列检验。'),
        ('cmSafeDual 是否影响 Precision / Recall 和公平性？',
         f'次类分数封顶 0.249，在 0.25 和最佳 F1 阈值均低于计入门槛。'
         f'低分次类可影响完整 AP 曲线，因此报告主选 {chosen:.3f} 和严格 1Cls {single:.3f} 两种成绩。',
         f'1Cls 每个保留框只发主类别，使用固定的 β=1，同口径较 R5ab {results["delta"]:+.3f} 分，'
         f'95% CI [{results["ci95"][0]:+.3f}, {results["ci95"][1]:+.3f}]，p={results["p_boot"]:.4f}。'
         f'主选最佳 F1 点的恶性 Precision={precision:.1%}、Recall={recall:.1%}。'
         '次类规则对所有图统一应用，评价优势须与严格单类别分数一起看。'),
        ('为什么 Swin-B 有效而 EVA-02 失败？',
         'Swin-B 的层级窗口可保留局部空间结构。与卷积分支结合后，极端置信只占百分之零点八。'
         'EVA-02 在本次固定轮次、全图输入方案下区分度偏低，替换旧二阶段后掉分。',
         '同一 E3c 几何下，Swin 作为单支 ROC-AUC 为 0.9719，EVA-02 为 0.9465。'
         'Swin 和 ConvNeXt 的互补需要按配方理解。EVA-02 对照采用替换，E4-v2 采用融合，'
         '也改变了区域池化和训练配方，当前实验无法单独归因于主干。'),
        ('D-FINE 初始权重及 Objects365 条款如何核验？',
         '核对原始发布资产、发布日期、预训练图像来源和文件 SHA-256。D-FINE-L 的该权重于'
         ' 2024-10-30 公开发布，Objects365 预训练后在 COCO 微调，比赛微调仅使用 A 集。',
         'D-FINE 代码是 Apache-2.0。对应版本的上游 README 指出，Objects365 衍生权重可能受数据集条款约束，'
         '商用授权需另行确认。下表列出最终方案五项初始权重的核验记录。'),
        ('40 个权重推理多久？如何走向临床部署？',
         f'归档 GPU 运行处理 160 图约 {archive_minutes:.1f} 分钟，平均 {run["ms_per_image"]/1000:.2f} 秒每图。'
         '这是五折、每图一百二十个检测视角的竞赛配置。部署先验证减折、减视角后的高阈值恶性 AP 与漏检。',
         f'归档 Stage 1 用时 {run["stage1_sec"]:.2f} 秒，Stage 2 用时 {run["stage2_sec"]:.2f} 秒。'
         '目前缺少同配置的 CPU 实测。可先对候选框批处理并共享特征，再评估蒸馏到单折单流，'
         '以独立队列的恶性召回、校准和目标设备延迟决定是否部署。'),
        ('为什么高 IoU 的恶性结节仍会判为良性？',
         '交并比衡量位置吻合。部分恶性结节在单张灰阶切面上轮廓光整、呈椭圆，'
         '与良性表型重叠。后验可能偏向良性，尾部次类保留恶性提示，临床仍需复核。',
         '图 6 的 e–g 首框 IoU 为 0.957–0.974，主类别仍为良性。图版只支持灰阶外观的定性解读，'
         '扫查多切面及其他诊断信息未纳入本实验。'),
        ('数据集 A 去重分组与固定末轮怎样约束泄露？',
         f'先用像素哈希、pHash 和相似度候选筛查，再复核同源图。'
         f'{d["duplicates"]} 组同源图整组入折，{d["dataset"]["images"]} 图保留为 {d["dataset"]["groups"]} 个组。'
         '训练轮数预先固定，只用末轮或末轮 EMA 生成折外预测。',
         f'Bootstrap 按组、按折及类别分层配对，共 {d["draws"]:,} 次。'
         '缺少患者级识别码时，仅能隔离识别出的重复及疑似同源图。B 集在冻结配置后推理，质检只看覆盖与一致性。'),
    )
    for index, (question, answer, detail) in enumerate(cards, 1):
        core.extend((f'### {index}. {question}', '', f'**现场答法**  {answer}', '', f'**追问备查**  {detail}', ''))
    core.extend(('## 初始权重核验备查', '', checkpoint_table(), '',
                 '复核口径统一为数据集 A 五折折外。官方分采用 Ultralytics 评分，消融表采用 COCO 评分。'
                 '置信区间来自按组配对 Bootstrap，逐项估计未经多重比较校正。', ''))
    return '\n'.join(core)


def privacy_patterns():
    terms = {'juicehey', 'zhaopeizhuo', 'stu1', str(Path.home()), '队名', '队伍名称', '团队名称',
             '成员姓名', '导师', '课题组', '大学', '学院', '研究院', '研究所', '实验室', '医院',
             '一句话总结', '最有价值的后续方向', '值得注意的是', '总的来说', '从某种意义上',
             '提供了新的视角', '具有重要意义', '未来可以进一步探索'}
    for key in ('user.name', 'user.email'):
        process = subprocess.run(['git', 'config', '--get', key], cwd=ROOT, capture_output=True,
                                 text=True, check=False)
        identity = process.stdout.strip()
        if identity and identity.casefold() not in {'codex', 'user', 'root', 'openai', 'assistant'}:
            terms.add(identity)
    return [*(re.compile(re.escape(term), re.IGNORECASE) for term in sorted(terms)),
            re.compile(r'(?i)/home/|[A-Z]:[\\/]Users[\\/]|file://|[.A-Z0-9_%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}'),
            re.compile(r'\b(?:university|hospital|institute|laboratory)\b', re.IGNORECASE),
            re.compile(r'不是.{0,18}而是|不只是.{0,18}更是|提供.{0,8}新的视角')]


def verify(pptx_path, markdown):
    from pymupdf import open as open_pdf

    patterns = privacy_patterns()

    def scan(value, location):
        value = unicodedata.normalize('NFKC', value)
        if any(pattern.search(value) for pattern in patterns):
            raise ValueError(f'Anonymity or wording check failed in {location}')

    scan(markdown, 'speaker guide')
    notes_in_script = re.findall(r'^### 第 \d+ 页[^\n]*\n\n([^\n]+)', markdown, flags=re.MULTILINE)
    assert tuple(notes_in_script) == NOTES
    png_digests = set()
    for name in FIGURE_NAMES:
        path = FIGURES / f'{name}.png'
        png_digests.add(hashlib.sha256(path.read_bytes()).digest())
        with Image.open(path) as image:
            assert min(image.info['dpi']) > 590
            scan(' '.join(str(v) for v in image.info.values() if isinstance(v, str)), name + ' PNG metadata')
        with open_pdf(FIGURES / f'{name}.pdf') as pdf:
            scan(' '.join(str(v) for v in pdf.metadata.values() if v), name + ' PDF metadata')
            scan(' '.join(page.get_text() for page in pdf), name + ' figure labels')
    with ZipFile(pptx_path) as zip_file:
        media = [name for name in zip_file.namelist() if name.startswith('ppt/media/')]
        assert len(media) == 6 and {hashlib.sha256(zip_file.read(name)).digest() for name in media} == png_digests
        for name in zip_file.namelist():
            if not name.endswith(('.xml', '.rels')):
                continue
            xml = ET.fromstring(zip_file.read(name))
            for node in xml.iter():
                scan(node.text or '', name)
                for attribute in node.attrib.values():
                    scan(attribute, name)
                if node.tag.endswith('}p'):
                    scan(''.join(element.text or '' for element in node.iter() if element.tag.endswith('}t')), name)
    final = Presentation(pptx_path)
    assert len(final.slides) == 10 and sum(DURATIONS) == 300
    assert (final.slide_width, final.slide_height) == (Inches(WIDTH), Inches(HEIGHT))
    assert final.core_properties.author == final.core_properties.last_modified_by == final.core_properties.comments == ''
    assert tuple(slide.notes_slide.notes_text_frame.text for slide in final.slides) == NOTES
    for index, slide in enumerate(final.slides, 1):
        images = [shape for shape in slide.shapes if shape.shape_type == MSO_SHAPE_TYPE.PICTURE]
        assert len(images) == int(index in (3, 4, 5, 6, 8, 9))
        for picture in images:
            w, h = picture.image.size
            assert abs(picture.height - picture.width * h / w) <= 1
            assert picture.crop_left == picture.crop_top == picture.crop_right == picture.crop_bottom == 0
    table, = (shape.table for shape in final.slides[6].shapes if shape.has_table)
    assert len(table.rows) == 9
    characters = sum(len(re.findall(r'[\u3400-\u9fff]', paragraph)) for paragraph in NOTES)
    assert 1100 <= characters <= 1250
    return characters


def main():
    data = collect_results()
    markdown = script_text(data)
    presentation = build(data)
    with TemporaryDirectory(prefix='.defense-r6-', dir=DOCS) as temp:
        temp = Path(temp)
        deck, guide = temp / PPTX.name, temp / SCRIPT.name
        presentation.save(deck)
        guide.write_text(markdown, encoding='utf-8')
        characters = verify(deck, guide.read_text(encoding='utf-8'))
        deck.replace(PPTX)
        guide.replace(SCRIPT)
    print(f'Slides: 10 | figures: 6 | timed notes: 300 s | anonymity: PASS | speaking text: {characters:,} Chinese characters')


if __name__ == '__main__':
    main()
