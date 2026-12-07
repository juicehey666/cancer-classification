#!/usr/bin/env python3
"""Build the anonymous eight-page R6 competition report from archived evidence."""

import csv
import hashlib
import io
import json
import os
import re
from collections import Counter
from html import escape
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf
from fontTools import subset
from fontTools.ttLib import TTCollection

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIGURES = DOCS / "figures_r6"
OUTPUT = DOCS / "technical_report.pdf"
CJK = Path("/usr/share/fonts/opentype/noto")
LATIN = Path("/usr/share/fonts/truetype/dejavu")

BASE = "BASE_R5ab"
E2 = "E2_Decoupled_VarVoting_R5abSeed_Tri18v_q18"
E3A = "E3a_SymEpistemic_VV"
E3C = "E3c_NestedOOF_BiasCalib_SymEpistemic_lam0.5"
SEP = "E5a_4Stream_SepSeeds_SymEpistemic"
BAL = "E5a_Bal3Fam_DF12v_SymEpistemic"
RAW = "E5a_RawCount_DF12v_SymEpistemic"
CAL = "_BiasCalib_lam0.5"
FUSION = "Det60_All4S2_40"
DUAL = "cmSafeDual_beta0.75"
ORIGINAL = "cmSafeDual_beta1.0"
STRICT = "1Cls"
TITLE = "四流对称认知融合与全图四分区校准：ISICDM 2026 乳腺超声结节高精度检测与良恶性分类技术报告"
SUBTITLE = "ISICDM 2026 挑战赛赛道二 · 严格非医学开源预训练与数据集 A 零泄露五折验证体系"
RUNNING_HEAD = "ISICDM 2026  挑战赛赛道二"
RUNNING_FOOT = "乳腺超声结节检测与良恶性分类"

CSS = """
@font-face { font-family: Report; src: url(DejaVuSans.ttf); }
@font-face { font-family: Report; font-weight: bold; src: url(DejaVuSans-Bold.ttf); }
@font-face { font-family: Han; src: url(NotoSansCJKsc-Regular.otf); }
@font-face { font-family: Han; font-weight: bold; src: url(NotoSansCJKsc-Bold.otf); }
@font-face { font-family: Mono; src: url(DejaVuSansMono.ttf); }

body { font-family: Han, Report, sans-serif; font-size: 10.1pt; line-height: 1.49;
       color: #172B42; margin: 0; }
h1, h2, h3 { page-break-after: avoid; }
h1 { font-size: 15.6pt; color: #1B365D; line-height: 1.3;
     border-bottom: 0.75pt solid #CBD5E1; padding-bottom: 5pt; margin: 0 0 10pt; }
h2 { font-size: 11.2pt; color: #0D766E; margin: 10pt 0 4pt; line-height: 1.36; }
h3 { font-size: 10pt; color: #1B365D; margin: 8pt 0 3pt; }
p { margin: 0 0 6.5pt; }
strong { color: #1B365D; }
.title { font-size: 20pt; margin: 1pt 0 9pt; line-height: 1.35; color: #1B365D; font-weight: bold; }
.subtitle { font-size: 10pt; color: #0D766E; padding-bottom: 9pt;
            border-bottom: 2pt solid #0D9488; margin: 0 0 11pt; }
.panel { background-color: #EFF6FF; border-left: 2.5pt solid #1B365D;
         padding: 8pt 10pt 3pt; margin: 5pt 0 13pt; }
.panel h2 { margin-top: 0; }
.note { font-size: 8.65pt; line-height: 1.4; color: #405570; margin-bottom: 7pt; }
.hash { font-family: Mono; font-size: 8.2pt; color: #30445E; }
.math { background-color: #F0FDFA; border-left: 2pt solid #0D9488;
        text-align: center; padding: 5pt 6pt; margin: 4pt 0 7pt;
        font-size: 10pt; line-height: 1.45; color: #134E4A; }
code { font-family: Mono, Han, monospace; }
.command { font-family: Mono; font-size: 8.25pt; line-height: 1.46; white-space: pre;
           padding: 6pt 8pt; background-color: #EFF6FF; margin: 4pt 0 8pt; }
.figure { margin: 5pt 0 9pt; text-align: center; page-break-inside: avoid; }
.caption { font-size: 8.8pt; line-height: 1.4; text-align: left; color: #405570; margin: 2pt 0 0; }
.tabletitle { font-size: 9.2pt; font-weight: bold; color: #1B365D; margin: 7pt 0 3pt; }
table { width: 100%; border-collapse: collapse; border-bottom: 1pt solid #1B365D;
        border-top: 1pt solid #1B365D; margin: 0 0 6pt; font-size: 8.45pt; line-height: 1.25; }
th { background-color: #F1F5F9; border-bottom: 0.7pt solid #1B365D; color: #1B365D; }
td, th { padding: 3.6pt 4pt; vertical-align: middle; text-align: center; }
.left td, .left th, td:first-child, th:first-child { text-align: left; }
.compact td, .compact th { padding: 2.9pt 3.8pt; font-size: 8.14pt; }
.dense td, .dense th { padding: 2.5pt 3.5pt; font-size: 8.1pt; }
.blue td { background-color: #EFF6FF; }
.teal td { background-color: #F0FDFA; font-weight: bold; }
.refs p { font-family: Report, Han; font-size: 9.5pt; line-height: 1.34;
          margin: 0 0 8pt 20pt; text-indent: -20pt; }
.method-page { line-height: 1.63; }
.method-page h2 { margin-top: 15pt; }
.method-page .math { padding-top: 8pt; padding-bottom: 8pt; }
.case-page { font-size: 9.7pt; line-height: 1.39; }
.case-page p { margin-bottom: 5pt; }
.case-page h2 { margin-top: 7pt; }
.case-page .figure { margin-top: 2pt; margin-bottom: 4pt; }
"""

FIGURES_BY_NUMBER = (
    "fig1_r6_architecture.png",
    "fig2_r0_to_e5a_progression.png",
    "fig3_epistemic_ablation_forest.png",
    "fig4_stage2_anat4zone_calibration.png",
    "fig5_subgroup_fold_cm_r6.png",
    "fig6_clinical_r5ab_vs_e5a_cases.png",
)


def load_json(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def archive(stage):
    return load_json(f"outputs/r6_{stage}/{stage}_results.json")


def score(result):
    return result["ult"]["score_100"]


def interval(bounds):
    return f"[{bounds[0]:+.3f}, {bounds[1]:+.3f}]"


def figure(number, caption, width=515):
    filename = FIGURES_BY_NUMBER[number - 1]
    return (
        f'<div class="figure"><img src="{filename}" style="width:{width}pt">'
        f'<p class="caption"><strong>图 {number}</strong>　{caption}</p></div>'
    )


def table(number, caption, headers, rows, css="", highlights=None, widths=None):
    highlights = highlights or {}
    widths = widths or [None] * len(headers)
    heading = "".join(
        f'<th style="width:{width}%">{header}</th>' if width else f"<th>{header}</th>"
        for header, width in zip(headers, widths, strict=True)
    )
    body = []
    for index, row in enumerate(rows):
        cells = "".join(f"<td>{value}</td>" for value in row)
        body.append(f'<tr class="{highlights.get(index, "")}">{cells}</tr>')
    return (
        f'<p class="tabletitle">表 {number}　{caption}</p>'
        f'<table class="{css}"><thead><tr>{heading}</tr></thead><tbody>'
        + "".join(body) + "</tbody></table>"
    )


def csv_predictions(path, gt):
    names = {Path(name).stem: name for name in gt}
    predictions = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = names[row["image_id"]]
            predictions.setdefault(name, []).append({
                "cls": int(row["class_id"]),
                "conf": float(row["score"]),
                "bbox": [float(row[key]) for key in ("xc", "yc", "bw", "bh")],
            })
    return predictions


def historical_metrics(replay):
    """Fill missing native AP columns by rerunning the archived predictions on CPU."""
    import eval_official as native

    gt = native.load_gt_from_splits(ROOT / "splits/splits_5fold.csv", ROOT / "datasetA_train/labels")
    rounds = load_json("outputs/r3_audit/official_score_alignment.json")
    sprint = load_json("outputs/sprint_b_ensemble/champion_forensic_audit.json")
    r3 = sprint["R3_Primary_1Cls"]
    r4 = sprint["Ens_yv8m+rtdetr_cmSafeDual"]
    replay_path = ROOT / "outputs/r6_e5b/replay_audit_r6_fp16/predictions.csv"
    sources = (
        (rounds["R0_raw"]["ultralytics"], rounds["R0_raw"]["coco_100"], None,
         native.load_pred("outputs/yolo11m_640_last80/oof_preds.json")),
        (r3["ult"], r3["coco_score"], r3["ult"]["score_100"],
         native.load_pred("outputs/sprint_b_ensemble/verified_oof_R3_Primary_1Cls.json")),
        (r4["ult"], r4["coco_score"], score(sprint["Ens_yv8m+rtdetr_1Cls"]),
         native.load_pred("outputs/sprint_b_ensemble/verified_oof_Ens_yv8m+rtdetr_cmSafeDual.json")),
        (replay["ult"], replay["coco_score_100"], None, csv_predictions(replay_path, gt)),
    )
    results = []
    original = native.ap_per_class
    for archived, coco, strict, predictions in sources:
        # Capture the class-by-IoU grid returned to the repository's native scorer.
        grids = []

        def capture(*args, **kwargs):
            evaluated = original(*args, **kwargs)
            grids.append(evaluated[5])
            return evaluated

        with patch.object(native, "ap_per_class", side_effect=capture):
            current = native.eval_ultralytics_native(gt, predictions)
        if abs(current["score_100"] - archived["score_100"]) > 1e-8:
            raise ValueError("Archived score and native AP recomputation disagree.")
        malignant = grids[0][1]
        ult = {**archived, "ap_by_iou": {
            f"{threshold:.2f}": {"malignant": malignant[index]}
            for index, threshold in enumerate(native.AP_IOU_THRS)
        }}
        results.append(({"ult": ult, "coco": {"score_100": coco}}, strict))
    return results


def approved(e5, geometry=SEP, mode=DUAL, q24=False):
    formula = FUSION + "_q24" if q24 else FUSION
    return e5["detection"][geometry][formula][mode]


def progression(e2, e3, e4, e5, replay):
    r0, r3, r4, fp16 = historical_metrics(replay)
    e2_dual = e2["variants"][E2 + "_beta0.75_cmSafe"]
    e2_strict = e2["variants"][E2 + "_1Cls"]
    e4_modes = e4["detection"][E3C]["E4v2ab_Det60_All4S2_40"]
    return [
        ("R0 · YOLO11m 单阶段", *r0),
        ("R3 · 翻转 WBF + Tight", *r3),
        ("R4 · 双范式 + 尾校准", *r4),
        ("R5ab · 一致度 + BoxMask", e5["references"][BASE][ORIGINAL], score(e5["references"][BASE][STRICT])),
        ("E2 · D-FINE 解耦精修", e2_dual, score(e2_strict)),
        ("E3a · 对称认知投票", e3["variants"][E3A][DUAL], score(e3["variants"][E3A][STRICT])),
        ("E3c · 四边半收缩", e3["variants"][E3C][DUAL], score(e3["variants"][E3C][STRICT])),
        ("E4-v2 · 四分区判别", e4_modes[DUAL], score(e4_modes[STRICT])),
        ("E5-A · 四流零参", approved(e5), score(approved(e5, mode=STRICT))),
        ("E5-A · R6 主选", approved(e5, SEP + CAL, q24=True), score(approved(e5, SEP + CAL, STRICT, q24=True))),
        ("交付脚本 · FP16 回读", *fp16),
    ]


def progression_table(progression_rows):
    rows = []
    for name, result, strict in progression_rows:
        u = result["ult"]
        ap = u["ap_by_iou"]
        rows.append((name, f"{score(result):.3f}", f'{result["coco"]["score_100"]:.3f}',
                     f'{u["mAP50_95"]:.4f}', f'{u["mAP50"]:.4f}', f'{u["mal_AP50"]:.4f}',
                     f'{ap["0.90"]["malignant"]:.3f} / {ap["0.95"]["malignant"]:.3f}',
                     "—" if strict is None else f"{strict:.3f}",
                     f'{u["macro_P_bestF1"]:.3f} / {u["macro_R_bestF1"]:.3f}'))
    return table(
        2, "数据集 A 五折折外检测与 CSV 回读结果",
        ("方案", "官方<br>总分", "COCO<br>总分", "mAP<br>@50:95", "mAP<br>@50", "恶性 AP<br>@50",
         "恶性 AP<br>@90 / @95", "1Cls", "Best-F1<br>宏 P / R"),
        rows, "compact", {3: "blue", 8: "blue", 9: "teal", 10: "blue"},
        (24, 8, 8, 9, 8, 8, 13, 8, 14),
    )


def ablation_rows(e2, e3, e4, e5, champion):
    early = archive("e1")["variants"]
    eva = archive("e4")["detection"][E3C]["E4b_EVA02_ReplaceS2"][DUAL]
    r5 = load_json("outputs/round5b_roi_refiner/round5b_ablation_summary.json")
    r5_text = (DOCS / "round5_literature_ablation_report.md").read_text(encoding="utf-8")

    def prior(key):
        line = next(line for line in r5_text.splitlines() if line.startswith(f"| `{key}`"))
        bounds = re.search(r"\[([+-]?[\d.]+), ([+-]?[\d.]+)\]", line)
        return r5[key]["coco_score"] - r5["BASE_R4_cmSafeDual"]["coco_score"], tuple(map(float, bounds.groups()))

    def comparison(result, reference):
        stats = result["comparisons"][reference]
        if "coco" in stats:
            item = stats["coco"]["score_100"]
            return item["delta"], item["ci95"]
        item = stats["score_100"]
        return item["delta_coco"], item["ci95"]

    e3_variants = e3["variants"]
    e3_control = E2 + "_beta0.75"
    edge_contrast, = [name for name in e3_variants if name.endswith("_EdgeContrast_Blend")]
    tested = [
        ("ROI Refiner [12]", "R4", prior("5b_A_BoxOnly_1step"), "舍弃 · 单步框残差降低高 IoU 贴合"),
        ("Learned IoU-Net [10–11]", "R4", prior("5b_B_IoUNet_a0.5"), "舍弃 · 学习排序未带来稳定收益"),
        ("E1b 边界元分类 [16]", "R5ab", comparison(early["E1b_1_Logits+BoundaryUnc_C=0.1"], BASE),
         "舍弃 · 观测分差为负"),
        ("E3-B 最小四分位放大", "E2", comparison(e3_variants["E3b_Zoom_Replace_Q1only"][DUAL], e3_control),
         "舍弃 · 替换原图定位的收益未获支持"),
        ("E3-C1 边缘对比 [13]", "E2", comparison(e3_variants[edge_contrast][DUAL], e3_control),
         "舍弃 · 局部梯度易受散斑和邻近组织影响"),
        ("E4-v1 EVA-02 ViT", "E3c", comparison(eva, f"{E3C}/{DUAL}"),
         "舍弃 · 替换旧分支使检测分下降"),
        ("E1 后验 β = 0.75", "R5ab", comparison(early["E1c_4_DecoupledRankPower_beta=0.75"], BASE),
         "采纳 · 配合尾部排序及工作点限幅"),
        ("E2 三族解耦 [4]", "R5ab", comparison(e2["variants"][E2 + "_beta0.75_cmSafe"], BASE),
         "采纳 · 第三范式提供互补定位"),
        ("E3-A 对称认知投票 [5]", "E2", comparison(e3_variants[E3A][DUAL], e3_control),
         "采纳 · 缓解视图方差权重不对称"),
        ("E3-C2 四边半收缩", "E2", comparison(e3_variants[E3C][DUAL], e3_control),
         "采纳 · 修正折外系统边偏差"),
        ("E4-v2 全图四分区 [6–8]", "E3c", comparison(e4["detection"][E3C]["E4v2ab_Det60_All4S2_40"][DUAL],
                                                       f"{E3C}/{DUAL}"),
         "采纳 · 改善判别，检测增益较小"),
        ("E5-A 四流零参", "E3a", comparison(approved(e5), f"{E3A}/{DUAL}"),
         "保留 · 无残差标定"),
        ("E5-A 四流主选", "R5ab", comparison(champion, f"{BASE}/{ORIGINAL}"),
         "采纳 · 独立种子、半收缩及全视图排序"),
    ]
    return [(name, ref, f"{delta:+.3f}", interval(ci), conclusion)
            for name, ref, (delta, ci), conclusion in tested]


def audit_weights():
    audit = (DOCS / "checkpoints_compliance.md").read_text(encoding="utf-8")
    inventory = (
        ("yolov8m.pt", "yolov8m.pt", "COCO 2017"),
        ("rtdetr-l.pt", "rtdetr-l.pt", "COCO 2017"),
        ("dfine_l_obj2coco_e25.pth", "dfine_l_obj2coco_e25.pth", "Objects365 → COCO 2017"),
        ("convnext_small.fb_in22k_ft_in1k_384", "convnext_small.<br>fb_in22k_ft_in1k_384", "ImageNet-22K → 1K"),
        ("swin_base_patch4_window12_384.ms_in22k_ft_in1k",
         "swin_base_patch4_window12_384.<br>ms_in22k_ft_in1k", "ImageNet-22K → 1K"),
    )
    rows = []
    for identifier, label, pretrained in inventory:
        record = next(line.split("|") for line in audit.splitlines() if f"`{identifier}`" in line)
        assert pretrained.split()[0].split("-22K")[0] in record[6]
        date = re.search(r"\d{4}-\d{2}-\d{2}", record[5])[0]
        digest = re.search(r"[a-f0-9]{64}", record[8])[0]
        assert date < "2026-10-10"
        license_text = escape(record[7].strip())
        rows.append((label, date, pretrained, license_text, f"<code>{digest[:12]}</code>"))
    split_hash = re.search(r"SHA256: ([a-f0-9]{64})", audit)[1]
    assert split_hash == hashlib.sha256((ROOT / "splits/splits_5fold.csv").read_bytes()).hexdigest()
    return rows, split_hash


def bibliography():
    source = (DOCS / "references.bib").read_text(encoding="utf-8")
    kinds = {"software": "CP/OL", "inproceedings": "C", "article": "J",
             "misc": "EB/OL", "incollection": "M"}
    references = []
    for entry in re.finditer(r"(?ms)^@(\w+)\{[^\n]+\n(.*?)^\}", source):
        kind, body = entry.groups()
        fields = {key.lower(): value.replace("{", "").replace("}", "")
                  for key, value in re.findall(r"(?m)^\s*(\w+)\s*=\s*\{(.*)\}\s*,?\s*$", body)}
        title = fields["title"]
        venue = fields.get("journal") or fields.get("booktitle")
        if venue:
            venue = venue.replace(" -- ", "–")
            title += f"[{kinds[kind]}]" + (f"//{venue}. " if kind != "article" else f". {venue}. ")
        else:
            title += f"[{kinds[kind]}]. "
        if "edition" in fields:
            title += f'{fields["edition"]} ed. '
        if "version" in fields:
            title += f'v{fields["version"]}. '
        title += fields["year"]
        if "volume" in fields:
            title += f', {fields["volume"]}'
        if "number" in fields:
            title += f'({fields["number"]})'
        if "pages" in fields:
            title += f': {fields["pages"].replace("--", "–")}'
        identifier = fields.get("doi")
        if identifier:
            title += f". DOI {identifier}"
        elif "url" in fields:
            title += f'. {fields["url"]}'
        references.append(f"<p>[{len(references) + 1}] {escape(title)}.</p>")
    assert len(references) >= 20
    return '<div class="refs">' + "".join(references) + "</div>"


def introduction(e2, e4, e5, history, replay, a_meta, b_meta, split_hash):
    base, champion = history[3][1], history[9][1]
    strict_delta = approved(e5, SEP + CAL, STRICT, q24=True)["comparisons"][f"{BASE}/{STRICT}"]
    strict_delta = strict_delta["official"]["score_100"]
    delta = champion["comparisons"][f"{BASE}/{ORIGINAL}"]
    data, bootstrap = e5["dataset"], e5["bootstrap"]
    classification = e4["classification"][E3C]["metrics"]
    new = classification["p_e4v2ab_mean"]
    old = [classification[k]["fraction_abs_logit_ge_4_2"] for k in ("p_tight_old", "p_mask_old")]
    a, b = a_meta["resolutions"], b_meta["resolutions"]
    assert set(b) <= set(a)
    split = ROOT / "splits/splits_5fold.csv"
    with split.open(newline="", encoding="utf-8") as handle:
        split_rows = list(csv.DictReader(handle))
    group_lengths = Counter(row["group_id"] for row in split_rows)
    duplicates = [size for size in group_lengths.values() if size > 1]
    groups_by_fold = {(row["group_id"], row["fold"]) for row in split_rows}
    class_counts = Counter(row["cls"] for row in split_rows)
    assert len(group_lengths) == len(groups_by_fold) == data["groups"] == e2["compliance"]["duplicate_isolated_groups"]
    assert len(split_rows) == data["images"] and split_hash == e2["compliance"]["split_sha256"]
    ap_before, ap_after = [r["ult"]["ap_by_iou"] for r in (base, champion)]
    ap90 = [ap["0.90"]["malignant"] for ap in (ap_before, ap_after)]
    ap95 = [ap["0.95"]["malignant"] for ap in (ap_before, ap_after)]
    title = TITLE.replace("2026 乳", "2026<br>乳")
    return f"""
<p class="title">{title}</p>
<p class="subtitle">{SUBTITLE}</p>
<div class="panel">
<h2>摘要</h2>
<p>为提高乳腺超声结节高 IoU 定位及良恶性置信度排序，本方案融合三种检测范式的四个独立流，
并以全图四分区特征补充二阶段判别。在数据集 A 固定末轮五折折外评测中，
官方分由 R0 <strong>{score(history[0][1]):.2f}</strong>、R5ab <strong>{score(base):.3f}</strong> 提升到 R6/E5-A
<strong>{score(champion):.3f}</strong>（较 R0 {score(champion)-score(history[0][1]):+.2f}，
较 R5ab {delta["official"]["score_100"]["delta"]:+.3f}，{int(delta["official"]["score_100"]["p_boot"] * bootstrap["resamples"] / 2)}/{bootstrap["resamples"]:,}
次配对 Bootstrap 反向抽样，{delta["fold_win_count"]}/{data["folds"]} 折提高）。
严格单框单类从 {history[3][2]:.3f} 升到 {history[9][2]:.3f}（{strict_delta["delta"]:+.3f}，
<i>p</i> = {strict_delta["p_boot"]:.4f}）。
恶性 AP@90 从 {ap90[0]:.3f} 升到 {ap90[1]:.3f}，AP@95 从 {ap95[0]:.3f} 升到 {ap95[1]:.3f}（{ap95[1]/ap95[0]:.2f}×）。
匹配结节中，新四分区双分支的极端 logit 比例为 {new["fraction_abs_logit_ge_4_2"]:.1%}，
旧单分支为 {old[0]:.1%}–{old[1]:.1%}，新双分支 ROC-AUC 为 {new["roc_auc"]:.4f}。
独立离线脚本以 FP16 存储权重完成推理与 CSV 回读，得分 {replay["official_score_ult"]:.3f}（绝对分差 {replay["abs_diff_ult"]:.3f}）。</p>
</div>
<h1>1　问题建模与防泄露数据治理</h1>
<h2>1.1　超声物理与评价目标</h2>
<p>二维灰阶乳腺超声的散斑、衰减与声束方向影响病灶边缘和后方回声。纵横比、边缘毛刺及后方声影可提示恶性，
但不同组织与成像条件下表现可重叠 [18–20]。数据集 A 含 {data["images"]} 张图（良性 {class_counts["0"]}、恶性
{class_counts["1"]}），覆盖 {len(a)} 种分辨率，涵盖 B 集全部 {len(b)} 种分辨率。分辨率仅反映可观测的采集异质性。
赛题以 10 个 IoU 阈值（0.50 至 0.95，每 0.05 取一点）计分，高阈值要求四条框边同时贴合标注。</p>
<h2>1.2　分组、选轮与冻结顺序</h2>
<p>以精确哈希和 pHash 聚类，把 {len(duplicates)} 组重复或近重复图像（{sum(duplicates)} 张）绑定进同一折，
得到 {data["groups"]} 个互斥图像组，并兼顾类别与分辨率分层。五折划分固定为 <code>splits/splits_5fold.csv</code>。
检测器使用固定末轮 <code>last.pt</code> 或末轮 EMA，分类器使用固定轮数 EMA，避免外折早停与选轮。
裁决采用按折和类别分层的 {bootstrap["resamples"]:,} 次组级配对 Bootstrap，联合查看区间和逐折差值。
研发闭环限定在 A 集。B 集仅在配置冻结后用于无标签自动推理和质检。</p>
<p class="note">划分 SHA-256　<span class="hash">{split_hash}</span></p>
{figure(1, "R6 总览。四个检测流完成候选框匹配、独立流内投票与去重。全图分区和旧裁剪分支共同估计恶性概率，随后按统一工作点输出主类与低分次类。")}
"""


def methods(e3, e4, e5):
    standalone = e5["standalone"]
    first = standalone["Single_dfinel_s2026"]
    second = standalone["Single_dfinel_s20270"]
    bag = standalone["Bagged_dfinel_2seed_12v"]
    pr = [r["classification_common_top1_matched"]["pr_auc_average_precision"] for r in (first, second, bag)]
    recovered = len(second["recovered_e2_malignant_misses"])
    misses = len(first["malignant_miss_filenames"])
    original_share = e3["shares"][E2]["after_nms"]["families"]["dfinel"]["conditional_fraction"]
    offsets = [
        mean(record["lambda"] * record["median_signed_gt_minus_prediction_px"][axis]
             for record in e5["bias_calibration"][SEP].values())
        for axis in range(4)
    ]
    px = ", ".join(f"{value:+.2f}" for value in offsets)
    extreme = e4["classification"][E3C]["metrics"]
    d = extreme["p_e4v2ab_mean"]
    return f"""
<h1>2　核心方法</h1>
<h2>2.1　物理保真增强与三范式四流检测</h2>
<p>保留水平翻转、小角度旋转与轻度灰阶扰动，禁用垂直翻转及 90° 旋转以保持声束深度方向与后方声影的空间关系。
超声增强对照研究 [17] 为这些选择提供依据。
YOLOv8m-640 [1] 由局部密集特征与分布焦点损失（DFL）回归边界。
RT-DETR-l-640 [3] 将全局编码与可变形查询结合，查询保留阈值为 0.025。
D-FINE-L [4] 使用 33 个离散位置的原生 FDR 分布精修，两个训练流采用独立的基础种子 s2026 和 s20270，各折加折索引。</p>
<p>第二种子追回了 E2 单种子 {misses} 例恶性 Top-1 定位遗漏中的 {recovered} 例，同时引入
{len(second["new_malignant_misses_vs_e2"])} 例新的定位遗漏。在共同匹配队列中，两单流恶性 PR-AUC
分别为 {pr[0]:.4f} 和 {pr[1]:.4f}，双种子集成为 {pr[2]:.4f}。</p>
<h2>2.2　四流对称认知投票与亚像素标定</h2>
<p>基准框由 YOLO 与 RT-DETR 在 640 尺度的原向及水平翻转视图产生。核心 WBF [9] 以 IoU 0.55 聚类、
0.68 选核心并按定位分平方加权。576 和 704 辅助视图以 IoU 0.65 仅精修坐标。
E2 使用只在 D-FINE 可得的偶然方差直接参与跨流竞争，该流在去重后的匹配候选中仅获
{min(original_share.values()):.1%}–{max(original_share.values()):.1%} 的逐边条件权重。
合池的 Bal3Fam 和 RawCount 同时把跨种子位移计入同一流的散布。RawCount 还会随池内视图数增加而放大强度。</p>
<div class="math"><i>w</i><sub>m,e</sub> = <i>S</i><sub>m</sub> / (τ<sub>m,e</sub><sup>2</sup> + σ<sub>px,e</sub><sup>2</sup>)
　　<i>b</i><sub>e</sub> = Σ<sub>m</sub><i>w</i><sub>m,e</sub> μ<sub>m,e</sub> / Σ<sub>m</sub><i>w</i><sub>m,e</sub></div>
<p>SepSeeds 单独估计每流每边均值 μ 和加权认知散布 τ<sup>2</sup>，沿用精度加权 [5]。
<i>S</i><sub>m</sub> 为流内匹配视图的定位分平方和。σ<sub>px,e</sub><sup>2</sup> 是归一化的一像素量化方差，
横、纵边分别取 1/(12<i>W</i><sup>2</sup>) 与 1/(12<i>H</i><sup>2</sup>)。
FDR 偶然方差仅用于 D-FINE 流内加权。单视图流借用有重复视图的流的平均散布。校正后按 IoU 0.55 去重。</p>
<p>四边半收缩对每个外折仅用其余折的匹配 Top-1 折外框，取 <i>GT − 预测</i> 的像素残差中位数再乘 0.5。
测试集 B 使用训练阶段五组校正常数的均值，按左、上、右、下约为 <code>[{px}] px</code>。
A 集无残差校正对照为 {score(approved(e5)):.3f}，见表 2。排序乘以 √<i>q</i><sub>24</sub>，
<i>q</i> 为校正框对 24 个原向或翻转尺度视图中符合 IoU ≥ 0.55 的逐视图最佳匹配取等权平均。B 集推广到 120 视图。
无匹配取 0.50。该一致度无需另训练质量头。</p>
<h2>2.3　全图四分区判别与 Det60_All4S2_40</h2>
<p>沿用框引导和多区域建模 [14–15]，在带框掩膜的全图上用 ConvNeXt-S 四分区 v2（512）和层级 Swin-B（384）[6–7]
提取瘤内、瘤周及后方声影区，第四区取有效图像内扣除瘤周扩框和后方区后的参考组织，涵盖侧方背景。
按特征网格覆盖面积池化，拼接瘤内与后方相对参考的差值及三维先验（对数纵横比、对数相对面积、归一化中心深度）。
这里的 v2 指四分区分类头的版本。训练用 0.08 标签平滑、恶性样本权重 √(N<sub>ben</sub>/N<sub>mal</sub>)、
分区表征 Manifold Mixup [8] 与预热 EMA。Mixup 以 0.35 的批级概率同步插值表征、标签与样本权重，
插值系数取 Beta(0.2, 0.2) 抽样后较大的一侧。在匹配框队列，新双分支 LogLoss 为 {d["log_loss"]:.4f}。</p>
<p>检测概率对三族等权，D-FINE 两种子的匹配概率合为一族。缺失该族时回退到 YOLO 和 RT-DETR。
分类概率等权平均 Tight、BoxMask 及两个全图四分区分支，再以检测 0.60、分类 0.40 合成 <i>p</i><sub>f</sub>。</p>
<h2>2.4　工作点一致的贝叶斯尾部校准</h2>
<p>主类按 <i>p</i><sub>f</sub> ≥ 0.50 判为恶性，<i>P</i> = max(<i>p</i><sub>f</sub>, 1 − <i>p</i><sub>f</sub>)。
设 <i>L</i> = <i>s</i><sub>loc</sub>√<i>q</i>，次类保留供低置信度 PR 尾部计分。</p>
<div class="math"><i>c</i><sub>prim</sub> = clip(<i>LP</i><sup>β</sup>, 0, 1)
　　<i>c</i><sub>sec</sub> = clip(0.48<i>L</i>(1 − <i>P</i>)<sup>β</sup>, 0, 0.249)
　　β = 0.75</div>
<p>限幅保证 <i>c</i><sub>sec</sub> &lt; 0.25，故次类在该工作点产生零额外误报。
严格 1Cls 仅发出主类，并设 β = 1。</p>
"""


def training_and_results(manifest, e2, e4, history, a_meta, b_meta):
    by_stream = Counter(Path(record["path"]).parts[0] for record in manifest["files"])
    assert len(by_stream) == 8 and set(by_stream.values()) == {5}
    assert manifest["count"] == sum(by_stream.values())
    assert manifest["total_bytes"] == sum(record["bytes"] for record in manifest["files"])
    restored = sum(record.get("restored_overflow_values", 0) for record in manifest["files"])
    det_epochs = e2["compliance"]["training_epochs"]
    anat_epochs = e4["prediction_coverage"]["ema_epochs"]
    streams = (
        ("YOLOv8m", "640 / RGB", f"{det_epochs} 轮 last", "AdamW 1e-3，批 16", "三尺度 × 2"),
        ("RT-DETR-l", "640 / RGB", f"{det_epochs} 轮 last", "AdamW 1e-4，批 12", "三尺度 × 2"),
        ("D-FINE-L s2026", "640 / RGB", f"{det_epochs} 轮 EMA", "AdamW 2.5e-5 / 2e-4，批 12", "三尺度 × 2"),
        ("D-FINE-L s20270", "640 / RGB", f"{det_epochs} 轮 EMA", "AdamW 2.5e-5 / 2e-4，批 12", "三尺度 × 2"),
        ("ConvNeXt-S Tight", "384 / RGB", "25 轮 EMA", "AdamW 5e-5 / 5e-4，批 16", "原向 + 翻转"),
        ("ConvNeXt-S BoxMask", "384 / RGB+掩膜", "30 轮 EMA", "AdamW，批 16", "原向 + 翻转"),
        ("ConvNeXt-S 4-Zone", "512 / RGB+掩膜", f"{anat_epochs} 轮 EMA", "AdamW 3e-5 / 3e-4，批 12", "原向 + 翻转"),
        ("Swin-B-384 4-Zone", "384 / RGB+掩膜", f"{anat_epochs} 轮 EMA", "AdamW 分层 / 3e-4，批 12", "原向 + 翻转"),
    )
    config = table(1, "八个模型流的训练与推理配置（每流 5 折）",
                   ("模型流", "输入边长 / 通道", "固定末轮", "优化器与学习率", "每折 TTA"),
                   streams, "left compact", {6: "blue", 7: "blue"}, (26, 17, 15, 27, 15))
    return f"""
<h1>3　训练与推理部署配置</h1>
{config}
<p class="note">优化器两档学习率对应主干 / 任务头。D-FINE 采用 5 轮预热，四分区采用 2 轮预热，
随后余弦退火。四分区模型以训练折真实框及合成框抖动训练。检测三尺度为 576、640、704。
Tight 等比缩放紧框，BoxMask 保留不对称上下文与第四通道掩膜。</p>
<p><strong>权重与运行开销。</strong> 交付 {manifest["count"]} 个以 FP16 为主的模型检查点（{manifest["total_bytes"]/2**30:.2f} GiB）。
D-FINE 溢出表保留 {restored} 个超过 FP16 有限范围的 BatchNorm 统计值，加载到 FP32 时恢复。
归档 CUDA 计时中，A 集 {a_meta["export_summary"]["n_images"]} 张折外回放
{a_meta["elapsed_sec"]:.2f} s（{a_meta["ms_per_image"]:.2f} ms/图），每图 {a_meta["detector_views_per_image"]} 个检测视图。
B 集 {b_meta["export_summary"]["n_images"]} 张五折全量推理
{b_meta["elapsed_sec"]:.2f} s（{b_meta["ms_per_image"]:.2f} ms/图），每图 {b_meta["detector_views_per_image"]} 个检测视图，
每候选框 20 个二阶段模型各做原向及水平翻转。</p>
<h1>4　数据集 A 五折验证与独立 FP16 回读审计</h1>
{progression_table(history)}
<p class="note">官方列用 Ultralytics 原生 AP，COCO 列采用 101 点插值 [21] 并沿用同一计分权重。
AP 列为官方口径。1Cls 显示严格单框单类总分，横线表示归档缺少单独核验的该模式值。
回读行的恶性 AP@90、@95 由实际六位小数 CSV 重算。R3 采用 R4 审计中冻结的历史主选。</p>
"""


def validation_and_ablations(e2, e3, e4, e5, champion, strict, replay):
    refs = champion["comparisons"]
    gain = refs[f"{BASE}/{ORIGINAL}"]["official"]["score_100"]
    strict_gain = strict["comparisons"][f"{BASE}/{STRICT}"]["official"]["score_100"]
    e4_gain = refs[f"E4v2_Champion/{DUAL}"]["official"]["score_100"]
    rows = ablation_rows(e2, e3, e4, e5, champion)
    return f"""
{figure(2, "A 集折外演进与高 IoU 边界性能。左图标出各轮主输出和具备独立验证的严格 1Cls 对照。右图实线为恶性 AP，虚线为两类平均 AP。")}
<p>官方分为 75 × mAP@50:95 + 15 × mAP@50 + 10 × 恶性 AP@50。
主选较 R5ab 官方分差 {gain["delta"]:+.3f}（95% CI {interval(gain["ci95"])}），
1Cls 分差 {strict_gain["delta"]:+.3f}（{interval(strict_gain["ci95"])}, <i>p</i> = {strict_gain["p_boot"]:.4f}）。
较 E4-v2 的分差为 {e4_gain["delta"]:+.3f}（{interval(e4_gain["ci95"])}）。
区间是按组分层配对百分位区间，描述 A 集 OOF 变异。对 R5ab 的 0 次反向抽样是有限样本统计量。
独立回读只调用各图未参与训练的对应折，官方分绝对差 {replay["abs_diff_ult"]:.4f}。</p>
<h1>5　深度结果分析</h1>
<h2>5.1　文献驱动的受控消融</h2>
{table(3, "受控对照的 COCO 分差、区间及方案判定", ("假设 / 实验", "对照", "Δ 分", "配对 95% CI", "评估结论"),
        rows, "dense", {10: "blue", 11: "blue", 12: "teal"}, (27, 9, 9, 23, 32))}
<p class="note">各行按相应冻结对照计算。E3-C2 行包括 E3-A 投票。E5-A 主选行包括分类、校准及排序的合并差值。</p>
"""


def calibration_and_subgroups(e4, e5, champion, qa):
    stages = e4["classification"][E3C]
    metrics = stages["metrics"]
    old, new = qa["calibration"]["old"], qa["calibration"]["new"]
    cm = champion["cm_best_f1"]
    cm25 = champion["cm25"]
    size = e5["bootstrap"]["subgroup_counts"]["size_quartile"]
    groups = e5["bootstrap"]["subgroup_counts"]["resolution"]
    size_order = ("Q1", "Q2", "Q3", "Q4")
    res_order = ("768x576", "1024x768", "1260x910", "1552x873", "other_res")
    assert set(size_order) == set(size) and set(res_order) == set(groups)
    base = e5["references"][BASE][ORIGINAL]
    gains = {
        dimension: [f'{results[key]["score_100"] - base["subgroups"][dimension][key]["score_100"]:+.2f}'
                    for key in keys]
        for dimension, keys in (("size_quartile", size_order), ("resolution", res_order))
        for results in [champion["subgroups"][dimension]]
    }
    calibration = f"""
<h2>5.2　二阶段抗饱和与内部泛化</h2>
<p>在 E3c 几何中每图取 IoU ≥ 0.50 且 <i>s</i><sub>loc</sub> 最高的框，得到 {stages["lesions"]} 个
匹配结节（{stages["malignant"]} 个恶性）。该固定候选队列中，旧 Tight 与 BoxMask 的
|logit| ≥ 4.2 比例分别为 {metrics["p_tight_old"]["fraction_abs_logit_ge_4_2"]:.1%} 和
{metrics["p_mask_old"]["fraction_abs_logit_ge_4_2"]:.1%}，新双分支为
{metrics["p_e4v2ab_mean"]["fraction_abs_logit_ge_4_2"]:.1%}。
单分支的 ROC-AUC 和 LogLoss 对比见图 4a。可靠性图以旧双分支平均对比新双分支平均，Brier
从 {old["brier"]:.4f} 变为 {new["brier"]:.4f}，十等宽箱 ECE 从 {old["ece"]:.4f} 变为 {new["ece"]:.4f}。
极端置信度减少伴随整体概率误差小幅上升，两类指标共同界定抗饱和的作用。</p>
{figure(4, "二阶段在同一批匹配结节上的区分性能、极端置信度比例与可靠性。点大小表示分箱样本数。")}
"""
    subgroups = f"""
<p>主选五折官方分为 {" / ".join(f"{v:.2f}" for v in champion["fold_ult_scores"])}。
面积四分位由小到大（Q1–Q4），较 R5ab 分差为 {" / ".join(gains["size_quartile"])}。
按 {"、".join(k.replace("x", "×") for k in res_order if k != "other_res")} 及其余分辨率分组，
分差为 {" / ".join(gains["resolution"])}。最小面积组仅 {size["Q1"]["malignant"]} 个恶性结节。</p>
{figure(5, "五折、面积及分辨率分组与混淆矩阵。列为真值，行为预测。背景列记录误检，背景行记录未匹配的真值。", 503)}
<p>Best-F1 混淆矩阵阈值为 {champion["ult"]["best_f1_conf"]:.3f}（参见图 5c）。
恶性真值中，{cm[1][1]} 例正确、{cm[0][1]} 例归入良性、{cm[2][1]} 例归入背景。
在 0.25，三项分别为 {cm25[1][1]}、{cm25[0][1]}、{cm25[2][1]}。
两个工作点的次类候选均为零。表 2 宏 P/R 取官方原生流程，混淆矩阵采用指定阈值下的定位匹配。</p>
"""
    return calibration, subgroups


def controlled_vote(e5):
    names = (("Bal3Fam", BAL, "两种子合池，按三族平衡强度"),
             ("RawCount", RAW, "两种子合池，保留原始视图计数"),
             ("SepSeeds", SEP, "两种子方差分开估计"))
    rows = [(label, mechanism, f"{score(approved(e5, key)):.3f}", f"{score(approved(e5, key + CAL)):.3f}",
             f"{score(approved(e5, key + CAL, STRICT)):.3f}")
            for label, key, mechanism in names]
    official = score(approved(e5, SEP + CAL, q24=True))
    fixed = score(approved(e5, SEP + CAL))
    return f"""
{figure(3, "消融效应与定位审计。左图为各方案相对指定对照的 COCO 分差及 95% CI。右图比较 Top-1 的高 IoU 命中和两种子融合方式。")}
<table class="compact">
<thead><tr><th>几何融合</th><th>跨种子处理</th><th>零参官方分</th><th>半收缩官方分</th><th>半收缩 1Cls</th></tr></thead>
<tbody>
{"".join('<tr class="teal">' + "".join(f"<td>{value}</td>" for value in row) + "</tr>" if row[0] == "SepSeeds" else
          "<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows)}
</tbody></table>
<p class="note">续表 3　在相同二阶段公式及平衡一致度排序下比较各几何策略，随后把 SepSeeds 主输出
由 {fixed:.3f} 切换至全视图等权后得到 {official:.3f}。该顺序便于分别观察拆分种子与改用 √<i>q</i><sub>24</sub> 的差值。</p>
"""


def clinical(qa):
    audit = qa["clinical"]
    a, b, c, d, e, f, g, h = audit["cases"]
    assert [row["panel"] for row in audit["cases"]] == list("abcdefgh")
    return f"""
<h2>5.3　临床病例剖析与局限</h2>
{figure(6, "A 集代表病例。按定位分选 Top-1，每个去重组最多一例。绿色为真值，橙色虚线为 R5ab，青色和红色分别为 R6 良性和恶性主类框。裁去设备叠字，保留原灰阶与纵横比。")}
<p><strong>四例获益（a–d）。</strong> a 的框已与标注贴合，恶性融合概率由 {a["p_old"]:.3f} 跨过 0.50 至
{a["p_new"]:.3f}，主类得到纠正。b 为恶性定位改善，IoU 从 {b["old_iou"]:.3f} 到 {b["new_iou"]:.3f}，
恶性概率小幅高于决策阈值。良性 c、d 的框分别由 {c["old_iou"]:.3f}、{d["old_iou"]:.3f}
升到 {c["new_iou"]:.3f}、{d["new_iou"]:.3f}，主要收益来自边界贴合。</p>
<p><strong>三例高重叠误判与一例遗漏（e–h）。</strong> e–g 的 IoU 达
{min(row["new_iou"] for row in (e, f, g)):.3f}–{max(row["new_iou"] for row in (e, f, g)):.3f}，
主类仍为良性。局部视野可见类良性的外形，恶性融合概率仅
{min(row["p_new"] for row in (e, f, g)):.3f}–{max(row["p_new"] for row in (e, f, g)):.3f}。
h 的 Top-1 错选另一处结构，IoU 为 {h["new_iou"]:.3f}。错误框的恶性概率上升仍无法补救定位遗漏。</p>
<p>病例展示代表性误差，研究范围限于静态二维灰阶 B 超。标签仅含框与二分类，无法判定 BI-RADS
分级或病理亚型，且缺乏多切面、血流与弹性成像线索 [19–20]。半收缩依赖 A 集折外残差，
随机划分间共享训练数据。五折和分辨率桶结果界定内部表现，临床可迁移性仍需独立队列检验。</p>
"""


def compliance_and_reproduction(rows, a_meta, b_meta, sanity, manifest):
    replay = a_meta["export_summary"]
    export = b_meta["export_summary"]
    assert sanity["r6_total_rows"] == export["total_rows_exported"]
    assert sanity["r6_images"] == export["images_with_pred_all"]
    assert sanity["r6_top1_benign"] == export["top1_benign"]
    assert sanity["r6_top1_malignant"] == export["top1_malignant"]
    agreement = sanity["top1_class_agreement_vs_r5ab"]
    instructions = r"""pip install -r requirements.txt
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python src/test_infer_export.py
A=datasetA_train/images
B=/path/to/dataset_B/images
W=outputs/submission_weights_r6
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
python src/infer_testB.py --device cpu --weights-root "$W" \
  --mode primary --test-dir "$A" --out-dir replay_A \
  --fold-map-csv splits/splits_5fold.csv
python src/infer_testB.py --device cpu --weights-root "$W" \
  --mode primary --test-dir "$B" --out-dir export_B"""
    return f"""
<h1>6　预训练合规、测试集 B 质检与离线复现</h1>
<h2>6.1　初始权重审计</h2>
<p>仅使用 2026-10-10 前公开的非医学预训练权重。进入训练的图像和标签均来自官方 A 集。
公开权重的文件名、登记日期、预训练来源、条款和 SHA-256 前缀见表 4，完整散列与来源登记在
<code>docs/checkpoints_compliance.md</code>。消融模型遵循同一数据隔离规则。</p>
{table(4, "最终交付各流的初始预训练权重", ("初始权重标识", "公开日期", "非医学来源", "许可 / 条款", "SHA-256 前缀"),
        rows, "left compact", {2: "blue"}, (30, 16, 22, 16, 16))}
<p class="note">D-FINE 代码采用 Apache-2.0。其权重以 Objects365 与 COCO 2017 的自然场景图像预训练，
使用同时受上游 README 所列 Objects365 学术研究条款约束。表内代码许可与预训练数据条款分别适用。</p>
<h2>6.2　测试集 B 自动导出及一致性质检</h2>
<p>冻结后 B 集覆盖 <strong>{export["images_with_pred_all"]}/{export["n_images"]}</strong>，共
<strong>{export["total_rows_exported"]}</strong> 行。按 Top-1，良性 {export["top1_benign"]} 张，
恶性 {export["top1_malignant"]} 张（{sanity["r6_top1_mal_pct"]:.1f}%）。
得分 ≥ 0.25 的框有 {export["boxes_at_025"]} 个，空图为 {export["empty_imgs_at_025"]}。
与 R5ab 相比，Top-1 类别一致 {agreement}，对应框 IoU 中位数 {sanity["top1_bbox_median_iou_vs_r5ab"]:.4f}。
这些统计量只衡量覆盖与两套输出的一致性，B 集标签由组委会持有。</p>
<p class="note">依据随 B 集发布的《乳腺超声结节识别与良恶性分类 · 提交与评分规则》，
提交表头为 <code>image_id,class_id,xc,yc,bw,bh,score</code>。脚本核查 001–160 编号、0/1 类别、
归一化坐标、正宽高、[0,1] 得分与无完全重复行。导出门槛 {export["min_export_conf"]:.3f}，每图最多
{export["max_det_per_img"]} 行。A 与 B 的交付 CSV 散列如下。</p>
<p class="note">A 回读　<span class="hash">{replay["csv_sha256"]}</span><br>
B 提交　<span class="hash">{export["csv_sha256"]}</span></p>
<h2>6.3　可复现命令</h2>
<p class="note">在仓库根目录运行。将 B 设为官方图像目录，W 指向兼有清单与 {manifest["count"]} 个检查点的权重目录
（独立交付包内可设为 <code>./weights</code>）。先安装依赖，推理阶段禁用模型联网下载。</p>
<div class="command">{escape(instructions)}</div>
<p class="note">A 使用固定的折映射。B 省略折映射以使用全部五折，复现提交配置。<code>--no-bias-calib</code>
禁用四边偏差校正，<code>--mode primary_1cls</code> 输出严格单类。脚本验证每个检查点的字节数及 SHA-256，
以 <code>pretrained=False</code> 初始化推理模型。表 1 计时为历史 CUDA 归档，以上 CPU 命令指定相同的离线推理流程。</p>
"""


def build_pages():
    e2, e3, e4, e5 = (archive(stage) for stage in ("e2", "e3", "e4v2", "e5a"))
    replay_dir = "outputs/r6_e5b/replay_audit_r6_fp16"
    test_dir = "outputs/r6_e5b/sub_champion_r6_testB"
    replay = load_json(f"{replay_dir}/replay_eval_summary.json")
    a = load_json(f"{replay_dir}/predictions.json")
    b = load_json(f"{test_dir}/predictions.json")
    for run, directory in ((a, replay_dir), (b, test_dir)):
        export = run["meta"]["export_summary"]
        csv_path = ROOT / directory / "predictions.csv"
        assert hashlib.sha256(csv_path.read_bytes()).hexdigest() == export["csv_sha256"]
        assert len(run["predictions"]) == export["n_images"]
    sanity = load_json(f"{test_dir}/aggregate_sanity_vs_r5ab.json")
    manifest = load_json("outputs/submission_weights_r6/weights_manifest.json")
    qa = load_json("docs/figures_r6/figures_qa_summary.json")
    audit_rows, split_hash = audit_weights()
    history = progression(e2, e3, e4, e5, replay)
    champion = history[9][1]
    strict = approved(e5, SEP + CAL, STRICT, q24=True)
    a_meta, b_meta = a["meta"], b["meta"]
    calibration, subgroups = calibration_and_subgroups(e4, e5, champion, qa)
    return (
        introduction(e2, e4, e5, history, replay, a_meta, b_meta, split_hash),
        methods(e3, e4, e5),
        training_and_results(manifest, e2, e4, history, a_meta, b_meta),
        validation_and_ablations(e2, e3, e4, e5, champion, strict, replay),
        '<h1>5　深度结果分析（续）</h1>' + controlled_vote(e5) + calibration,
        '<h1>五折与亚组泛化</h1>' + subgroups + clinical(qa),
        compliance_and_reproduction(audit_rows, a_meta, b_meta, sanity, manifest),
        '<h1>参考文献</h1>' + bibliography(),
    )


def render(pages, tmp):
    archive_fonts = pymupdf.Archive(str(LATIN))
    glyphs = set("".join(pages) + RUNNING_HEAD + RUNNING_FOOT)
    for style in ("Regular", "Bold"):
        with TTCollection(CJK / f"NotoSansCJK-{style}.ttc") as collection:
            face = next(font for font in collection.fonts if font["name"].getDebugName(1) == "Noto Sans CJK SC")
            # Contextual CJK glyph alternates have no direct Unicode mapping in Story.
            options = subset.Options()
            options.layout_features = []
            font_subset = subset.Subsetter(options=options)
            font_subset.populate(unicodes=map(ord, glyphs))
            font_subset.subset(face)
            face.save(tmp / f"NotoSansCJKsc-{style}.otf")
    archive_fonts.add(str(tmp))
    archive_fonts.add(str(FIGURES))
    page_rect = pymupdf.paper_rect("a4")
    body_rect = page_rect + (38, 42, -38, -40)
    raw = io.BytesIO()
    writer = pymupdf.DocumentWriter(raw)
    try:
        for index, content in enumerate(pages, 1):
            style = {2: "method-page", 6: "case-page"}.get(index, "")
            html = f'<!doctype html><html><body class="{style}">{content}</body></html>'
            story = pymupdf.Story(html, user_css=CSS, archive=archive_fonts)
            device = writer.begin_page(page_rect)
            more, filled = story.place(body_rect)
            bottom = pymupdf.Rect(filled).y1
            if more:
                writer.end_page()
                raise ValueError(f"Page {index} overflows (placed through {bottom:.1f} pt).")
            story.draw(device)
            writer.end_page()
            print(f"Page {index}: body through {bottom:.1f} pt")
    finally:
        writer.close()
    return raw.getvalue()


def finalize(raw, destination):
    # Construct sensitive audit patterns without embedding them in the report source.
    forbidden = (
        bytes.fromhex("2f686f6d652f73747531").decode(),
        bytes.fromhex("6a75696365686579").decode(),
        bytes.fromhex("7a68616f7065697a68756f").decode(),
        chr(0x25A1), chr(0xFFFD), chr(0x60),
    )
    with pymupdf.open(stream=raw, filetype="pdf") as document:
        count = len(document)
        assert 3 <= count <= 8
        cjk = pymupdf.Font(fontfile=str(destination.parent / "NotoSansCJKsc-Regular.otf"))
        latin = pymupdf.Font(fontfile=str(LATIN / "DejaVuSans.ttf"))
        navy = (0.106, 0.212, 0.365)
        muted = (0.25, 0.33, 0.44)
        rule = (0.80, 0.84, 0.88)
        for number, page in enumerate(document, 1):
            page.wrap_contents()
            text = pymupdf.TextWriter(page.rect)
            text.append((38, 25), RUNNING_HEAD, font=cjk, fontsize=8)
            text.append((page.rect.width - 115, 25), "R6  /  TECHNICAL REPORT", font=latin, fontsize=6)
            text.write_text(page, color=navy)
            page.draw_line((38, 31), (page.rect.width - 38, 31), color=rule, width=0.55)
            page.draw_line((38, 810), (page.rect.width - 38, 810), color=rule, width=0.55)
            footer = pymupdf.TextWriter(page.rect)
            footer.append((38, 824), RUNNING_FOOT, font=cjk, fontsize=7)
            footer.append((page.rect.width - 63, 824), f"{number:02d} / {count:02d}", font=latin, fontsize=7.5)
            footer.write_text(page, color=muted)
        document.set_metadata({
            "title": TITLE, "subject": "ISICDM 2026 Challenge 2",
            "author": "", "creator": "", "keywords": "breast ultrasound; detection; classification",
        })
        assert len([image for page in document for image in page.get_image_info()]) == len(FIGURES_BY_NUMBER)
        output_text = "\n".join(page.get_text() for page in document)
        for token in forbidden:
            if token in output_text.lower():
                raise ValueError(f"Forbidden character or identifier in PDF (U+{ord(token[0]):04X}).")
        for page in document:
            for block in page.get_text("blocks"):
                x0, y0, x1, y1 = block[:4]
                if x0 < 36 or y0 < 14 or x1 > page.rect.width - 36 or y1 > 830:
                    raise ValueError(f"Text outside margins on page {page.number + 1}: {block!r}")
        document.save(destination, garbage=4, deflate=True, no_new_id=True)


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with TemporaryDirectory(prefix=".report-r6-", dir=DOCS) as directory:
        tmp = Path(directory)
        pages = build_pages()
        raw = render(pages, tmp)
        destination = tmp / OUTPUT.name
        finalize(raw, destination)
        destination.replace(OUTPUT)
    print(f"{OUTPUT.relative_to(ROOT)}  |  {len(pages)} pages  |  {OUTPUT.stat().st_size:,} bytes")
    print(f"SHA-256 {hashlib.sha256(OUTPUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
