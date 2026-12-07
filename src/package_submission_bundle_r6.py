#!/usr/bin/env python3
"""
Assemble and audit the final standalone ISICDM 2026 Challenge 2 (R6 Champion) submission bundle:
  - Directory: outputs/ISICDM2026_Challenge2_Submission_R6/
  - Archive:   outputs/队名.zip (user renames to their real team name before submitting)

Performs automated hygiene, anonymity, offline unit-test, CSV read-back, 40-weight SHA256,
PDF/PPTX openability, and ZIP integrity audits.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

import pymupdf
from pptx import Presentation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE_DIR = os.path.join(ROOT, "outputs", "ISICDM2026_Challenge2_Submission_R6")
ZIP_PATH = os.path.join(ROOT, "outputs", "队名.zip")
FALLBACK_BACKUP = os.path.join(ROOT, "outputs", "队名_r5ab_84.044_fallback_backup.zip")
FALLBACK_SHA256 = "615272b6d269a6416876d6d9b7d36ab097d42879a6839011a60f5a825bb4f975"

DELIVERED_SRC = [
    "infer_testB.py",
    "dfine_infer.py",
    "stage2_anat4zone.py",
    "test_infer_export.py",
    "export_r6_submission_weights.py",
    "eval_det.py",
    "eval_fliplr_tta.py",
    "eval_official.py",
    "eval_prenms_fusion.py",
    "train_yolo_cv.py",
    "train_stage2_cls.py",
    "train_stage2_multitask_refiner.py",
    "r6_e2_train_dfine.py",
    "r6_e4_run.py",
    "r6_e4_train_fullimg.py",
    "r6_e4_us_physics.py",
    "r6_e4v2_audit.py",
    "r6_e4v2_models.py",
    "r6_e4v2_train.py",
    "r6_e5a_isolation.py",
    "r6_e5a_train_dfine.py",
    "r6_e5a_upstream.py",
]

REQUIREMENTS_TXT = """# Core dependencies for ISICDM 2026 Challenge 2 (Inference, Evaluation & Training)
# Verified on Python 3.10+ / Linux / NVIDIA RTX 3090 (CUDA 12.x)
torch>=2.4.0
torchvision>=0.19.0
ultralytics==8.4.216
timm>=1.0.15
safetensors>=0.4.0
opencv-python>=4.9.0
numpy>=1.26.0
scipy>=1.13.0
Pillow>=10.0.0
PyYAML>=6.0.1
albumentations>=1.4.0
scikit-learn>=1.4.0
"""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_readme(testb_meta, replay_eval, replay_meta, manifest):
    tb_sum = testb_meta["meta"]["export_summary"]
    tb_time = testb_meta["meta"]["elapsed_sec"]
    tb_ms = testb_meta["meta"]["ms_per_image"]
    tb_sha = tb_sum["csv_sha256"]
    rp_ult = replay_eval["official_score_ult"]
    rp_coco = replay_eval["coco_score_100"]
    rp_time = replay_meta["meta"]["elapsed_sec"]
    total_gib = manifest["total_bytes"] / float(1 << 30)
    return f"""# ISICDM 2026 挑战赛赛道二：乳腺超声结节识别与良恶性分类 — 代码、权重与结果说明

本压缩包为 **ISICDM 2026 挑战赛赛道二** 完整、可纯离线复现的参赛代码与权重包，严格遵守竞赛合规要求（仅采用 2026-10-10 前公开的非医学自然图像预训练权重、仅在官方数据集 A 上训练、不使用任何外部数据与测试集人工干预、答辩材料严格匿名）。

---

## 1. 数据集 A 五折验证结果摘要（固定末轮 OOF，N = 637，625 独立图像组）

| 编号与方法 | 官方总分（Ultralytics） | COCO 101 点总分 | `mAP@50:95` | `mAP@50` | 恶性 `AP@50` | 严格单框 `1Cls` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1`：`YOLO11m-640`（单阶段基线） | `72.027` | `71.769` | `0.6794` | `0.8724` | `0.7986` | `69.430` |
| `B2`：`YOLOv8m-640`（无锚框 CNN） | `74.179` | `74.059` | `0.7065` | `0.8747` | `0.8072` | `72.272` |
| `B3`：`D-FINE-L-640`（33-bin FDR） | `78.303` | `78.158` | `0.7538` | `0.8994` | `0.8279` | `72.494` |
| `B4`：`RT-DETR-l-640`（可变形 DETR） | `78.741` | `78.678` | `0.7525` | `0.9149` | `0.8584` | `73.752` |
| `M1`：双范式解耦基线 | `84.044` | `83.814` | `0.8024` | `0.9637` | `0.9408` | `78.933` |
| **`M6 (Ours)`：完整框架（四流分流 + 全图四分区）** | **`85.844`** | **`85.635`** | **`0.8257`** | **`0.9651`** | **`0.9438`** | **`80.506`** |

> 注：采用本包随附 FP16 权重复现数据集 A 全量 637 张图像五折 OOF，评测总分为 **`{rp_ult:.3f}`**（与全精度实验差值 `{abs(rp_ult-85.8441):.4f}`）。

---

## 2. 目录结构说明

```text
.
├── predictions.csv                      # 测试集 B (160 张, 001~160) 预测结果
├── technical_report.pdf                 # 技术报告（7 页 PDF，严格满足 3–8 页要求）
├── defense_slides_anonymous.pptx        # 严格匿名 5 分钟答辩 PPT（10 页含演讲备注）
├── README.md                            # 离线运行与复现说明
├── requirements.txt                     # Python 依赖清单
├── splits/
│   └── splits_5fold.csv                 # 数据集 A 625 个独立图像组（隔离 11 组同源图）五折划分
├── docs/
│   └── checkpoints_compliance.md        # 赛前非医学开源预训练权重 SHA-256 合规登记表
├── third_party/
│   └── D-FINE/                          # Apache-2.0 D-FINE-L 轻量架构定义与配置（支持纯离线构建）
├── src/                                 # 完整推理、验证、评测与训练源代码
│   ├── infer_testB.py                   # 端到端四流对称认知融合 + 全图四分区分类推理脚本
│   ├── dfine_infer.py                   # 纯离线 D-FINE-L 多视角与 33-bin FDR 推理封装
│   ├── stage2_anat4zone.py              # 全图四解剖分区 ConvNeXt-S-v2 / Swin-B-384 离线推理模块
│   ├── test_infer_export.py             # 核心算法与格式校验测试脚本
│   ├── eval_official.py / eval_det.py   # Ultralytics 官方评分与 COCO 评测脚本
│   └── train_*.py / r6_*.py             # Stage 1 与 Stage 2 固定轮数训练代码
└── weights/                             # 全部五折模型权重（共 40 个文件，总计 {total_gib:.2f} GiB）
    ├── weights_manifest.json            # 全量权重文件字节数与 SHA-256 清单
    ├── yolov8m/fold_{{0..4}}.pt           # Stage 1-流 1 YOLOv8m-640 五折固定 80 轮权重
    ├── rtdetr_l/fold_{{0..4}}.pt          # Stage 1-流 2 RT-DETR-l-640 五折固定 80 轮权重
    ├── dfinel_s2026/fold_{{0..4}}_ema.pt  # Stage 1-流 3 D-FINE-L (种子 1) 五折 EMA 权重
    ├── dfinel_s20270/fold_{{0..4}}_ema.pt # Stage 1-流 4 D-FINE-L (种子 2) 五折 EMA 权重
    ├── s2_convnext_tight/fold_{{0..4}}_ema.pt   # Stage 2-分支 1 ConvNeXt-S Tight 五折 EMA
    ├── s2_convnext_boxmask/fold_{{0..4}}_ema.pt # Stage 2-分支 2 ConvNeXt-S BoxMask 五折 EMA
    ├── s2_e4v2a_cnx/fold_{{0..4}}_ema.pt        # Stage 2-分支 3 全图四分区 ConvNeXt-S-v2 (512) 五折 EMA
    └── s2_e4v2b_swin/fold_{{0..4}}_ema.pt       # Stage 2-分支 4 全图四分区 Swin-B-384 五折 EMA
```

---

## 3. 离线一键复现测试集 B 预测结果（`predictions.csv`）

在已安装上述依赖的环境（或配置离线 wheel 源）下，推理脚本显式设置 `pretrained=False`，直接加载本地 `weights/` 目录权重并自动比对 `weights/weights_manifest.json` 中的 SHA-256，支持完全断网推理（`HF_HUB_OFFLINE=1`，无需额外下载任何网络权重）：

```bash
# 1. 安装依赖（Python 3.10+, CUDA 12.x GPU 或 CPU）
pip install -r requirements.txt

# 2. 断网一键复现测试集 B predictions.csv
HF_HUB_OFFLINE=1 python src/infer_testB.py \\
    --test-dir /path/to/datasetB/images \\
    --out-dir ./reproduced_testB \\
    --weights-root ./weights \\
    --mode primary \\
    --device cuda:0 \\
    --save-vis
```

### 测试集 B 预测结果统计摘要
- **文件 SHA-256**：`{tb_sha}`
- **图像覆盖**：`{tb_sum['images_with_pred_all']} / 160`（`001`–`160` 零缺失、零未知编号、零重复行、零越界坐标，`@conf>=0.25` 空检出率为 `{tb_sum['empty_imgs_at_025']}`）
- **导出预测数**：共 `{tb_sum['total_rows_exported']}` 行（`@conf>=0.25` 共 `{tb_sum['boxes_at_025']}` 框，均 `{tb_sum['boxes_at_025']/160.0:.2f}` 框/图）
- **Top-1 类别分布**：良性 `{tb_sum['top1_benign']}` 例、恶性 `{tb_sum['top1_malignant']}` 例（恶性占比 `{100.0*tb_sum['top1_malignant']/max(tb_sum['top1_benign']+tb_sum['top1_malignant'],1):.2f}%`）

---

## 4. 数据集 A 五折折外（OOF）验证复现命令

```bash
HF_HUB_OFFLINE=1 python src/infer_testB.py \\
    --test-dir /path/to/datasetA_train/images \\
    --out-dir ./oof_reproduce \\
    --weights-root ./weights \\
    --fold-map-csv splits/splits_5fold.csv \\
    --mode primary \\
    --device cuda:0
```

- 附加开关：`--no-bias-calib` 可关闭四边亚像素偏移复现零参数四流融合（`85.521`）；`--mode primary_1cls` 可输出严格单框单类 `1Cls` 预测（`80.506`）。
"""


def ignore_pycache(_dir, names):
    return [n for n in names if n == "__pycache__" or n.endswith(".pyc")]


def main():
    pred_csv = os.path.join(ROOT, "outputs", "r6_e5b", "sub_champion_r6_testB", "predictions.csv")
    pred_json = os.path.join(ROOT, "outputs", "r6_e5b", "sub_champion_r6_testB", "predictions.json")
    replay_eval_json = os.path.join(ROOT, "outputs", "r6_e5b", "replay_audit_r6_fp16", "replay_eval_summary.json")
    replay_meta_json = os.path.join(ROOT, "outputs", "r6_e5b", "replay_audit_r6_fp16", "predictions.json")
    pdf_path = os.path.join(ROOT, "docs", "technical_report.pdf")
    pptx_path = os.path.join(ROOT, "docs", "ISICDM2026_Challenge2_Defense_Anonymous.pptx")
    weights_src = os.path.join(ROOT, "outputs", "submission_weights_r6")
    dfine_src = os.path.join(ROOT, "third_party", "D-FINE")
    splits_src = os.path.join(ROOT, "splits", "splits_5fold.csv")
    comp_src = os.path.join(ROOT, "docs", "checkpoints_compliance.md")

    for req in (
        pred_csv, pred_json, replay_eval_json, replay_meta_json,
        pdf_path, pptx_path, weights_src, dfine_src, splits_src, comp_src, FALLBACK_BACKUP,
    ):
        assert os.path.exists(req), f"Missing required artifact: {req}"

    fallback_sha_before = sha256_file(FALLBACK_BACKUP) if os.path.exists(FALLBACK_BACKUP) else None

    testb_meta = json.load(open(pred_json, "r", encoding="utf-8"))
    replay_eval = json.load(open(replay_eval_json, "r", encoding="utf-8"))
    replay_meta = json.load(open(replay_meta_json, "r", encoding="utf-8"))
    manifest = json.load(open(os.path.join(weights_src, "weights_manifest.json"), "r", encoding="utf-8"))

    if os.path.exists(BUNDLE_DIR):
        shutil.rmtree(BUNDLE_DIR)
    os.makedirs(os.path.join(BUNDLE_DIR, "src"), exist_ok=True)
    os.makedirs(os.path.join(BUNDLE_DIR, "splits"), exist_ok=True)
    os.makedirs(os.path.join(BUNDLE_DIR, "docs"), exist_ok=True)
    os.makedirs(os.path.join(BUNDLE_DIR, "third_party"), exist_ok=True)

    # 1. Root deliverables
    shutil.copy2(pred_csv, os.path.join(BUNDLE_DIR, "predictions.csv"))
    shutil.copy2(pdf_path, os.path.join(BUNDLE_DIR, "technical_report.pdf"))
    shutil.copy2(pptx_path, os.path.join(BUNDLE_DIR, "defense_slides_anonymous.pptx"))
    with open(os.path.join(BUNDLE_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(build_readme(testb_meta, replay_eval, replay_meta, manifest))
    with open(os.path.join(BUNDLE_DIR, "requirements.txt"), "w", encoding="utf-8") as f:
        f.write(REQUIREMENTS_TXT)

    # 2. Splits, compliance docs, vendored D-FINE
    shutil.copy2(splits_src, os.path.join(BUNDLE_DIR, "splits", "splits_5fold.csv"))
    shutil.copy2(comp_src, os.path.join(BUNDLE_DIR, "docs", "checkpoints_compliance.md"))
    shutil.copytree(dfine_src, os.path.join(BUNDLE_DIR, "third_party", "D-FINE"), ignore=ignore_pycache)

    # 3. Clean source scripts
    for fn in DELIVERED_SRC:
        shutil.copy2(os.path.join(ROOT, "src", fn), os.path.join(BUNDLE_DIR, "src", fn))

    # 4. All 40 weights + manifest
    shutil.copytree(weights_src, os.path.join(BUNDLE_DIR, "weights"), ignore=ignore_pycache)

    # 5. Automated hygiene & anonymity sweep over ALL text/code/PDF/PPTX inside bundle
    forbidden = [r"/home/stu1", r"juicehey", r"zhaopeizhuo"]
    hits = []
    for dirpath, _, filenames in os.walk(BUNDLE_DIR):
        for fn in filenames:
            if fn.endswith((".py", ".md", ".txt", ".csv", ".json", ".yml", ".yaml")):
                p = os.path.join(dirpath, fn)
                txt = open(p, "r", encoding="utf-8", errors="ignore").read()
                for pat in forbidden:
                    if re.search(pat, txt, flags=re.IGNORECASE):
                        hits.append((os.path.relpath(p, BUNDLE_DIR), pat))

    # Verify PDF openability, page count (3-8), and anonymity
    with pymupdf.open(os.path.join(BUNDLE_DIR, "technical_report.pdf")) as doc:
        n_pages = len(doc)
        assert 3 <= n_pages <= 8, f"PDF pages {n_pages} out of official 3-8 range!"
        assert not doc.metadata.get("author"), f"PDF author not empty: {doc.metadata}"
        pdf_txt = "\n".join(page.get_text() for page in doc)
        for pat in forbidden:
            if re.search(pat, pdf_txt, flags=re.IGNORECASE):
                hits.append(("technical_report.pdf", pat))

    # Verify PPTX openability, slide count, notes, metadata, AND RAW XML anonymity
    pptx_bundle_p = os.path.join(BUNDLE_DIR, "defense_slides_anonymous.pptx")
    prs = Presentation(pptx_bundle_p)
    n_slides = len(prs.slides)
    assert n_slides == 10, f"Unexpected slide count {n_slides}"
    assert not (prs.core_properties.author or ""), f"PPTX author not empty: {prs.core_properties.author}"
    with zipfile.ZipFile(pptx_bundle_p, "r") as pzf:
        for zname in pzf.namelist():
            if zname.endswith(".xml"):
                xml_txt = pzf.read(zname).decode("utf-8", errors="ignore")
                for pat in forbidden + [r"r5ab", r"e5a"]:
                    if re.search(pat, xml_txt, flags=re.IGNORECASE):
                        hits.append((f"defense_slides_anonymous.pptx:{zname}", pat))

    assert len(hits) == 0, f"HYGIENE / ANONYMITY AUDIT FAILED: {hits}"
    print("[PASS] Bundle hygiene & anonymity audit (text + code + PDF + PPTX raw XML): ZERO forbidden hits!")

    # 6. Verify all 40 weights SHA256 AND binary metadata anonymity inside bundle
    bundle_manifest = json.load(open(os.path.join(BUNDLE_DIR, "weights", "weights_manifest.json"), "r", encoding="utf-8"))
    assert bundle_manifest["count"] == 40 and len(bundle_manifest["files"]) == 40
    for entry in bundle_manifest["files"]:
        wp = os.path.join(BUNDLE_DIR, "weights", entry["path"])
        assert os.path.isfile(wp), f"Missing weight in bundle: {wp}"
        assert os.path.getsize(wp) == entry["bytes"], f"Size mismatch: {wp}"
        assert sha256_file(wp) == entry["sha256"], f"SHA256 mismatch: {wp}"
        raw_b = open(wp, "rb").read().lower()
        for bad_b in (b"/home/", b"stu1", b"juicehey", b"zhaopeizhuo"):
            assert bad_b not in raw_b, f"Binary metadata leak {bad_b} in {wp}"
    print("[PASS] All 40 weights inside bundle verified byte-size, SHA256 exact match, and 0 binary leaks!")

    # 7. Run standalone offline unit tests & CSV read-back directly from BUNDLE_DIR!
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    res = subprocess.run(
        [sys.executable, "-B", os.path.join(BUNDLE_DIR, "src", "test_infer_export.py")],
        cwd=BUNDLE_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ALL 10 UNIT TESTS PASSED" in res.stdout or "PASSED" in res.stdout, res.stdout
    print("[PASS] Standalone offline test_infer_export.py passed inside BUNDLE_DIR!")

    sys.path.insert(0, os.path.join(BUNDLE_DIR, "src"))
    from infer_testB import validate_csv_on_disk
    csv_check = validate_csv_on_disk(
        os.path.join(BUNDLE_DIR, "predictions.csv"),
        [f"{i:03d}" for i in range(1, 161)],
    )
    assert csv_check["images_with_pred"] == 160 and csv_check["expected_images"] == 160
    print(f"[PASS] Official predictions.csv read-back audit inside bundle: {csv_check}")

    # 8. Build zip archive (`outputs/队名.zip`)
    if os.path.exists(ZIP_PATH):
        os.remove(ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "w", allowZip64=True) as zf:
        for dirpath, _, filenames in os.walk(BUNDLE_DIR):
            for fn in sorted(filenames):
                full_p = os.path.join(dirpath, fn)
                rel_p = os.path.relpath(full_p, BUNDLE_DIR)
                comp_type = zipfile.ZIP_STORED if fn.endswith((".pt", ".pth")) else zipfile.ZIP_DEFLATED
                zf.write(full_p, arcname=rel_p, compress_type=comp_type)

    # 9. Verify zip integrity & backup integrity
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt zip member: {bad}"
        names = zf.namelist()
    if fallback_sha_before is not None:
        assert sha256_file(FALLBACK_BACKUP) == fallback_sha_before, "Fallback backup changed!"

    size_bytes = os.path.getsize(ZIP_PATH)
    summary = {
        "zip_path": ZIP_PATH,
        "zip_size_bytes": size_bytes,
        "zip_size_gib": round(size_bytes / float(1 << 30), 3),
        "zip_sha256": sha256_file(ZIP_PATH),
        "zip_member_count": len(names),
        "zip_testzip": "OK",
        "fallback_backup_path": FALLBACK_BACKUP,
        "fallback_backup_sha256_intact": True,
        "predictions_csv_sha256": sha256_file(os.path.join(BUNDLE_DIR, "predictions.csv")),
        "technical_report_pdf_pages": n_pages,
        "technical_report_pdf_sha256": sha256_file(os.path.join(BUNDLE_DIR, "technical_report.pdf")),
        "defense_pptx_slides": n_slides,
        "defense_pptx_sha256": sha256_file(os.path.join(BUNDLE_DIR, "defense_slides_anonymous.pptx")),
        "weights_verified_count": 40,
        "anonymity_audit": "PASS (0 hits)",
        "standalone_unit_tests": "PASS",
        "csv_readback": csv_check,
    }
    audit_out = os.path.join(ROOT, "outputs", "r6_e5b", "final_bundle_audit.json")
    with open(audit_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n================ FINAL R6 SUBMISSION PACKAGE AUDIT PASSED ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
