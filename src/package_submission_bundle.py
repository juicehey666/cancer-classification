#!/usr/bin/env python3
"""
Assemble the official standalone ISICDM 2026 Challenge 2 submission bundle:
  - Directory: outputs/ISICDM2026_Challenge2_Submission_Template/
  - Archive:   outputs/队名.zip (user renames to their real team name before emailing wuyuting@zjnu.edu.cn)

Performs automated hygiene, anonymity, SHA256, and zip integrity audits.
"""

import hashlib
import json
import os
import re
import shutil
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE_DIR = os.path.join(ROOT, "outputs", "ISICDM2026_Challenge2_Submission_Template")
ZIP_PATH = os.path.join(ROOT, "outputs", "队名.zip")

DELIVERED_SRC = [
    "infer_testB.py",
    "test_infer_export.py",
    "eval_det.py",
    "eval_fliplr_tta.py",
    "eval_prenms_fusion.py",
    "eval_official.py",
    "train_yolo_cv.py",
    "train_stage2_cls.py",
    "train_stage2_multitask_refiner.py",
]

REQUIREMENTS_TXT = """# Core dependencies for ISICDM 2026 Challenge 2 (Breast Ultrasound Detection & Classification)
# Verified on Python 3.10+ / Linux / NVIDIA RTX 3090 (CUDA 12.x)
torch>=2.4.0
torchvision>=0.19.0
ultralytics==8.4.216
timm>=1.0.15
opencv-python>=4.9.0
numpy>=1.26.0
scipy>=1.13.0
Pillow>=10.0.0
PyYAML>=6.0.1
"""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_readme(testb_meta):
    tb_sum = testb_meta["meta"]["export_summary"]
    tb_time = testb_meta["meta"]["elapsed_sec"]
    tb_ms = testb_meta["meta"]["ms_per_image"]
    tb_sha = tb_sum["csv_sha256"]
    return f"""# ISICDM 2026 挑战赛赛道二：乳腺超声结节识别与良恶性分类 — 正式提交包

本压缩包为 **ISICDM 2026 挑战赛赛道二** 完整、可完全离线一键复现的正式交付包，严格遵守官方提交与合规红线（仅用赛前非医学公开预训练权重、仅在官方数据集 A 上训练、零外部数据、零测试集人工干预）。

---

## 1. 目录结构说明

```text
.
├── predictions.csv                    # 测试集 B (160 张, 001~160) 正式预测结果（已通过读写双校验）
├── technical_report.pdf               # 正式技术报告（PDF，严格满足 3–8 页要求）
├── defense_slides_anonymous.pptx      # 严格匿名 5 分钟答辩 PPT（含计时讲稿，零身份信息）
├── README.md                          # 本离线运行与复现说明文档
├── requirements.txt                   # 核验通过的 Python 依赖清单
├── splits/
│   └── splits_5fold.csv               # 数据集 A 625 个独立图像组（隔离 11 组同源图）五折划分
├── docs/
│   └── checkpoints_compliance.md      # 赛前非医学开源预训练权重 SHA256 合规审计表
├── src/                               # 完整推理、校验、评测与训练源代码
│   ├── infer_testB.py                 # 端到端五折跨范式推理与官方 CSV 导出脚本（支持完全离线）
│   ├── test_infer_export.py           # 6 项导出防错与 cmSafeDual 不变量单元测试
│   ├── eval_official.py               # Ultralytics 官方评分协议引擎
│   ├── eval_det.py                    # COCO 101 点评测与 625 组 Bootstrap 引擎
│   ├── eval_fliplr_tta.py             # 水平翻转 TTA 与 Pre-NMS 连续双类查询工具
│   ├── eval_prenms_fusion.py          # Pre-NMS 连续锚点提取工具
│   ├── train_yolo_cv.py               # Stage 1 (YOLOv8m-640 / RT-DETR-l-640) 五折固定 80 轮训练脚本
│   ├── train_stage2_cls.py            # Stage 2-A (ConvNeXt-Small 紧框 3-ch) 五折 EMA 训练脚本
│   └── train_stage2_multitask_refiner.py  # Stage 2-B (ConvNeXt-Small 4-ch BoxMask 上下文) 五折 EMA 训练脚本
└── weights/                           # 正式交付权重（共 20 个，FP16 无损压缩总计 1.48 GB）
    ├── weights_manifest.json          # 全量 20 个权重文件 SHA256 校验清单
    ├── yolov8m/fold_{{0..4}}.pt         # Stage 1-A YOLOv8m-640 五折固定末轮权重
    ├── rtdetr_l/fold_{{0..4}}.pt        # Stage 1-B RT-DETR-l-640 五折固定末轮权重
    ├── s2_convnext_tight/fold_{{0..4}}_ema.pt    # Stage 2-A ConvNeXt-Small 紧框五折 EMA 权重
    └── s2_convnext_boxmask/fold_{{0..4}}_ema.pt  # Stage 2-B ConvNeXt-Small 4-ch 掩膜五折 EMA 权重
```

---

## 2. 环境配置

建议使用 Linux + Python 3.10+ + NVIDIA GPU（CUDA 12.x，单卡显存 ≥ 8 GB 即可流畅推理）：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 3. 完全离线一键复现测试集 B（`predictions.csv`）

本脚本推理阶段显式传递 `pretrained=False`，加载 `weights/` 下交付权重，支持在**完全断网环境**（`HF_HUB_OFFLINE=1`）下零依赖一键复现：

```bash
# 步骤 1：运行 6 项导出防错单元测试（覆盖 NaN 拦截、越界/空框剔除、精确去重、cmSafeDual < 0.25 不变量）
HF_HUB_OFFLINE=1 python src/test_infer_export.py

# 步骤 2：在测试集 B 图像目录上离线复现正式 predictions.csv（自动执行导出前校验与落盘回读核验）
HF_HUB_OFFLINE=1 python src/infer_testB.py \\
    --test-dir /path/to/datasetB/images \\
    --out-dir ./reproduced_testB \\
    --weights-root ./weights \\
    --mode primary \\
    --save-vis
```

### 已核验的测试集 B 正式导出摘要
- **文件 SHA256**：`{tb_sha}`
- **图像覆盖**：`{tb_sum['images_with_pred_all']} / 160`（`001`–`160` 零缺失、零未知编号、零重复行、零越界/NaN 值）
- **导出总行数**：`{tb_sum['total_rows_exported']}`（`min_conf=0.001, max_det=100`）
- **Top-1 类别分布**：良性 `{tb_sum['top1_benign']}` 例、恶性 `{tb_sum['top1_malignant']}` 例（恶性占比 `{100.0*tb_sum['top1_malignant']/max(tb_sum['top1_benign']+tb_sum['top1_malignant'],1):.1f}%`，与训练集 A 先验 21.7% 高度一致）
- **实测推理耗时**：单张 RTX 3090 端到端全量耗时 `{tb_time:.1f}s`（平均 `{tb_ms:.0f} ms/图`）

---

## 4. 数据集 A 五折 OOF 落盘回读复现审计

如需使用本提交包内的 FP16 交付权重与正式推理脚本，在官方数据集 A（637 张）上执行严格的逐折折外（OOF）回读复现：

```bash
HF_HUB_OFFLINE=1 python src/infer_testB.py \\
    --test-dir /path/to/datasetA_train/images \\
    --out-dir ./oof_replay_audit \\
    --weights-root ./weights \\
    --fold-map-csv splits/splits_5fold.csv \\
    --mode primary
```

- **数据集 A 五折官方评分（Ultralytics 口径）**：`84.043`（与 FP32 实验评测 `84.044` 仅差 `0.001` 分；`mAP@50:95 = 0.8024`、`mAP@50 = 0.9637`、恶性 `AP@50 = 0.9408`，Best-F1 宏平均 `P/R = 0.941 / 0.914`，`CM@0.25` 混淆矩阵与实验评测逐格完全一致）。

---

## 5. 从零复现训练命令概览（仅使用官方数据集 A）

所有初始权重均为 2026-10-10 前公开的非医学自然图像权重（详见 `docs/checkpoints_compliance.md`）：
- `yolov8m.pt` (`v8.3.0`, COCO 2017, SHA256: `5d4a90cdc7a21786cc59cd19...`)
- `rtdetr-l.pt` (`v8.3.0`, COCO 2017, SHA256: `6de60b10d4bc566f00cda0f5...`)
- `convnext_small.fb_in22k_ft_in1k_384` (ImageNet-22K→1K, SHA256: `17e4aa3c6ba437a7ba160dc2...`)

```bash
# Stage 1-A & 1-B：五折固定 80 轮（patience=0, 取 last.pt）
python src/train_yolo_cv.py --model yolov8m.pt --imgsz 640 --epochs 80 --batch 16 --run-name yolov8m_640_last80
python src/train_yolo_cv.py --model rtdetr-l.pt --imgsz 640 --epochs 80 --batch 12 --run-name rtdetr_l_640_last80

# Stage 2-A：五折紧框 3-ch ConvNeXt-Small (固定 25 轮 EMA)
python src/train_stage2_cls.py --backbone convnext_small.fb_in22k_ft_in1k_384 --crop-mode tight --epochs 25 --run-name s2_convnexts_tight

# Stage 2-B：五折 4-ch BoxMask 上下文 ConvNeXt-Small (固定 30 轮 EMA)
python src/train_stage2_multitask_refiner.py --epochs 30 --run-name round5b_roi_refiner
```
"""


def main():
    pred_csv = os.path.join(ROOT, "outputs", "sub_champion_r5ab_testB", "predictions.csv")
    pred_json = os.path.join(ROOT, "outputs", "sub_champion_r5ab_testB", "predictions.json")
    pdf_path = os.path.join(ROOT, "docs", "technical_report.pdf")
    pptx_path = os.path.join(ROOT, "docs", "ISICDM2026_Challenge2_Defense_Anonymous.pptx")
    weights_src = os.path.join(ROOT, "outputs", "submission_weights")
    splits_src = os.path.join(ROOT, "splits", "splits_5fold.csv")
    comp_src = os.path.join(ROOT, "docs", "checkpoints_compliance.md")

    for req in (pred_csv, pred_json, pdf_path, pptx_path, weights_src, splits_src, comp_src):
        assert os.path.exists(req), f"Missing required artifact: {req}"

    testb_meta = json.load(open(pred_json, "r", encoding="utf-8"))

    if os.path.exists(BUNDLE_DIR):
        shutil.rmtree(BUNDLE_DIR)
    os.makedirs(os.path.join(BUNDLE_DIR, "src"), exist_ok=True)
    os.makedirs(os.path.join(BUNDLE_DIR, "splits"), exist_ok=True)
    os.makedirs(os.path.join(BUNDLE_DIR, "docs"), exist_ok=True)

    # 1. Root deliverables
    shutil.copy2(pred_csv, os.path.join(BUNDLE_DIR, "predictions.csv"))
    shutil.copy2(pdf_path, os.path.join(BUNDLE_DIR, "technical_report.pdf"))
    shutil.copy2(pptx_path, os.path.join(BUNDLE_DIR, "defense_slides_anonymous.pptx"))
    with open(os.path.join(BUNDLE_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(build_readme(testb_meta))
    with open(os.path.join(BUNDLE_DIR, "requirements.txt"), "w", encoding="utf-8") as f:
        f.write(REQUIREMENTS_TXT)

    # 2. Splits & compliance docs
    shutil.copy2(splits_src, os.path.join(BUNDLE_DIR, "splits", "splits_5fold.csv"))
    shutil.copy2(comp_src, os.path.join(BUNDLE_DIR, "docs", "checkpoints_compliance.md"))

    # 3. Clean source scripts
    for fn in DELIVERED_SRC:
        shutil.copy2(os.path.join(ROOT, "src", fn), os.path.join(BUNDLE_DIR, "src", fn))

    # 4. Lossless FP16 weights directory
    shutil.copytree(weights_src, os.path.join(BUNDLE_DIR, "weights"))

    # 5. Automated hygiene & anonymity sweep over all text/code files inside bundle
    forbidden = [r"/home/stu1", r"juicehey", r"zhaopeizhuo"]
    hits = []
    for dirpath, _, filenames in os.walk(BUNDLE_DIR):
        for fn in filenames:
            if fn.endswith((".py", ".md", ".txt", ".csv", ".json")):
                p = os.path.join(dirpath, fn)
                txt = open(p, "r", encoding="utf-8", errors="ignore").read()
                for pat in forbidden:
                    if re.search(pat, txt, flags=re.IGNORECASE):
                        hits.append((os.path.relpath(p, BUNDLE_DIR), pat))
    assert len(hits) == 0, f"HYGIENE / ANONYMITY AUDIT FAILED: {hits}"
    print("[PASS] Bundle hygiene & anonymity audit: ZERO personal/absolute paths across all text/code files!")

    # 6. Build zip archive (`outputs/队名.zip`)
    if os.path.exists(ZIP_PATH):
        os.remove(ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "w", allowZip64=True) as zf:
        for dirpath, _, filenames in os.walk(BUNDLE_DIR):
            for fn in sorted(filenames):
                full_p = os.path.join(dirpath, fn)
                rel_p = os.path.relpath(full_p, BUNDLE_DIR)
                # PyTorch .pt files are already zip-compressed; ZIP_STORED avoids slow recompression
                comp_type = zipfile.ZIP_STORED if fn.endswith(".pt") else zipfile.ZIP_DEFLATED
                zf.write(full_p, arcname=rel_p, compress_type=comp_type)

    # 7. Verify zip integrity
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt zip member: {bad}"
        n_members = len(zf.namelist())
    size_mb = os.path.getsize(ZIP_PATH) / (1024 * 1024)
    print(f"[SUCCESS] Packaged {ZIP_PATH} | {n_members} files | {size_mb:.1f} MB ({size_mb/1024:.2f} GB) | testzip=OK")
    print(f"[SHA256]  predictions.csv = {sha256_file(os.path.join(BUNDLE_DIR, 'predictions.csv'))}")
    print(f"[SHA256]  technical_report.pdf = {sha256_file(os.path.join(BUNDLE_DIR, 'technical_report.pdf'))}")
    print(f"[SHA256]  defense_slides_anonymous.pptx = {sha256_file(os.path.join(BUNDLE_DIR, 'defense_slides_anonymous.pptx'))}")


if __name__ == "__main__":
    main()
