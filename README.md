# ISICDM 2026 乳腺超声结节识别与良恶性分类（Challenge 2）

本项目为第九届图像计算与数字医学国际研讨会（ISICDM 2026）挑战赛 2（乳腺超声结节识别与良恶性分类）的端到端工程与实验代码库。

## 目录结构

- `src/`：核心数据处理、评测与训练脚本
  - `audit_duplicates.py`：解码 RGB 像素哈希 + 有效超声区（Inner-FOV）相似度近重复核查
  - `make_splits.py`：生成无泄露 5-Fold 分组划分（重复/疑似同源组 100% 隔离、恶性数均衡、合并稀有分辨率桶）
  - `prepare_yolo_folds.py`：生成 Ultralytics 5-Fold `data.yaml` 与列表文件
  - `eval_det.py`：透明本地检测评测器（COCO 101-pt AP、固定阈值 P/R、混淆矩阵、恶性三分解与逐折对照）
  - `test_eval_det.py`：`eval_det.py` 与 `pycocotools` 六位小数一致性单测
  - `train_yolo_cv.py`：Stage 1 双类别 YOLO11m 5-Fold 训练与 OOF 推理驱动
  - `train_stage2_cls.py`：Stage 2 严格外层隔离专精分类器（`tight / sym / asym` 等面积上下文与像素宽高比消融）
- `splits/`：固化 5-Fold 分组划分（`splits_5fold.csv`）、重复核查清单（`duplicate_audit.csv`）与统计核查表（`splits_summary.md`）
- `docs/`：
  - `competition_strategy_plan.md`：赛题分析与整体方案决策书（v2）
  - `checkpoints_compliance.md`：预训练权重逐文件合规审计登记表（SHA256、发布链接、日期与非医学数据集核验）
  - `round1_experiment_report.md`：首轮（Round 1）5-Fold 无泄露完整对照实验报告

## 当前进展（Round 1 已完成）

- 已完成 637 张训练图去重/疑似同源分组核查与固定 5-Fold 无泄露划分（各折恶性数 `28/27/27/28/28`）。
- 已完成 Stage 1 双类别 `YOLO11m-640` 5-Fold 基线与恶性误差三分解（定位召回 `99.22%`、中位 IoU `0.9088`，分类混淆占绝对主导）。
- 已完成 Stage 2 `ConvNeXt-Small` 三组等面积上下文消融（`Tight / Sym / Asym`）及原图像素宽高比单因素消融。
- 零调参固定 50/50 全局+局部融合在严格单框单类口径下实现 **5/5 折全线一致提升**（`mAP@50: 0.8323 → 0.8693`，`MalAP@50: 0.7470 → 0.7984`，分类总错数 `52 → 37`）。详见 [`docs/round1_experiment_report.md`](docs/round1_experiment_report.md)。
