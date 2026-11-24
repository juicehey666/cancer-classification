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

## 当前进展（Round 1 & Round 2 已完成）

- **Round 1**：完成 637 张训练图去重/疑似同源分组核查与固定 5-Fold 分组划分（各折恶性数 `28/27/27/28/28`）、Stage 1 `YOLO11m-640` 基线与恶性误差三分解、Stage 2 `ConvNeXt-Small` 三组等面积上下文（`Tight / Sym / Asym`）与像素宽高比消融。详见 [`docs/round1_experiment_report.md`](docs/round1_experiment_report.md)。
- **Round 2**：
  - **Priority #1（保留 ✅）**：修正融合模块检测器输入为 **Cluster-Max Pre-NMS 两类连续分**（二值框 `848/913 → 0/913`），严格每框单类下全面反超原始双框 YOLO 并削减一半以上恶性误检；
  - **Priority #2（否决 ❌）**：外层训练集 `pos_weight = sqrt(N_良/N_恶)` 重训在融合后 5/5 折回退，保留 `pw=1.0`；
  - **Priority #3（否决 ❌）**：严格无选轮泄露 `last.pt`（80 轮末轮权重）的 `640` vs `1024` 完整 5 折与分尺度配对对照显示 `1024` 在 3/5 折及小病灶上高 IoU 退化，锁定 `640`。详见 [`docs/round2_experiment_report.md`](docs/round2_experiment_report.md)。
- **Round 3（赛前方案定型）**：
  - **零重训 `fliplr` 2-View WBF TTA（保留 ✅）**：5/5 折全线提升且 0 回归翻转（改对 4 例、改错 0 例），将严格零选轮泄露 + 单框单类基线推至 **`mAP@50 = 0.8917`、`mAP@50:95 = 0.7059`、`mAP@75 = 0.8400`、`MalAP@50 = 0.8356`、`@0.25` 恶性 `P/R = 0.8531 / 0.8841 (122T/21F/16N)`、`FP@120 = 19`**（全面大幅超越双框 `R0` 且恶性误检削减 `-26` 例）；
  - **异构第二分类骨干对照**：完成 `DINOv2-ViT-B/14-reg4` 与 `Swin-Base-384` 5 折合规验证与融合消融，合并未稳定超越单 `ConvNeXt-Small Tight`，按简洁稳健原则保留主选架构；
  - **测试集 B 一键推理与校验流水线**：完成 `src/infer_testB.py` 编写与 8 图冒烟验证，待 11/30 测试集发放后一键推理导出。详见 [`docs/round3_experiment_report.md`](docs/round3_experiment_report.md)。
