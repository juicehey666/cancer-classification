# ISICDM 2026 Challenge 2 — 第三轮（Round 3）5-Fold 受控实验与赛前定型报告

> **实验日期**：2026-11-24（距 11/30 发放测试集 B 剩 6 天）  
> **严格零选轮泄露协议**：全部对比均基于固定 80 轮末轮 Stage 1 权重（`yolo11m_640 last.pt`）、固定 25 轮末轮 EMA Stage 2 权重、零调参固定权重与固定阈值 `0.50`，严格每框单类输出。  
> **权重合规登记**：[checkpoints_compliance.md](checkpoints_compliance.md)（全部 4 个测试过的 checkpoint 均已落盘核验 SHA256 与非医学开源日期）。

---

## 一、Round 3 全量对照总表（全 5-Fold OOF，N=637，`@conf ≥ 0.25`）

| 方案（除 R0 外均严格单框单类，全部 `last.pt` / 固定 EMA） | `mAP@50` | **`mAP@50:95`** | `mAP@75` | `mAP@90` | **恶性 `AP@50`** | 恶性 `AP@75` | 恶性 `P / R` | 恶性 `TP/FP/FN` | 错判数 | `FP@120` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0: `640 last.pt` 原始**（类内 NMS，双框） | `0.8688` | `0.6771` | `0.8209` | `0.3126` | `0.7956` | `0.7300` | `0.7219 / 0.8841` | `122 / 47 / 16` | `51` | `43` |
| **R2 基线：`640 last.pt + E_cl_prenms`（No-TTA）** | `0.8775` | `0.6820` | `0.8279` | `0.3154` | `0.8078` | `0.7307` | **`0.8571`** / `0.8696` | `120 / 20 / 18` | `34` | `20` |
| **★ R3 冠军：`640 last.pt + fliplr WBF TTA + ConvNeXt-S`** | **`0.8917`** | **`0.7059`** | **`0.8400`** | **`0.3379`** | **`0.8356`** | **`0.7551`** | `0.8531` / **`0.8841`** | **`122 / 21 / 16`** | **`31`** | **`19`** |
| R3 对照：`fliplr TTA + S1 + SwinB-384`（单分类器） | `0.8899` | **`0.7059`** | `0.8395` | `0.3362` | `0.8324` | `0.7541` | `0.8521 / 0.8768` | `121 / 21 / 17` | `32` | `21` |
| R3 对照：`fliplr TTA + S1 + (0.5 CN + 0.5 SwinB)` | `0.8853` | `0.7018` | `0.8335` | `0.3328` | `0.8231` | `0.7419` | `0.8511 / 0.8696` | `120 / 21 / 18` | `33` | `21` |
| R3 对照：`fliplr TTA + 1/3·(S1 + CN + SwinB)` | `0.8811` | `0.6991` | `0.8326` | `0.3367` | `0.8149` | — | **`0.8571`** / `0.8696` | `120 / 20 / 18` | `32` | `20` |
| R3 对照：`fliplr TTA + S1 + (0.5 CN + 0.5 DINOv2)` | `0.8896` | `0.7000` | `0.8337` | `0.3150` | `0.8305` | `0.7413` | `0.8521 / 0.8768` | `121 / 21 / 17` | `32` | `20` |

---

## 二、分项实验结果与科学裁决

### 1. Step 2：零重训水平翻转（`fliplr`）2-View WBF TTA（大胜并保留 ✅）
实现脚本：[eval_fliplr_tta.py](../src/eval_fliplr_tta.py)（水平翻转完全保持乳腺超声的像素宽高比、皮肤层深度及后方声影方向）：
- **全指标大幅跃升**：对比 No-TTA 基线，`mAP@50 +0.0142`（`0.8775 → 0.8917`）、**`mAP@50:95 +0.0239`**（`0.6820 → 0.7059`，严格 `last.pt` 下首次突破 `0.70`）、`mAP@75 +0.0121`、`mAP@90 +0.0225`、**`MalAP@50 +0.0278`**（`0.8078 → 0.8356`）；
- **5/5 折全线一致正收益**：全部 5 折在 `mAP@50`（`+0.0140, +0.0073, +0.0017, +0.0350, +0.0110`）、`mAP@50:95`（`+0.0309, +0.0169, +0.0303, +0.0344, +0.0093`）与 `MalAP@50`（`+0.0265, +0.0051, +0.0052, +0.0689, +0.0033`）均为正值；
- **定位与翻转零回退**：全集 637 病灶配对 IoU 提升 **`+272 / -170`**（`R@90: 56.0% → 58.2%`）；分类逐例翻转 **改对 4 例**（`benign 450/60`, `malignant 14/41`）、**改错 0 例**；
- **对比原始双框 `640 last.pt (R0)`**：在严格单框单类前提下实现了**完全相同的恶性召回率（`122/138 = 88.41%`）**，同时将恶性误检从 `47` 例砍至 **`21` 例（`-26` 例）**，`mAP@50 (+0.0229)`、`mAP@50:95 (+0.0288)` 与 `MalAP@50 (+0.0400)` 全面大幅领先。

### 2. Step 1：异构第二分类骨干对照（`DINOv2-B/14` & `Swin-Base-384`，均未纳入主选 ❌）
实现脚本：[eval_r3_dinov2_fusion.py](../src/eval_r3_dinov2_fusion.py)：
- **`vit_base_patch14_reg4_dinov2.lvd142m`**：25 轮固定训练下在 509 张小样本上欠收敛（训练损失停在 `0.32–0.37`，同框 `PR-AUC = 0.7723` 远低于 `ConvNeXt-S 0.9101`），融合后小幅回退（`mAP@50 -0.0020`，`FIXED=1 / BROKEN=2`）。
- **`swin_base_patch4_window12_384.ms_in22k_ft_in1k`**：层级窗口 Transformer 收敛极佳，单独使用甚至强于单独 `ConvNeXt-S`（单独 `mAP@50 = 0.8635`、`MalAP@50 = 0.7879`、`118T/18F`），单接 Stage 1 融合也达到 `mAP@50 = 0.8899 / mAP@50:95 = 0.7059`；但与 `ConvNeXt-S` 做零调参融合后，无论 `0.5·S1 + 0.5·(CN+SW)`（`0.8853`，`FIXED=1 / BROKEN=3`）还是三模型等权 `1/3·(S1+CN+SW)`（`0.8811`，`FIXED=2 / BROKEN=3`）均在 3/5 折上略低于 `TTA + S1 + ConvNeXt-S`（`0.8917`）。
- **裁决（坚持奥卡姆剃刀，不为复杂而堆模型）**：正式锁定简洁且表现最优的 **`YOLO11m-640 (last.pt) + fliplr WBF TTA + Cluster-Max Pre-NMS + ConvNeXt-Small Tight (pw=1.0, EMA)`** 为测试集 B 主选提交方案！

### 3. Step 3：测试集 B（11/30）一键推理与提交校验流水线（已就绪并冒烟通过 ✅）
实现脚本：[infer_testB.py](../src/infer_testB.py)（已在 8 张图上完成全 5 折 10-View WBF + 5 折 ConvNeXt-S EMA 端到端冒烟测试：耗时 `29.5s`，坐标范围/格式/无 NaN 校验 100% 通过）。

11 月 30 日测试集 B 到手后，仅需运行以下两条命令即可分别产出 **主选方案（`primary`，严格单框单类）** 与 **备选对照（`backup_r0`）** 及其可视化核查图：
```bash
# 主选提交（严格单框单类：5-Fold 640 last.pt x fliplr 10-View WBF + Cluster-Max Pre-NMS + 5-Fold ConvNeXt-S Tight）
unset ALL_PROXY all_proxy && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=3 \
/home/stu1/research/isicdm/.venv/bin/python -u src/infer_testB.py \
  --test-dir /home/stu1/research/isicdm/datasetB_test/images \
  --out-dir  /home/stu1/research/isicdm/outputs/sub_primary_testB \
  --mode primary --weight-name last.pt --save-vis

# 备选对照（5-Fold 640 last.pt 类内 WBF 原始输出）
unset ALL_PROXY all_proxy && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=3 \
/home/stu1/research/isicdm/.venv/bin/python -u src/infer_testB.py \
  --test-dir /home/stu1/research/isicdm/datasetB_test/images \
  --out-dir  /home/stu1/research/isicdm/outputs/sub_backup_r0_testB \
  --mode backup_r0 --weight-name last.pt --save-vis
```
