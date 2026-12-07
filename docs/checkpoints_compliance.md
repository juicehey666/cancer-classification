# 预训练权重合规登记表（ISICDM 2026 Challenge 2）

> **官方合规红线**：除“比赛启动日（2026-10-10）前已开源、每个参赛队均可公开获取的非医学预训练模型权重”外，禁止使用任何外部数据参与训练；禁止用外部数据对权重做额外预训练或微调；仅可使用比赛官方数据集 A（`N = 637`）微调或继续训练。

本表按**具体初始预训练 Checkpoint 文件**逐项登记，涵盖本文完整框架（`M6`）及全部单阶段基线（`B1–B4`）与消融对照模型；所有权重均在训练前完成来源、发布日期、非医学预训练数据源、开源协议与 SHA-256 核验：

| 阶段与角色 | 初始权重文件名 | 来源框架 / 机构 | 官方公开发布链接 | 公开发布日期 | 非医学预训练数据源核验 | 开源协议 | SHA-256 校验值 | 在本文方案中的状态 |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :--- | :---: |
| Stage 1-流 1（`B2`） | `yolov8m.pt` | Ultralytics (`v8.3.0`) | https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m.pt | 2024-09-29（原架构 2023-01-10） | MS COCO 2017（自然场景目标检测） | AGPL-3.0 | `5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5` | ✅ **最终采纳**（5 折固定 80 ep） |
| Stage 1-流 2（`B4`） | `rtdetr-l.pt` | Baidu / Ultralytics (`v8.3.0`) | https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt | 2024-09-29（原论文 2023-04） | MS COCO 2017（自然场景目标检测） | Apache-2.0 / AGPL-3.0 | `6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f` | ✅ **最终采纳**（5 折固定 80 ep） |
| Stage 1-流 3/4（`B3`，双独立种子） | `dfine_l_obj2coco_e25.pth` | D-FINE Official (`dfinev1.0`) | https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_l_obj2coco_e25.pth | 2024-10-30 | Objects365 → MS COCO 2017（主干 HGNetv2-B4 源自 ImageNet-1K/22K，全为自然场景图像） | 代码 Apache-2.0（注 1） | `c913aef6dc89c327c1a8b9e4ee5cf93eeeb3a1692ffe8ab40f1aa576ee6c3611` | ✅ **最终采纳**（双独立种子共 10 折固定 80 ep EMA） |
| Stage 2-分支 1/2/3 | `convnext_small.fb_in22k_ft_in1k_384` (`model.safetensors`) | Meta AI / `timm` | https://huggingface.co/timm/convnext_small.fb_in22k_ft_in1k_384 | 2022-12-13（原权重 2022-03-03） | ImageNet-22K → ImageNet-1K（自然图像分类） | Apache-2.0 | `17e4aa3c6ba437a7ba160dc2792c86ec35a22d4a9d51443f0422e97e14f49097` | ✅ **最终采纳**（Tight + BoxMask + 全图四分区 CNX-v2 共 15 折 EMA） |
| Stage 2-分支 4（层级 Transformer） | `swin_base_patch4_window12_384.ms_in22k_ft_in1k` (`model.safetensors`) | Microsoft Research / `timm` | https://huggingface.co/timm/swin_base_patch4_window12_384.ms_in22k_ft_in1k | 2023-03-18（原权重 2021-03-25） | ImageNet-22K → ImageNet-1K（自然图像分类） | MIT | `7ff88869f8609f09e36a48846aba48665c0a4164910391a1d24595d774db85c2` | ✅ **最终采纳**（全图四分区 Swin-B-384 5 折 EMA） |
| 消融对照（`B1` 基线） | `yolo11m.pt` | Ultralytics (`v8.3.0`) | https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt | 2024-10-01 | MS COCO 2017（自然场景检测） | AGPL-3.0 | `d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95` | ⚪ 仅作 `B1` 单阶段基线对照 |
| 消融对照（`N6` 纯 ViT） | `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` (`model.safetensors`, rev `81063ecf`) | BAAI / `timm` | https://huggingface.co/timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k | 2023-03-31 | ImageNet-22K → ImageNet-1K（自然图像 MIM 预训练） | MIT | `533937d6f9f8f8d4f50627ef0d00829a5015861a5b67e1c69c5a5e45b7dc2609` | ❌ `N6` 消融淘汰（小样本欠收敛） |
| 消融对照（SSL ViT） | `vit_base_patch14_reg4_dinov2.lvd142m` (`model.safetensors`, rev `3b06466a`) | Meta AI / `timm` | https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m | 2023-10-30（Meta 发布 2023-10-26） | LVD-142M（自然图像自监督预训练） | Apache-2.0 | `c24ecfb4a1d8ca79193f6b9efcffc461872a09ddac43a0931357e4802931a006` | ❌ 消融淘汰（小样本欠收敛） |

> **注 1（`D-FINE-L` 上游权重条款透明披露）**：`D-FINE` 仓库代码采用 Apache-2.0 协议（commit `956d1709314c2c6a4df6f34de232054578a7449f`），其官方发布的 `dfine_l_obj2coco_e25.pth` 权重基于公开自然图像数据集 Objects365 与 MS COCO 2017 预训练，权重使用同时遵循上游 README 载明的 Objects365 数据集学术研究条款；全程不含任何医学图像预训练成分。

## 合规核验与数据隔离规范
1. **零外部数据 / 零医学预训练**：全流程禁止加载任何医学预训练权重（如 MedSAM、SAMUS、BiomedCLIP、RadImageNet、BUSI/BUSBRA/TN3K 预训练或微调权重），所有微调仅在官方数据集 A（`splits/splits_5fold.csv`，`SHA-256: f0e17fe3723d460080ec1aa5f24d43ef21aa61f9e9292c6f7a18f1ca3967a2bb`）上进行。
2. **零测试集泄露**：所有架构演进、超参数选择与 625 组 5,000 次配对 Bootstrap 检验均严格闭环在数据集 A 五折折外（OOF）验证集上完成；测试集 B（160 张）仅在最终方案参数冻结后执行一次性全自动推理，零人工标注、零人工修正。
3. **离线可复现性与权重完整性**：随附 `weights/` 内全部 40 个微调权重均登记了精确字节数与 SHA-256 清单（`weights/weights_manifest.json`），且推理脚本显式设置 `pretrained=False`，支持 `HF_HUB_OFFLINE=1` 完全断网一键复现。
