# 预训练权重合规审计登记表（ISICDM 2026 Challenge 2）

> **官方合规红线**：除“比赛启动日（2026-10-10）前已开源、每个参赛队均可公开获取的非医学预训练模型权重”外，禁止使用任何外部数据参与训练；禁止用外部数据对权重做额外预训练或微调；仅可使用比赛官方数据集 A 微调或继续训练。

本表按**具体 Checkpoint 文件**逐项登记，任何权重进入训练前必须完成以下字段核验：

| 阶段 | 权重文件名 | 框架/来源 | 官方发布链接 | 公开发布日期 | 预训练数据集（非医学核验） | SHA256 校验值 | 合规状态 |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :---: |
| Stage 1 基线检测器 | `yolo11m.pt` | Ultralytics YOLO11 (`v8.3.0`) | https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt | 2024-10-01 (`v8.3.0` 发布于 2024-09-29) | MS COCO 2017（通用自然场景目标检测，无医学图像） | `d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95` | ✅ 合规已核验 |
| Stage 1 异构检测器 A | `yolo11l.pt` | Ultralytics YOLO11 (`v8.3.0`) | https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11l.pt | 2024-10-01 | MS COCO 2017（通用自然场景目标检测，无医学图像） | `9ebd0e09d59811db4b1d61e2bc6730649608b1ac47f8dd01e2da6bca7c20023f` | ✅ 合规已核验 |
| Stage 1 异构检测器 B | `yolov8m.pt` | Ultralytics YOLOv8 (`v8.3.0`) | https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m.pt | 2024-09-29（原架构发布于 2023-01-10） | MS COCO 2017（通用自然场景目标检测，无医学图像） | `5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5` | ✅ 合规已核验 |
| Stage 1 异构检测器 C（Transformer） | `rtdetr-l.pt` | Baidu / Ultralytics RT-DETR (`v8.3.0`) | https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt | 2024-09-29（原论文发布于 2023-04） | MS COCO 2017（通用自然场景目标检测，无医学图像） | `6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f` | ✅ 合规已核验 |
| Stage 2 候选分类器 | `convnext_small.fb_in22k_ft_in1k_384` (`model.safetensors`) | Meta AI / `timm` | https://huggingface.co/timm/convnext_small.fb_in22k_ft_in1k_384/commit/9efa6dc76e3a5e4f71ec72dea97c743a8b356cfa | 2023-03-31（`safetensors` 提交日；原权重发布于 2022-03-03） | ImageNet-22K → ImageNet-1K（通用自然图像分类，无医学图像） | `17e4aa3c6ba437a7ba160dc2792c86ec35a22d4a9d51443f0422e97e14f49097` | ✅ 合规已核验 |
| Stage 2 异构分类器（ViT SSL） | `vit_base_patch14_reg4_dinov2.lvd142m` | Meta AI / `timm` | https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m | 2023-09-28 | LVD-142M（通用自然图像自监督预训练，无医学图像） | `c24ecfb4a1d8ca79193f6b9efcffc461872a09ddac43a0931357e4802931a006` | ✅ 合规已核验（实测欠收敛未采纳） |
| Stage 2 异构分类器（层级 Transformer） | `swin_base_patch4_window12_384.ms_in22k_ft_in1k` | Microsoft Research / `timm` | https://huggingface.co/timm/swin_base_patch4_window12_384.ms_in22k_ft_in1k | 2021-03-25 | ImageNet-22K → ImageNet-1K（通用自然图像分类，无医学图像） | `7ff88869f8609f09e36a48846aba48665c0a4164910391a1d24595d774db85c2` | ✅ 合规已核验（融合未超主选，留档对照） |

## 审计规范
1. 每次实验运行日志（`outputs/<run_name>/run_meta.json`）必须自动记录实际加载的 checkpoint 路径及其 SHA256。
2. 禁止加载任何医学预训练权重（如 MedSAM、SAMUS、BiomedCLIP、RadImageNet、BUSI/BUSBRA/TN3K 微调权重等）或来源不明的第三方混合训练权重。
