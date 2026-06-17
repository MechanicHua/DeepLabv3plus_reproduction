# DeepLabv3+ VOC/SBD 单卡复现实验工作区

本目录是在开源项目 [`jfzhang95/pytorch-deeplab-xception`](https://github.com/jfzhang95/pytorch-deeplab-xception) 基础上建立的 DeepLabv3+ 复现实验工作区。上游项目 HEAD 记录为 `9135e104a7a51ea9effa9c6676a2fcffe6a6a2e6`，原始 README 内容保留在本文后半部分。本项目的重点不是只跑通一次训练命令，而是保留环境、数据、训练、验证、checkpoint、指标表格和可视化结果的完整复现链路。

## 当前复现目标

- 数据集：Pascal VOC 2012 validation，训练优先使用 VOC2012 + SBD 增强数据。
- 主实验：DeepLabv3+ + ResNet backbone，单卡训练，output stride 16，CE loss。
- 约束：后续实验只使用单张 GPU，不再规划 4GPU/SyncBN 官方严格配置。
- 结果产物：实验 summary、CSV 表格和图像位于 [`reports/`](reports/)。

## 代码和文件结构说明

核心源码来自上游 DeepLabv3+ 实现，复现实验新增了脚本、日志、环境文件、结果表格和可视化图。

| 路径 | 说明 |
| --- | --- |
| [`train.py`](train.py) | 训练入口。负责 argparse、dataloader、DeepLab 模型、loss、optimizer、poly LR、validation mIoU、checkpoint 保存。本复现中增加了 PyTorch 1.9 兼容修复、`--use-sbd True/False`、smoke test 限制参数和 CPU/DataParallel checkpoint 兼容。 |
| [`mypath.py`](mypath.py) | 数据集根目录配置。当前 Pascal VOC 指向 `datasets/VOCdevkit/VOC2012/`，SBD 指向 `datasets/benchmark_RELEASE/`。 |
| [`dataloaders/`](dataloaders/) | VOC/SBD/COCO/Cityscapes 数据读取与增强。VOC 训练时可合并 SBD，validation 使用 VOC2012 val。 |
| [`modeling/`](modeling/) | DeepLabv3+ 模型主体，包括 backbone、ASPP、decoder、SyncBatchNorm。支持 `resnet`、`xception`、`mobilenet`、`drn`。 |
| [`utils/`](utils/) | loss、metrics、checkpoint saver、TensorBoard summary、LR scheduler。mIoU/Pixel Acc/FWIoU 在 `utils/metrics.py` 中计算。 |
| [`scripts/`](scripts/) | 本复现实验新增脚本：环境创建、数据/权重检查、smoke test、正式训练、结果汇总、预测可视化、结果分析图生成。 |
| [`logs/`](logs/) | 环境、下载、smoke、正式训练、审计日志。训练曲线图从 `logs/train/*.log` 解析。 |
| [`run/`](run/) | 训练输出目录。每个实验包含 `experiment_*`、`parameters.txt`、`checkpoint.pth.tar`、`model_best.pth.tar`、`best_pred.txt`。 |
| [`reports/`](reports/) | 实验 summary、CSV 表格、定性/定量图表。结果分析图位于 `reports/figures/deeplabv3plus_result_analysis/`。 |
| [`datasets/`](datasets/) | 本地 VOC/SBD 数据目录，不应提交到版本库。 |
| [`pretrained/`](pretrained/) | ImageNet backbone 预训练权重缓存，不应提交到版本库。 |
| [`env/`](env/)、`environment_*.yml`、`requirements_*.txt` | 复现环境记录。严格旧环境为 Python 3.6/PyTorch 0.4.1，实际主复现使用 `deeplab_torch19`。 |
| [`1802.02611v3.pdf`](1802.02611v3.pdf) | DeepLabv3+ 原论文 PDF。 |

## 核心流程

本项目的训练和验证链路如下：

1. `mypath.py` 指定 VOC/SBD 路径。
2. `dataloaders/` 读取 VOC2012 和可选 SBD，训练阶段执行随机翻转、缩放裁剪、模糊、归一化；验证阶段执行固定缩放裁剪。
3. `modeling/deeplab.py` 构建 DeepLabv3+：backbone 提取高层和低层特征，ASPP 聚合多尺度上下文，decoder 融合低层细节并输出分割 logits。
4. `utils/loss.py` 计算 CE 或 focal loss。
5. `train.py` 每个 epoch 训练后进入 validation，`utils/metrics.py` 计算 Pixel Accuracy、Mean Accuracy、mIoU、FWIoU。
6. `utils/saver.py` 保存 checkpoint，最佳 mIoU 对应 `model_best.pth.tar`。
7. `scripts/summarize_deeplab_run.py` 和 `scripts/generate_deeplab_result_analysis_figures.py` 从日志与 checkpoint 中整理指标表格和结果分析图。

## 环境说明

上游 README 的测试环境是 Python 3.6 + PyTorch 0.4.1。当前服务器上实际完成主复现的是兼容修复路线：

- Conda 环境：`deeplab_torch19`
- Python/PyTorch：Python 3.8 + PyTorch 1.9.1 + CUDA 11.1
- GPU：单张 RTX 3090 训练/推理
- 旧环境记录：`environment_deeplab_py36.yml`、`requirements_deeplab_py36.txt`
- 当前主环境记录：`environment_deeplab_torch19.yml`、`requirements_deeplab_torch19.txt`

检查环境：

```bash
source /public/apps/anaconda3/etc/profile.d/conda.sh
conda activate deeplab_torch19
python train.py --help
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available(), torch.cuda.device_count())
PY
```

注意：Codex/受限 shell 中有时看不到 CUDA，但 tmux 或显式 `CUDA_VISIBLE_DEVICES=<id>` 的训练/推理命令可以正常使用 GPU。以日志和 `nvidia-smi` 中实际进程为准。

## 数据目录

当前配置期望目录：

```text
datasets/
  VOCdevkit/
    VOC2012/
      JPEGImages/
      SegmentationClass/
      ImageSets/Segmentation/train.txt
      ImageSets/Segmentation/val.txt
  benchmark_RELEASE/
    dataset/
      img/
      cls/
      train.txt
      val.txt
```

检查数据：

```bash
python scripts/verify_voc_sbd_layout.py
```

数据和压缩包属于本地实验资产，默认不进入源码版本管理。

## 常用命令

所有长时间训练建议在 tmux 中执行；本项目提供了包装脚本，默认只暴露一张 GPU。

smoke test：

```bash
CONDA_ENV=deeplab_torch19 \
CHECKNAME=deeplab-resnet-smoke \
CUDA_VISIBLE_DEVICES=1 \
GPU_IDS=0 \
BATCH_SIZE=2 \
TEST_BATCH_SIZE=2 \
EPOCHS=1 \
scripts/start_smoke_voc_sbd.sh
```

单卡 ResNet VOC+SBD baseline：

```bash
CONDA_ENV=deeplab_torch19 \
CHECKNAME=deeplab-resnet-voc-sbd-torch19-1gpu \
CUDA_VISIBLE_DEVICES=1 \
GPU_IDS=0 \
BACKBONE=resnet \
BATCH_SIZE=4 \
TEST_BATCH_SIZE=4 \
LR=0.00175 \
OUT_STRIDE=16 \
LOSS_TYPE=ce \
USE_SBD=True \
EPOCHS=50 \
scripts/start_train_voc_sbd.sh
```

当前最佳单卡 batch8 实验：

```bash
CONDA_ENV=deeplab_torch19 \
CHECKNAME=deeplab-resnet-voc-sbd-b8-lr0035 \
CUDA_VISIBLE_DEVICES=1 \
GPU_IDS=0 \
BACKBONE=resnet \
BATCH_SIZE=8 \
TEST_BATCH_SIZE=8 \
LR=0.0035 \
OUT_STRIDE=16 \
LOSS_TYPE=ce \
USE_SBD=True \
EPOCHS=50 \
scripts/start_train_voc_sbd.sh
```

结果汇总：

```bash
python scripts/summarize_deeplab_run.py
python scripts/audit_reproduction_state.py --output logs/reproduction_audit.md
```

生成结果分析图：

```bash
CUDA_VISIBLE_DEVICES=2 \
MPLCONFIGDIR=/home/huayu/DeepLabv3+/logs/matplotlib \
/home/huayu/.conda/envs/deeplab_torch19/bin/python \
scripts/generate_deeplab_result_analysis_figures.py \
  --qualitative-samples 10 \
  --qualitative-cuda \
  --compute-per-class-iou \
  --per-class-cuda \
  --per-class-batch-size 4
```

## 已完成实验结果

以下数值来自本地单卡训练日志和 `reports/*summary.txt`，不能声称是与上游 4GPU/SyncBN 严格同配置复现。

| 实验 | best mIoU | checkpoint |
| --- | ---: | --- |
| ResNet VOC+SBD OS16 baseline, batch4, lr0.00175 | 77.42% | `run/pascal/deeplab-resnet-voc-sbd-torch19-1gpu/model_best.pth.tar` |
| ResNet VOC+SBD OS16, batch8, lr0.0035 | 79.28% | `run/pascal/deeplab-resnet-voc-sbd-b8-lr0035/model_best.pth.tar` |
| ResNet VOC-only OS16, batch4, lr0.00175 | 71.63% | `run/pascal/deeplab-resnet-voc-only-b4-lr00175/model_best.pth.tar` |
| ResNet VOC+SBD OS8, batch2, lr0.000875 | 72.05% | `run/pascal/deeplab-resnet-voc-sbd-os8-b2/model_best.pth.tar` |
| ResNet VOC+SBD focal loss, batch4, lr0.00175 | 72.96% | `run/pascal/deeplab-resnet-voc-sbd-focal-b4/model_best.pth.tar` |
| MobileNet VOC+SBD OS16, batch4, lr0.00175 | 68.44% | `run/pascal/deeplab-mobilenet-voc-sbd-b4/model_best.pth.tar` |
| DRN VOC+SBD, batch2, lr0.000875 | 61.28% | `run/pascal/deeplab-drn-voc-sbd-b2/model_best.pth.tar` |

结果图和表格：

- 定量对比、训练曲线、validation mIoU、定性预测和 per-class IoU：[`reports/figures/deeplabv3plus_result_analysis/`](reports/figures/deeplabv3plus_result_analysis/)
- 结果图说明和数据来源：[`reports/figures/deeplabv3plus_result_analysis/summary.md`](reports/figures/deeplabv3plus_result_analysis/summary.md)
- 指标表格：`reports/*.txt`、`reports/figures/deeplabv3plus_result_analysis/*.csv`
- 重要 checkpoint：[`checkpoints/`](checkpoints/)，通过 Git LFS 跟踪。

## GitHub 推送准备

当前运行环境中 `.git` 是一个只读挂载点，因此本项目使用 `.git_real/` 作为真实 Git 目录，并提供包装脚本：

```bash
scripts/git-local.sh status
scripts/git-local.sh log --oneline
```

已通过 `.gitignore` 排除本地数据和大文件：

- `datasets/`
- `run/`
- `logs/`
- `.conda_pkgs/`
- `env/`
- `pretrained/torch_home/`
- `*.pth`、`*.pth.tar`、`*.tar`、`*.tgz`、`*.zip`

例外：`checkpoints/*.pth.tar` 是需要共享的重要模型权重，已通过 Git LFS 跟踪。当前包含：

- `checkpoints/deeplab-resnet-voc-sbd-b8-lr0035_model_best.pth.tar`
- `checkpoints/deeplab-resnet-voc-sbd-torch19-1gpu_model_best.pth.tar`

首次克隆后下载真实 checkpoint 内容：

```bash
git lfs install
git lfs pull
```

推送到 GitHub 时先在 GitHub 创建空仓库，然后执行：

```bash
scripts/git-local.sh remote add origin git@github.com:<your-user>/<your-repo>.git
scripts/git-local.sh push -u origin main
```

如果使用 HTTPS remote：

```bash
scripts/git-local.sh remote add origin https://github.com/<your-user>/<your-repo>.git
scripts/git-local.sh push -u origin main
```

## 本地文件整理原则

- 源码和复现实验脚本保留在根目录及 `scripts/`、`dataloaders/`、`modeling/`、`utils/` 中。
- 数据、权重、训练输出和日志保留原路径，避免破坏已有命令和结果链接。
- `.gitignore` 中标记了本地数据、conda 缓存、权重、checkpoint、临时日志和训练输出。
- 若继续新增实验，请优先通过 `scripts/start_train_voc_sbd.sh` 设置 `CHECKNAME`，这样输出会自动进入 `run/pascal/<checkname>/`，日志进入 `logs/train/`。

---

# 上游 README：pytorch-deeplab-xception

**Update on 2018/12/06. Provide model trained on VOC and SBD datasets.**  

**Update on 2018/11/24. Release newest version code, which fix some previous issues and also add support for new backbones and multi-gpu training. For previous code, please see in `previous` branch**  

### TODO
- [x] Support different backbones
- [x] Support VOC, SBD, Cityscapes and COCO datasets
- [x] Multi-GPU training



| Backbone  | train/eval os  |mIoU in val |Pretrained Model|
| :-------- | :------------: |:---------: |:--------------:|
| ResNet    | 16/16          | 78.43%     | [google drive](https://drive.google.com/open?id=1NwcwlWqA-0HqAPk3dSNNPipGMF0iS0Zu) |
| MobileNet | 16/16          | 70.81%     | [google drive](https://drive.google.com/open?id=1G9mWafUAj09P4KvGSRVzIsV_U5OqFLdt) |
| DRN       | 16/16          | 78.87%     | [google drive](https://drive.google.com/open?id=131gZN_dKEXO79NknIQazPJ-4UmRrZAfI) |



### Introduction
This is a PyTorch(0.4.1) implementation of [DeepLab-V3-Plus](https://arxiv.org/pdf/1802.02611). It
can use Modified Aligned Xception and ResNet as backbone. Currently, we train DeepLab V3 Plus
using Pascal VOC 2012, SBD and Cityscapes datasets.

![Results](doc/results.png)


### Installation
The code was tested with Anaconda and Python 3.6. After installing the Anaconda environment:

0. Clone the repo:
    ```Shell
    git clone https://github.com/jfzhang95/pytorch-deeplab-xception.git
    cd pytorch-deeplab-xception
    ```

1. Install dependencies:

    For PyTorch dependency, see [pytorch.org](https://pytorch.org/) for more details.

    For custom dependencies:
    ```Shell
    pip install matplotlib pillow tensorboardX tqdm
    ```
### Training
Follow steps below to train your model:

0. Configure your dataset path in [mypath.py](https://github.com/jfzhang95/pytorch-deeplab-xception/blob/master/mypath.py).

1. Input arguments: (see full input arguments via python train.py --help):
    ```Shell
    usage: train.py [-h] [--backbone {resnet,xception,drn,mobilenet}]
                [--out-stride OUT_STRIDE] [--dataset {pascal,coco,cityscapes}]
                [--use-sbd] [--workers N] [--base-size BASE_SIZE]
                [--crop-size CROP_SIZE] [--sync-bn SYNC_BN]
                [--freeze-bn FREEZE_BN] [--loss-type {ce,focal}] [--epochs N]
                [--start_epoch N] [--batch-size N] [--test-batch-size N]
                [--use-balanced-weights] [--lr LR]
                [--lr-scheduler {poly,step,cos}] [--momentum M]
                [--weight-decay M] [--nesterov] [--no-cuda]
                [--gpu-ids GPU_IDS] [--seed S] [--resume RESUME]
                [--checkname CHECKNAME] [--ft] [--eval-interval EVAL_INTERVAL]
                [--no-val]

    ```

2. To train deeplabv3+ using Pascal VOC dataset and ResNet as backbone:
    ```Shell
    bash train_voc.sh
    ```
3. To train deeplabv3+ using COCO dataset and ResNet as backbone:
    ```Shell
    bash train_coco.sh
    ```    

### Acknowledgement
[PyTorch-Encoding](https://github.com/zhanghang1989/PyTorch-Encoding)

[Synchronized-BatchNorm-PyTorch](https://github.com/vacancy/Synchronized-BatchNorm-PyTorch)

[drn](https://github.com/fyu/drn)
