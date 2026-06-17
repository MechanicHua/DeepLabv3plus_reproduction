# DeepLabv3+ Reproduction Log

This file keeps a compact record of the reproducible VOC/SBD experiments in this workspace. It intentionally contains experiment status, commands, checkpoints, metrics, and output artifacts only.

## Project

- Upstream project: `jfzhang95/pytorch-deeplab-xception`
- Recorded upstream HEAD: `9135e104a7a51ea9effa9c6676a2fcffe6a6a2e6`
- Main local target: Pascal VOC 2012 validation with VOC2012 + SBD training data
- Main environment: `deeplab_torch19`, Python 3.8, PyTorch 1.9.1 + CUDA 11.1
- GPU policy used for the completed experiments: single GPU only

## Data Layout

Expected local data paths:

```text
datasets/
  VOCdevkit/VOC2012/
  benchmark_RELEASE/dataset/
```

These data directories are intentionally excluded from Git.

## Main Scripts

- Training entry: `train.py`
- Single-GPU training wrapper: `scripts/start_train_voc_sbd.sh`
- Smoke-test wrapper: `scripts/start_smoke_voc_sbd.sh`
- Dataset verifier: `scripts/verify_voc_sbd_layout.py`
- Run summarizer: `scripts/summarize_deeplab_run.py`
- Result figure generator: `scripts/generate_deeplab_result_analysis_figures.py`

## Completed Results

All values below are single-GPU reproduction results. They should not be described as strict 4GPU/SyncBN official-setting results.

| Experiment | Best mIoU | Checkpoint |
| --- | ---: | --- |
| ResNet VOC+SBD OS16, batch4, lr0.00175 | 77.42% | `run/pascal/deeplab-resnet-voc-sbd-torch19-1gpu/model_best.pth.tar` |
| ResNet VOC+SBD OS16, batch8, lr0.0035 | 79.28% | `run/pascal/deeplab-resnet-voc-sbd-b8-lr0035/model_best.pth.tar` |
| ResNet VOC-only OS16, batch4, lr0.00175 | 71.63% | `run/pascal/deeplab-resnet-voc-only-b4-lr00175/model_best.pth.tar` |
| ResNet VOC+SBD OS8, batch2, lr0.000875 | 72.05% | `run/pascal/deeplab-resnet-voc-sbd-os8-b2/model_best.pth.tar` |
| ResNet VOC+SBD focal loss, batch4, lr0.00175 | 72.96% | `run/pascal/deeplab-resnet-voc-sbd-focal-b4/model_best.pth.tar` |
| MobileNet VOC+SBD OS16, batch4, lr0.00175 | 68.44% | `run/pascal/deeplab-mobilenet-voc-sbd-b4/model_best.pth.tar` |
| DRN VOC+SBD, batch2, lr0.000875 | 61.28% | `run/pascal/deeplab-drn-voc-sbd-b2/model_best.pth.tar` |

Checkpoint files and `run/` outputs are intentionally excluded from Git.

## Result Artifacts Kept In Git

- Experiment summaries: `reports/*.txt`
- Result-analysis figures and CSV files: `reports/figures/deeplabv3plus_result_analysis/`
- Earlier visualization panels: `reports/figures/voc_val_predictions/`, `reports/figures/voc_val_predictions_drn/`
- Additional result assets: `reports/result_assets/`

## Result Figure Generation

Command used for the final result-analysis assets:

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

Main generated files:

- `reports/figures/deeplabv3plus_result_analysis/result_miou_comparison.png`
- `reports/figures/deeplabv3plus_result_analysis/training_loss_curve.png`
- `reports/figures/deeplabv3plus_result_analysis/validation_miou_curve.png`
- `reports/figures/deeplabv3plus_result_analysis/voc_val_predictions_grid.png`
- `reports/figures/deeplabv3plus_result_analysis/per_class_iou.png`
- `reports/figures/deeplabv3plus_result_analysis/result_miou_table.csv`
- `reports/figures/deeplabv3plus_result_analysis/validation_metrics_by_epoch.csv`
- `reports/figures/deeplabv3plus_result_analysis/per_class_iou.csv`

## Git Exclusion Policy

Excluded from Git:

- `datasets/`
- `run/`
- `logs/`
- `.conda_pkgs/`
- `env/`
- `pretrained/torch_home/`
- checkpoint and archive files such as `*.pth.tar`, `*.tar`, `*.tgz`, `*.zip`

Kept in Git:

- source code
- environment specification files
- reproduction helper scripts
- README and compact reproduction log
- result summaries, figures, and CSV tables
