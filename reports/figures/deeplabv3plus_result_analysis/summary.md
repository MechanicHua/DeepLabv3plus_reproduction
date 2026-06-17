# DeepLabv3+ Result Analysis Figures

- Generated at: `2026-06-17 02:41:00`
- Output directory: `reports/figures/deeplabv3plus_result_analysis`
- Command: `CUDA_VISIBLE_DEVICES=2 MPLCONFIGDIR=/home/huayu/DeepLabv3+/logs/matplotlib /home/huayu/.conda/envs/deeplab_torch19/bin/python scripts/generate_deeplab_result_analysis_figures.py --qualitative-samples 10 --qualitative-cuda --compute-per-class-iou --per-class-cuda --per-class-batch-size 4`

## Figure Inventory

- `result_miou_comparison`: `reports/figures/deeplabv3plus_result_analysis/result_miou_comparison.png`, `reports/figures/deeplabv3plus_result_analysis/result_miou_comparison.pdf`
- `training_loss_curve`: `reports/figures/deeplabv3plus_result_analysis/training_loss_curve.png`, `reports/figures/deeplabv3plus_result_analysis/training_loss_curve.pdf`
- `validation_miou_curve`: `reports/figures/deeplabv3plus_result_analysis/validation_miou_curve.png`, `reports/figures/deeplabv3plus_result_analysis/validation_miou_curve.pdf`
- `voc_val_predictions_grid`: `reports/figures/deeplabv3plus_result_analysis/voc_val_predictions_grid.png`, `reports/figures/deeplabv3plus_result_analysis/voc_val_predictions_grid.pdf`
- `per_class_iou`: `reports/figures/deeplabv3plus_result_analysis/per_class_iou.png`, `reports/figures/deeplabv3plus_result_analysis/per_class_iou.pdf`

## Quantitative Sources

| Experiment | Best mIoU | Summary | Log | Checkpoint |
| --- | ---: | --- | --- | --- |
| ResNet VOC+SBD OS16 | 77.42% | `reports/deeplab_resnet_voc_sbd_torch19_1gpu_summary.txt` | `logs/train/deeplab-resnet-voc-sbd-torch19-1gpu_20260527_130034.log` | `run/pascal/deeplab-resnet-voc-sbd-torch19-1gpu/model_best.pth.tar` |
| ResNet Batch8 OS16 | 79.28% | `reports/deeplab_resnet_voc_sbd_b8_lr0035_summary.txt` | `logs/train/deeplab-resnet-voc-sbd-b8-lr0035_20260527_234834.log` | `run/pascal/deeplab-resnet-voc-sbd-b8-lr0035/model_best.pth.tar` |
| ResNet VOC only OS16 | 71.63% | `reports/deeplab_resnet_voc_only_b4_lr00175_summary.txt` | `logs/train/deeplab-resnet-voc-only-b4-lr00175_20260528_181735.log` | `run/pascal/deeplab-resnet-voc-only-b4-lr00175/model_best.pth.tar` |
| ResNet VOC+SBD OS8 | 72.05% | `reports/deeplab_resnet_voc_sbd_os8_b2_summary.txt` | `logs/train/deeplab-resnet-voc-sbd-os8-b2_20260528_212316.log` | `run/pascal/deeplab-resnet-voc-sbd-os8-b2/model_best.pth.tar` |
| ResNet Focal OS16 | 72.96% | `reports/deeplab_resnet_voc_sbd_focal_b4_summary.txt` | `logs/train/deeplab-resnet-voc-sbd-focal-b4_20260605_151212.log` | `run/pascal/deeplab-resnet-voc-sbd-focal-b4/model_best.pth.tar` |
| MobileNet VOC+SBD OS16 | 68.44% | `reports/deeplab_mobilenet_voc_sbd_b4_summary.txt` | `logs/train/deeplab-mobilenet-voc-sbd-b4_20260607_003904.log` | `run/pascal/deeplab-mobilenet-voc-sbd-b4/model_best.pth.tar` |
| DRN VOC+SBD OS8 | 61.28% | `reports/deeplab_drn_voc_sbd_b2_summary.txt` | `logs/train/deeplab-drn-voc-sbd-b2_20260607_132030.log` | `run/pascal/deeplab-drn-voc-sbd-b2/model_best.pth.tar` |

## Checkpoint Used For Inference

- Qualitative/per-class default checkpoint: `run/pascal/deeplab-resnet-voc-sbd-b8-lr0035/model_best.pth.tar`
- Model setting: backbone `resnet`, output stride `16`.

## Parsing And Inference Notes

- Parsed experiment summaries into `reports/figures/deeplabv3plus_result_analysis/result_miou_table.csv`.
- Parsed epoch curves into `reports/figures/deeplabv3plus_result_analysis/validation_metrics_by_epoch.csv`.
- mIoU comparison uses `reports/*summary.txt` and README reference values.
- Training loss curve uses epoch-end average `Train loss` parsed from `logs/train/*.log`.
- Validation mIoU curve uses epoch-level `Validation` blocks parsed from `logs/train/*.log`.
- Qualitative grid generated with run/pascal/deeplab-resnet-voc-sbd-b8-lr0035/model_best.pth.tar on CUDA.
- Per-class IoU computed on full VOC val with run/pascal/deeplab-resnet-voc-sbd-b8-lr0035/model_best.pth.tar on CUDA.

## Missing Or Skipped Items

- No requested figure was skipped.

## Result Analysis Notes

- 单卡 ResNet VOC+SBD baseline 的 best mIoU 为 77.42%，batch8/lr0.0035 实验达到 79.28%，提升 1.86 个百分点。
- VOC-only 实验 best mIoU 为 71.63%，明显低于 VOC+SBD 的 79.28%，说明 SBD 扩展数据对本复现结果贡献显著。
- OS8 和 focal loss 在本单卡配置下未超过 CE/OS16 baseline，分别为 72.05% 和 72.96%，说明更高分辨率输出或换 loss 并不必然带来收益。
- MobileNet 达到 68.44%，低于 ResNet 但训练成本更低；DRN 为 61.28%，本地单卡结果低于 README 参考，可能受 batch size、BN 行为和 backbone 适配影响。
- 最优单卡结果 79.28% 已接近或超过 README ResNet 参考 78.43%，但训练 batch/GPU 设置不同，因此应表述为单卡近似复现结果，而非严格同配置复现。
