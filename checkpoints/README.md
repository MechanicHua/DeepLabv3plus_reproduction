# Important Checkpoints

These files are tracked with Git LFS because each checkpoint is larger than GitHub's normal 100 MB file limit.

## Included Files

| File | Source path | Purpose | Best mIoU | SHA256 |
| --- | --- | --- | ---: | --- |
| `deeplab-resnet-voc-sbd-b8-lr0035_model_best.pth.tar` | `run/pascal/deeplab-resnet-voc-sbd-b8-lr0035/model_best.pth.tar` | Best single-GPU VOC+SBD reproduction checkpoint | 79.28% | `bf2fb9d7e0d5e55ec51745df5b9b36978d992508fd439201d8be33b3edbfc45d` |
| `deeplab-resnet-voc-sbd-torch19-1gpu_model_best.pth.tar` | `run/pascal/deeplab-resnet-voc-sbd-torch19-1gpu/model_best.pth.tar` | Main single-GPU baseline checkpoint | 77.42% | `dd7d5206dfd574521c4214fe7fe548f2fd8e09d8176e9013332af1085dcd6a69` |

## Notes

- The full training output directories under `run/` remain excluded from Git.
- These checkpoint copies are intended for sharing the most important trained weights with the repository.
- GitHub users must have Git LFS enabled to fetch the real checkpoint contents:

```bash
git lfs install
git lfs pull
```
