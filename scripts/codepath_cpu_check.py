#!/usr/bin/env python
from __future__ import print_function

import argparse
import os
import sys

import numpy as np
import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from modeling.deeplab import DeepLab
from utils.loss import SegmentationLosses
from utils.metrics import Evaluator


def main():
    parser = argparse.ArgumentParser(description="CPU-only DeepLabv3+ code path check with synthetic tensors.")
    parser.add_argument("--backbone", default="resnet", choices=["resnet", "xception", "drn", "mobilenet"])
    parser.add_argument("--out-stride", type=int, default=16)
    parser.add_argument("--num-classes", type=int, default=21)
    parser.add_argument("--input-size", type=int, default=65)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output", default="logs/codepath/codepath_cpu_checkpoint.pth.tar")
    parser.add_argument("--save-state-dict", action="store_true", default=False,
                        help="save the full model state_dict; disabled by default to keep the check lightweight")
    args = parser.parse_args()

    torch.manual_seed(1)
    np.random.seed(1)

    model = DeepLab(
        num_classes=args.num_classes,
        backbone=args.backbone,
        output_stride=args.out_stride,
        sync_bn=False,
        freeze_bn=False,
        pretrained=False,
    )
    model.eval()

    image = torch.randn(args.batch_size, 3, args.input_size, args.input_size)
    target = torch.from_numpy(
        np.random.randint(0, args.num_classes, size=(args.batch_size, args.input_size, args.input_size)).astype("int64")
    )

    with torch.no_grad():
        output = model(image)
        loss = SegmentationLosses(cuda=False).build_loss(mode="ce")(output, target)

    pred = np.argmax(output.data.cpu().numpy(), axis=1)
    target_np = target.cpu().numpy()

    evaluator = Evaluator(args.num_classes)
    evaluator.add_batch(target_np, pred)

    acc = evaluator.Pixel_Accuracy()
    acc_class = evaluator.Pixel_Accuracy_Class()
    miou = evaluator.Mean_Intersection_over_Union()
    fwiou = evaluator.Frequency_Weighted_Intersection_over_Union()

    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    checkpoint = {
        "best_pred": float(miou),
        "backbone": args.backbone,
        "pretrained": False,
        "input_size": args.input_size,
        "output_shape": tuple(output.size()),
        "note": "Synthetic CPU code path check. Not a VOC/SBD reproduction metric.",
    }
    if args.save_state_dict:
        checkpoint["state_dict"] = model.state_dict()
    else:
        checkpoint["state_dict"] = None
        checkpoint["state_dict_omitted"] = True
    torch.save(checkpoint, args.output)

    print("backbone: {}".format(args.backbone))
    print("pretrained: False")
    print("input: {}".format(tuple(image.size())))
    print("output: {}".format(tuple(output.size())))
    print("loss: {:.6f}".format(float(loss.item())))
    print("Acc:{}, Acc_class:{}, mIoU:{}, fwIoU: {}".format(acc, acc_class, miou, fwiou))
    print("checkpoint: {}".format(args.output))
    print("state_dict_saved: {}".format(bool(args.save_state_dict)))
    print("NOTE: synthetic CPU check only; do not compare with official VOC/SBD results")
    return 0


if __name__ == "__main__":
    sys.exit(main())
