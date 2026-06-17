#!/usr/bin/env python
from __future__ import print_function

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from dataloaders.datasets.pascal import VOCSegmentation
from dataloaders.utils import decode_segmap
from modeling.deeplab import DeepLab


class Args(object):
    pass


def denormalize(image_tensor):
    image = image_tensor.cpu().numpy().transpose(1, 2, 0)
    image *= np.array((0.229, 0.224, 0.225))
    image += np.array((0.485, 0.456, 0.406))
    image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return image


def decode_target(target):
    target = target.astype(np.int64)
    target_vis = target.copy()
    target_vis[target_vis == 255] = 0
    return decode_segmap(target_vis, dataset="pascal")


def load_checkpoint_if_present(model, checkpoint_path):
    if checkpoint_path is None:
        print("checkpoint: none; using randomly initialized model")
        return False
    if not os.path.isfile(checkpoint_path):
        raise RuntimeError("checkpoint not found: {}".format(checkpoint_path))

    checkpoint = torch.load(checkpoint_path, map_location=lambda storage, loc: storage)
    state_dict = checkpoint.get("state_dict", checkpoint)
    if state_dict is None:
        print("checkpoint: {} has no state_dict; using randomly initialized model".format(checkpoint_path))
        return False
    model.load_state_dict(state_dict)
    print("checkpoint: loaded {}".format(checkpoint_path))
    return True


def parse_sample_indices(value):
    if value is None or value.strip() == "":
        return None
    indices = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        indices.append(int(item))
    return indices


def render_sample(dataset, model, sample_index, output_path, use_cuda):
    sample = dataset[sample_index % len(dataset)]
    image = sample["image"].unsqueeze(0)
    target = sample["label"].cpu().numpy().astype(np.uint8)
    if use_cuda:
        image = image.cuda()

    with torch.no_grad():
        output = model(image)
    pred = np.argmax(output.data.cpu().numpy(), axis=1)[0].astype(np.uint8)

    rgb_image = denormalize(sample["image"])
    gt_rgb = decode_target(target)
    pred_rgb = decode_segmap(pred, dataset="pascal")

    out_dir = os.path.dirname(output_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir)

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for ax, title, panel in zip(axes, ("Image", "GT", "Prediction"), (rgb_image, gt_rgb, pred_rgb)):
        ax.imshow(panel)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print("output: {}".format(output_path))


def build_fixture_dataset(work_dir, image_size, base_size, crop_size):
    from scripts.fixture_voc_sbd_smoke import build_fixture

    fixture_root = os.path.join(work_dir, "data")
    voc_root, _ = build_fixture(fixture_root, image_size)
    args = Args()
    args.base_size = base_size
    args.crop_size = crop_size
    dataset = VOCSegmentation(args, base_dir=voc_root, split="val")
    return dataset, voc_root


def build_real_dataset(dataset_root, base_size, crop_size):
    args = Args()
    args.base_size = base_size
    args.crop_size = crop_size
    dataset = VOCSegmentation(args, base_dir=dataset_root, split="val")
    return dataset


def main():
    parser = argparse.ArgumentParser(description="Visualize DeepLabv3+ prediction vs VOC ground truth.")
    parser.add_argument("--checkpoint", default=None, help="checkpoint with model state_dict")
    parser.add_argument("--dataset-root", default=os.path.join(ROOT_DIR, "datasets", "VOCdevkit", "VOC2012"))
    parser.add_argument("--output", default=os.path.join(ROOT_DIR, "reports", "figures", "voc_prediction_panel.png"))
    parser.add_argument("--output-dir", default=os.path.join(ROOT_DIR, "reports", "figures", "voc_val_predictions"))
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--sample-indices", default=None,
                        help="comma-separated VOC val indices; if set, writes one panel per index to --output-dir")
    parser.add_argument("--backbone", default="resnet", choices=["resnet", "xception", "drn", "mobilenet"])
    parser.add_argument("--out-stride", type=int, default=16)
    parser.add_argument("--crop-size", type=int, default=65)
    parser.add_argument("--base-size", type=int, default=65)
    parser.add_argument("--cuda", action="store_true", default=False,
                        help="run inference on CUDA; expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    parser.add_argument("--fixture", action="store_true", default=False,
                        help="generate and visualize a synthetic VOC-like fixture instead of real VOC")
    parser.add_argument("--fixture-work-dir", default=os.path.join(ROOT_DIR, "logs", "visualization_fixture"))
    parser.add_argument("--fixture-image-size", type=int, default=96)
    args = parser.parse_args()

    if args.fixture:
        dataset, dataset_root = build_fixture_dataset(
            args.fixture_work_dir,
            args.fixture_image_size,
            args.base_size,
            args.crop_size,
        )
        print("dataset: synthetic fixture at {}".format(dataset_root))
    else:
        dataset = build_real_dataset(args.dataset_root, args.base_size, args.crop_size)
        print("dataset: VOC val at {}".format(args.dataset_root))

    if len(dataset) == 0:
        raise RuntimeError("dataset is empty")

    model = DeepLab(
        num_classes=21,
        backbone=args.backbone,
        output_stride=args.out_stride,
        sync_bn=False,
        freeze_bn=False,
        pretrained=False,
    )
    load_checkpoint_if_present(model, args.checkpoint)
    use_cuda = args.cuda and torch.cuda.is_available()
    if args.cuda and not use_cuda:
        raise RuntimeError("--cuda was requested but torch.cuda.is_available() is False")
    if use_cuda:
        model = model.cuda()
    model.eval()

    sample_indices = parse_sample_indices(args.sample_indices)
    if sample_indices is None:
        render_sample(dataset, model, args.sample_index, args.output, use_cuda)
    else:
        for sample_index in sample_indices:
            output_path = os.path.join(args.output_dir, "voc_val_{:04d}.png".format(sample_index))
            render_sample(dataset, model, sample_index, output_path, use_cuda)
    print("NOTE: fixture/random visualizations are not VOC/SBD reproduction evidence")
    return 0


if __name__ == "__main__":
    sys.exit(main())
