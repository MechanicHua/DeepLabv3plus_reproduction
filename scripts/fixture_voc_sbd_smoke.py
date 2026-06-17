#!/usr/bin/env python
from __future__ import print_function

import argparse
import os
import random
import shutil
import sys
import warnings

import numpy as np
import torch
from PIL import Image

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from dataloaders.datasets.combine_dbs import CombineDBs
from dataloaders.datasets.pascal import VOCSegmentation
from dataloaders.datasets.sbd import SBDSegmentation
from modeling.deeplab import DeepLab
from utils.loss import SegmentationLosses
from utils.metrics import Evaluator
from utils.saver import Saver


class Args(object):
    pass


class Tee(object):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def make_image(size, seed):
    rng = np.random.RandomState(seed)
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[:, :, 0] = (xx * 3 + seed * 17) % 255
    image[:, :, 1] = (yy * 5 + seed * 23) % 255
    image[:, :, 2] = rng.randint(0, 255, size=(size, size)).astype(np.uint8)
    return image


def make_mask(size, seed):
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    mask = ((xx // 8 + yy // 8 + seed) % 21).astype(np.uint8)
    mask[(xx + yy + seed) % 37 == 0] = 255
    return mask


def write_voc_sample(root, split, sample_id, seed, size):
    image_dir = os.path.join(root, "JPEGImages")
    mask_dir = os.path.join(root, "SegmentationClass")
    split_dir = os.path.join(root, "ImageSets", "Segmentation")
    for path in (image_dir, mask_dir, split_dir):
        if not os.path.exists(path):
            os.makedirs(path)

    Image.fromarray(make_image(size, seed)).save(os.path.join(image_dir, sample_id + ".jpg"))
    Image.fromarray(make_mask(size, seed)).save(os.path.join(mask_dir, sample_id + ".png"))

    split_file = os.path.join(split_dir, split + ".txt")
    with open(split_file, "a") as handle:
        handle.write(sample_id + "\n")


def write_sbd_sample(root, split, sample_id, seed, size):
    import scipy.io

    dataset_dir = os.path.join(root, "dataset")
    image_dir = os.path.join(dataset_dir, "img")
    mask_dir = os.path.join(dataset_dir, "cls")
    for path in (image_dir, mask_dir):
        if not os.path.exists(path):
            os.makedirs(path)

    Image.fromarray(make_image(size, seed)).save(os.path.join(image_dir, sample_id + ".jpg"))
    scipy.io.savemat(os.path.join(mask_dir, sample_id + ".mat"), {
        "GTcls": {
            "Segmentation": make_mask(size, seed),
        }
    })

    split_file = os.path.join(dataset_dir, split + ".txt")
    with open(split_file, "a") as handle:
        handle.write(sample_id + "\n")


def build_fixture(root, image_size):
    if os.path.exists(root):
        shutil.rmtree(root)
    voc_root = os.path.join(root, "VOCdevkit", "VOC2012")
    sbd_root = os.path.join(root, "benchmark_RELEASE")

    for ii, sample_id in enumerate(("voc_train_000", "voc_train_001")):
        write_voc_sample(voc_root, "train", sample_id, ii + 1, image_size)
    write_voc_sample(voc_root, "val", "voc_val_000", 10, image_size)
    write_voc_sample(voc_root, "val", "voc_val_001", 11, image_size)

    write_sbd_sample(sbd_root, "train", "sbd_train_000", 20, image_size)
    write_sbd_sample(sbd_root, "val", "sbd_val_000", 21, image_size)

    return voc_root, sbd_root


def main():
    parser = argparse.ArgumentParser(description="End-to-end synthetic VOC/SBD fixture smoke test.")
    parser.add_argument("--work-dir", default=os.path.join(ROOT_DIR, "logs", "fixture_smoke"))
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--crop-size", type=int, default=65)
    parser.add_argument("--base-size", type=int, default=65)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--backbone", default="resnet", choices=["resnet", "mobilenet"])
    parser.add_argument("--out-stride", type=int, default=16)
    parser.add_argument("--log-file", default=None, help="write stdout/stderr to this file as well as the terminal")
    args = parser.parse_args()

    if args.log_file is None:
        args.log_file = os.path.join(args.work_dir, "fixture_voc_sbd_smoke.log")
    log_dir = os.path.dirname(args.log_file)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_handle = open(args.log_file, "w")
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = Tee(original_stdout, log_handle)
    sys.stderr = Tee(original_stderr, log_handle)

    warnings.filterwarnings(
        "default",
        category=UserWarning,
        module="torch.nn.functional",
    )

    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)

    fixture_root = os.path.join(args.work_dir, "data")
    voc_root, sbd_root = build_fixture(fixture_root, args.image_size)

    dl_args = Args()
    dl_args.base_size = args.base_size
    dl_args.crop_size = args.crop_size

    voc_train = VOCSegmentation(dl_args, base_dir=voc_root, split="train")
    voc_val = VOCSegmentation(dl_args, base_dir=voc_root, split="val")
    sbd_train = SBDSegmentation(dl_args, base_dir=sbd_root, split=["train", "val"])
    train_set = CombineDBs([voc_train, sbd_train], excluded=[voc_val])

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_loader = torch.utils.data.DataLoader(voc_val, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = DeepLab(
        num_classes=21,
        backbone=args.backbone,
        output_stride=args.out_stride,
        sync_bn=False,
        freeze_bn=False,
        pretrained=False,
    )
    criterion = SegmentationLosses(cuda=False).build_loss(mode="ce")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.0)

    model.train()
    train_sample = next(iter(train_loader))
    image, target = train_sample["image"], train_sample["label"]
    optimizer.zero_grad()
    output = model(image)
    loss = criterion(output, target)
    loss.backward()
    optimizer.step()

    model.eval()
    evaluator = Evaluator(21)
    val_loss = 0.0
    for sample in val_loader:
        image, target = sample["image"], sample["label"]
        with torch.no_grad():
            output = model(image)
            val_loss += float(criterion(output, target).item())
        pred = np.argmax(output.data.cpu().numpy(), axis=1)
        evaluator.add_batch(target.cpu().numpy(), pred)

    acc = evaluator.Pixel_Accuracy()
    acc_class = evaluator.Pixel_Accuracy_Class()
    miou = evaluator.Mean_Intersection_over_Union()
    fwiou = evaluator.Frequency_Weighted_Intersection_over_Union()

    saver_args = Args()
    saver_args.dataset = "fixture_pascal"
    saver_args.checkname = "deeplab-{}-fixture-smoke".format(args.backbone)
    saver_args.backbone = args.backbone
    saver_args.out_stride = args.out_stride
    saver_args.lr = 0.001
    saver_args.lr_scheduler = "fixture"
    saver_args.loss_type = "ce"
    saver_args.pretrained = False
    saver_args.epochs = 1
    saver_args.base_size = args.base_size
    saver_args.crop_size = args.crop_size

    saver = Saver(saver_args)
    saver.save_experiment_config()
    saver.save_checkpoint({
        "epoch": 1,
        "state_dict": None,
        "optimizer": {},
        "best_pred": float(miou),
        "note": "Synthetic fixture smoke. Not a VOC/SBD reproduction metric.",
    }, is_best=True)

    print("fixture_root: {}".format(fixture_root))
    print("train_set_len: {}".format(len(train_set)))
    print("val_set_len: {}".format(len(voc_val)))
    print("train_loss: {:.6f}".format(float(loss.item())))
    print("val_loss: {:.6f}".format(val_loss))
    print("Acc:{}, Acc_class:{}, mIoU:{}, fwIoU: {}".format(acc, acc_class, miou, fwiou))
    print("run_dir: {}".format(saver.experiment_dir))
    print("log_file: {}".format(args.log_file))
    print("NOTE: synthetic fixture smoke only; do not compare with official VOC/SBD results")
    sys.stdout = original_stdout
    sys.stderr = original_stderr
    log_handle.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
