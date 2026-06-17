#!/usr/bin/env python
from __future__ import print_function

import argparse
import os
import sys

import numpy as np
from PIL import Image


VALID_LABELS = set(list(range(21)) + [255])


def report(ok, message):
    prefix = "[OK]" if ok else "[FAIL]"
    print("{} {}".format(prefix, message))


def read_ids(split_file):
    with open(split_file, "r") as handle:
        return [line.strip() for line in handle if line.strip()]


def check_path(path, is_dir=False):
    exists = os.path.isdir(path) if is_dir else os.path.exists(path)
    report(exists, path)
    return exists


def check_label_values(mask, context):
    values = set(np.unique(mask).astype(np.int64).tolist())
    bad_values = sorted(values - VALID_LABELS)
    if bad_values:
        report(False, "{} has unexpected labels: {}".format(context, bad_values[:20]))
        return False
    report(True, "{} labels are within 0..20 or 255".format(context))
    return True


def verify_voc(root, sample_count):
    print("== VOC2012 ==")
    voc_root = os.path.join(root, "datasets", "VOCdevkit", "VOC2012")
    image_dir = os.path.join(voc_root, "JPEGImages")
    mask_dir = os.path.join(voc_root, "SegmentationClass")
    split_dir = os.path.join(voc_root, "ImageSets", "Segmentation")

    ok = True
    ok = check_path(image_dir, is_dir=True) and ok
    ok = check_path(mask_dir, is_dir=True) and ok

    for split in ("train", "val"):
        split_file = os.path.join(split_dir, split + ".txt")
        if not check_path(split_file):
            ok = False
            continue

        ids = read_ids(split_file)
        report(bool(ids), "{} contains {} ids".format(split_file, len(ids)))
        ok = bool(ids) and ok

        for sample_id in ids[:sample_count]:
            image_path = os.path.join(image_dir, sample_id + ".jpg")
            mask_path = os.path.join(mask_dir, sample_id + ".png")
            if not check_path(image_path) or not check_path(mask_path):
                ok = False
                continue
            with Image.open(image_path) as image, Image.open(mask_path) as mask:
                same_size = image.size == mask.size
                report(same_size, "VOC {} image/mask size {}".format(sample_id, image.size))
                ok = same_size and ok
                ok = check_label_values(np.array(mask), "VOC {}".format(sample_id)) and ok
    return ok


def load_sbd_mask(mat_path):
    import scipy.io

    mat = scipy.io.loadmat(mat_path)
    return mat["GTcls"][0]["Segmentation"][0]


def verify_sbd(root, sample_count):
    print("== SBD ==")
    dataset_dir = os.path.join(root, "datasets", "benchmark_RELEASE", "dataset")
    image_dir = os.path.join(dataset_dir, "img")
    mask_dir = os.path.join(dataset_dir, "cls")

    ok = True
    ok = check_path(image_dir, is_dir=True) and ok
    ok = check_path(mask_dir, is_dir=True) and ok

    for split in ("train", "val"):
        split_file = os.path.join(dataset_dir, split + ".txt")
        if not check_path(split_file):
            ok = False
            continue

        ids = read_ids(split_file)
        report(bool(ids), "{} contains {} ids".format(split_file, len(ids)))
        ok = bool(ids) and ok

        for sample_id in ids[:sample_count]:
            image_path = os.path.join(image_dir, sample_id + ".jpg")
            mat_path = os.path.join(mask_dir, sample_id + ".mat")
            if not check_path(image_path) or not check_path(mat_path):
                ok = False
                continue
            with Image.open(image_path) as image:
                mask = load_sbd_mask(mat_path)
                same_size = image.size == (mask.shape[1], mask.shape[0])
                report(same_size, "SBD {} image/mask size {}".format(sample_id, image.size))
                ok = same_size and ok
                ok = check_label_values(mask, "SBD {}".format(sample_id)) and ok
    return ok


def main():
    parser = argparse.ArgumentParser(description="Verify VOC2012 and SBD layout for DeepLabv3+ reproduction.")
    parser.add_argument("--root", default=os.getcwd(), help="project root directory")
    parser.add_argument("--samples", type=int, default=3, help="number of ids per split to inspect")
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    print("root: {}".format(root))
    voc_ok = verify_voc(root, args.samples)
    sbd_ok = verify_sbd(root, args.samples)

    if voc_ok and sbd_ok:
        print("dataset layout verification passed")
        return 0
    print("dataset layout verification failed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
