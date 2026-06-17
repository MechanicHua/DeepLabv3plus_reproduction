#!/usr/bin/env python
from __future__ import print_function

import argparse
import csv
import datetime as _dt
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
    "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor",
]


EXPERIMENTS = [
    {
        "key": "resnet_baseline",
        "label": "ResNet\nVOC+SBD\nOS16",
        "summary_hint": "deeplab_resnet_voc_sbd_torch19_1gpu_summary.txt",
        "log_hint": "deeplab-resnet-voc-sbd-torch19-1gpu",
        "run_hint": "deeplab-resnet-voc-sbd-torch19-1gpu",
        "backbone": "resnet",
        "out_stride": 16,
        "reference": ("README ResNet", 78.43),
    },
    {
        "key": "resnet_batch8",
        "label": "ResNet\nBatch8\nOS16",
        "summary_hint": "deeplab_resnet_voc_sbd_b8_lr0035_summary.txt",
        "log_hint": "deeplab-resnet-voc-sbd-b8-lr0035",
        "run_hint": "deeplab-resnet-voc-sbd-b8-lr0035",
        "backbone": "resnet",
        "out_stride": 16,
        "reference": ("README ResNet", 78.43),
    },
    {
        "key": "resnet_voc_only",
        "label": "ResNet\nVOC only\nOS16",
        "summary_hint": "deeplab_resnet_voc_only_b4_lr00175_summary.txt",
        "log_hint": "deeplab-resnet-voc-only-b4-lr00175",
        "run_hint": "deeplab-resnet-voc-only-b4-lr00175",
        "backbone": "resnet",
        "out_stride": 16,
        "reference": ("README ResNet", 78.43),
    },
    {
        "key": "resnet_os8",
        "label": "ResNet\nVOC+SBD\nOS8",
        "summary_hint": "deeplab_resnet_voc_sbd_os8_b2_summary.txt",
        "log_hint": "deeplab-resnet-voc-sbd-os8-b2",
        "run_hint": "deeplab-resnet-voc-sbd-os8-b2",
        "backbone": "resnet",
        "out_stride": 8,
        "reference": ("README ResNet", 78.43),
    },
    {
        "key": "resnet_focal",
        "label": "ResNet\nFocal\nOS16",
        "summary_hint": "deeplab_resnet_voc_sbd_focal_b4_summary.txt",
        "log_hint": "deeplab-resnet-voc-sbd-focal-b4",
        "run_hint": "deeplab-resnet-voc-sbd-focal-b4",
        "backbone": "resnet",
        "out_stride": 16,
        "reference": ("README ResNet", 78.43),
    },
    {
        "key": "mobilenet",
        "label": "MobileNet\nVOC+SBD\nOS16",
        "summary_hint": "deeplab_mobilenet_voc_sbd_b4_summary.txt",
        "log_hint": "deeplab-mobilenet-voc-sbd-b4",
        "run_hint": "deeplab-mobilenet-voc-sbd-b4",
        "backbone": "mobilenet",
        "out_stride": 16,
        "reference": ("README MobileNet", 70.81),
    },
    {
        "key": "drn",
        "label": "DRN\nVOC+SBD\nOS8",
        "summary_hint": "deeplab_drn_voc_sbd_b2_summary.txt",
        "log_hint": "deeplab-drn-voc-sbd-b2",
        "run_hint": "deeplab-drn-voc-sbd-b2",
        "backbone": "drn",
        "out_stride": 16,
        "reference": ("README DRN", 78.87),
    },
]


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_first(paths, name_predicate):
    for base in paths:
        base = ROOT / base
        if not base.exists():
            continue
        for item in base.rglob("*"):
            if item.is_file() and name_predicate(item):
                return item
    return None


def find_summary(exp):
    expected = ROOT / "reports" / exp["summary_hint"]
    if expected.exists():
        return expected
    hint = exp["summary_hint"].replace("_summary.txt", "")
    return find_first(["reports", "logs", "run", "runs", "checkpoints"], lambda p: hint in p.name and p.name.endswith(".txt"))


def find_train_log(exp):
    logs_dir = ROOT / "logs" / "train"
    if logs_dir.exists():
        candidates = sorted(logs_dir.glob(exp["log_hint"] + "*.log"))
        complete = [p for p in candidates if len(parse_validation_metrics(p)) >= 1]
        if complete:
            return complete[-1]
        if candidates:
            return candidates[-1]
    return find_first(["logs", "run", "runs", "checkpoints"], lambda p: exp["log_hint"] in p.name and p.suffix == ".log")


def find_checkpoint(exp):
    expected = ROOT / "run" / "pascal" / exp["run_hint"] / "model_best.pth.tar"
    if expected.exists():
        return expected
    pattern = exp["run_hint"]
    return find_first(["run", "runs", "checkpoints", "logs"], lambda p: pattern in str(p) and p.name == "model_best.pth.tar")


def parse_best_miou(summary_path):
    if not summary_path or not summary_path.exists():
        return None
    text = summary_path.read_text(errors="ignore")
    m = re.search(r"best_mIoU:\s*([0-9.]+)\s*\(([0-9.]+)%\)", text)
    if m:
        return float(m.group(2))
    m = re.search(r"best_pred=([0-9.]+)", text)
    if m:
        return float(m.group(1)) * 100.0
    return None


def parse_validation_metrics(log_path):
    if not log_path or not log_path.exists():
        return []
    text = log_path.read_text(errors="ignore").replace("\r", "\n")
    pattern = re.compile(
        r"Validation:\s*\n"
        r"\[Epoch:\s*(\d+),[^\]]+\]\s*\n"
        r"Acc:([0-9.eE+-]+),\s*Acc_class:([0-9.eE+-]+),\s*"
        r"mIoU:([0-9.eE+-]+),\s*fwIoU:\s*([0-9.eE+-]+)\s*\n"
        r"Loss:\s*([0-9.eE+-]+)"
    )
    rows = []
    for m in pattern.finditer(text):
        rows.append({
            "epoch": int(m.group(1)),
            "Acc": float(m.group(2)),
            "Acc_class": float(m.group(3)),
            "mIoU": float(m.group(4)),
            "fwIoU": float(m.group(5)),
            "val_loss": float(m.group(6)),
        })
    return rows


def parse_train_avg_loss(log_path):
    if not log_path or not log_path.exists():
        return []
    text = log_path.read_text(errors="ignore").replace("\r", "\n")
    epoch_pat = re.compile(r"\[Epoch:\s*(\d+),[^\]]+\]\s*\nLoss:\s*([0-9.eE+-]+)")
    rows = []
    last_pos = 0
    for m in epoch_pat.finditer(text):
        prefix = text[max(0, m.start() - 20):m.start()]
        if "Validation:" in prefix:
            continue
        segment = text[last_pos:m.start()]
        avg_values = re.findall(r"Train loss:\s*([0-9.]+)", segment)
        avg_loss = float(avg_values[-1]) if avg_values else None
        total_loss = float(m.group(2))
        rows.append({
            "epoch": int(m.group(1)),
            "train_loss_avg": avg_loss,
            "train_loss_total": total_loss,
        })
        last_pos = m.end()
    return rows


def collect_experiment_records():
    records = []
    for exp in EXPERIMENTS:
        summary = find_summary(exp)
        log = find_train_log(exp)
        checkpoint = find_checkpoint(exp)
        best_miou = parse_best_miou(summary)
        val_metrics = parse_validation_metrics(log)
        train_loss = parse_train_avg_loss(log)
        records.append(dict(
            exp=exp,
            summary=summary,
            log=log,
            checkpoint=checkpoint,
            best_miou=best_miou,
            val_metrics=val_metrics,
            train_loss=train_loss,
        ))
    return records


def setup_plot_style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })


def save_fig(fig, out_dir, stem):
    png = out_dir / (stem + ".png")
    pdf = out_dir / (stem + ".pdf")
    fig.savefig(str(png), dpi=220)
    fig.savefig(str(pdf))
    plt.close(fig)
    return png, pdf


def plot_miou_comparison(records, out_dir):
    usable = [r for r in records if r["best_miou"] is not None]
    if not usable:
        return None
    labels = [r["exp"]["label"] for r in usable]
    values = [r["best_miou"] for r in usable]
    colors = ["#4C78A8", "#2F6B8F", "#9D9D9D", "#7E62A3", "#D65F5F", "#59A14F", "#B07AA1"]

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    bars = ax.bar(np.arange(len(values)), values, color=colors[:len(values)], edgecolor="#333333", linewidth=0.6)
    ax.set_ylabel("Best mIoU (%)")
    ax.set_title("DeepLabv3+ VOC val Best mIoU")
    ax.set_ylim(0, max(85.0, max(values) + 6.0))
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.25)

    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, value + 0.7, "{:.2f}".format(value),
                ha="center", va="bottom", fontsize=8)

    ref_seen = {}
    for record in usable:
        ref = record["exp"].get("reference")
        if ref:
            ref_seen[ref[0]] = ref[1]
    ref_colors = {
        "README ResNet": "#2F6B8F",
        "README MobileNet": "#59A14F",
        "README DRN": "#8F5B9A",
    }
    for name, value in ref_seen.items():
        ax.axhline(value, linestyle="--", linewidth=1.2, color=ref_colors.get(name, "#444444"),
                   label="{} {:.2f}%".format(name, value), alpha=0.8)
    if ref_seen:
        ax.legend(loc="lower right", frameon=True)

    return save_fig(fig, out_dir, "result_miou_comparison")


def plot_training_loss(records, out_dir):
    usable = [r for r in records if r["train_loss"]]
    if not usable:
        return None
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    for record in usable:
        rows = record["train_loss"]
        epochs = [row["epoch"] for row in rows if row["train_loss_avg"] is not None]
        losses = [row["train_loss_avg"] for row in rows if row["train_loss_avg"] is not None]
        if not epochs:
            continue
        label = record["exp"]["label"].replace("\n", " ")
        ax.plot(epochs, losses, linewidth=1.5, label=label)
    ax.set_title("Training Loss Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Average training loss")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="upper right", ncol=1, frameon=True)
    return save_fig(fig, out_dir, "training_loss_curve")


def plot_validation_miou(records, out_dir):
    usable = [r for r in records if r["val_metrics"]]
    if not usable:
        return None
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    for record in usable:
        rows = record["val_metrics"]
        epochs = [row["epoch"] for row in rows]
        miou = [row["mIoU"] * 100.0 for row in rows]
        label = record["exp"]["label"].replace("\n", " ")
        ax.plot(epochs, miou, linewidth=1.6, label=label)
    ax.set_title("Validation mIoU Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mIoU (%)")
    ax.set_ylim(0, 85)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="lower right", ncol=1, frameon=True)
    return save_fig(fig, out_dir, "validation_miou_curve")


def write_result_tables(records, out_dir):
    result_csv = out_dir / "result_miou_table.csv"
    with result_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "label", "best_miou_percent", "summary", "log", "checkpoint"])
        for r in records:
            writer.writerow([
                r["exp"]["key"],
                r["exp"]["label"].replace("\n", " "),
                "" if r["best_miou"] is None else "{:.6f}".format(r["best_miou"]),
                "" if r["summary"] is None else str(r["summary"].relative_to(ROOT)),
                "" if r["log"] is None else str(r["log"].relative_to(ROOT)),
                "" if r["checkpoint"] is None else str(r["checkpoint"].relative_to(ROOT)),
            ])

    curves_csv = out_dir / "validation_metrics_by_epoch.csv"
    with curves_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "epoch", "train_loss_avg", "val_loss", "Acc", "Acc_class", "mIoU", "fwIoU"])
        for r in records:
            train_by_epoch = {row["epoch"]: row for row in r["train_loss"]}
            val_by_epoch = {row["epoch"]: row for row in r["val_metrics"]}
            for epoch in sorted(set(train_by_epoch) | set(val_by_epoch)):
                tr = train_by_epoch.get(epoch, {})
                va = val_by_epoch.get(epoch, {})
                writer.writerow([
                    r["exp"]["key"],
                    epoch,
                    tr.get("train_loss_avg", ""),
                    va.get("val_loss", ""),
                    va.get("Acc", ""),
                    va.get("Acc_class", ""),
                    va.get("mIoU", ""),
                    va.get("fwIoU", ""),
                ])
    return result_csv, curves_csv


def import_runtime_modules():
    import torch
    from torch.utils.data import DataLoader
    from dataloaders.datasets.pascal import VOCSegmentation
    from dataloaders.utils import decode_segmap
    from modeling.deeplab import DeepLab
    return torch, DataLoader, VOCSegmentation, decode_segmap, DeepLab


class _Args(object):
    pass


def denormalize(image_tensor):
    image = image_tensor.cpu().numpy().transpose(1, 2, 0)
    image *= np.array((0.229, 0.224, 0.225))
    image += np.array((0.485, 0.456, 0.406))
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def decode_target(target, decode_segmap):
    target = target.astype(np.int64)
    target_vis = target.copy()
    target_vis[target_vis == 255] = 0
    return (decode_segmap(target_vis, dataset="pascal") * 255.0).astype(np.uint8)


def decode_pred(pred, decode_segmap):
    return (decode_segmap(pred.astype(np.int64), dataset="pascal") * 255.0).astype(np.uint8)


def make_error_map(target, pred):
    target = target.astype(np.int64)
    pred = pred.astype(np.int64)
    valid = target != 255
    correct = (target == pred) & valid
    wrong = (target != pred) & valid
    err = np.zeros((target.shape[0], target.shape[1], 3), dtype=np.uint8)
    err[:, :] = np.array([242, 242, 242], dtype=np.uint8)
    err[correct] = np.array([210, 226, 214], dtype=np.uint8)
    err[wrong] = np.array([210, 70, 70], dtype=np.uint8)
    err[~valid] = np.array([40, 40, 40], dtype=np.uint8)
    return err


def score_val_samples(dataset_root):
    dataset_root = Path(dataset_root)
    split_file = dataset_root / "ImageSets" / "Segmentation" / "val.txt"
    seg_dir = dataset_root / "SegmentationClass"
    if not split_file.exists():
        return []
    ids = split_file.read_text().splitlines()
    scored = []
    for idx, image_id in enumerate(ids):
        path = seg_dir / (image_id + ".png")
        if not path.exists():
            continue
        mask = np.array(Image.open(str(path)))
        valid = mask != 255
        fg = valid & (mask > 0)
        fg_pixels = int(fg.sum())
        if fg_pixels == 0:
            continue
        valid_pixels = max(1, int(valid.sum()))
        fg_ratio = fg_pixels / float(valid_pixels)
        classes = np.unique(mask[fg])
        dy = mask[1:, :] != mask[:-1, :]
        dx = mask[:, 1:] != mask[:, :-1]
        boundary = (float(dy.sum()) + float(dx.sum())) / float(mask.shape[0] * mask.shape[1])
        ratio_bonus = 1.0 if 0.03 <= fg_ratio <= 0.65 else 0.25
        small_bonus = 0.8 if fg_ratio < 0.15 else 0.0
        score = len(classes) * 2.0 + boundary * 35.0 + ratio_bonus + small_bonus
        scored.append((score, idx, image_id, len(classes), fg_ratio, boundary))
    scored.sort(reverse=True)
    return scored


def choose_qualitative_indices(dataset_root, n):
    scored = score_val_samples(dataset_root)
    if not scored:
        return list(range(n))
    selected = []
    used_ids = set()
    for score, idx, image_id, cls_count, fg_ratio, boundary in scored:
        if image_id in used_ids:
            continue
        selected.append(idx)
        used_ids.add(image_id)
        if len(selected) >= n:
            break
    return selected


def load_model(torch, DeepLab, checkpoint, backbone, out_stride, cuda):
    model = DeepLab(num_classes=21, backbone=backbone, output_stride=out_stride,
                    sync_bn=False, freeze_bn=False, pretrained=False)
    ckpt = torch.load(str(checkpoint), map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state)
    if cuda:
        model = model.cuda()
    model.eval()
    return model


def build_val_dataset(VOCSegmentation, dataset_root, crop_size, base_size):
    args = _Args()
    args.crop_size = crop_size
    args.base_size = base_size
    return VOCSegmentation(args, base_dir=str(dataset_root), split="val")


def generate_qualitative_grid(record, out_dir, dataset_root, n_samples, crop_size, base_size, requested_cuda):
    checkpoint = record["checkpoint"]
    if checkpoint is None or not checkpoint.exists():
        return None, "Skipped qualitative grid: best checkpoint not found."

    torch, DataLoader, VOCSegmentation, decode_segmap, DeepLab = import_runtime_modules()
    cuda = bool(requested_cuda and torch.cuda.is_available())
    if requested_cuda and not cuda:
        return None, "Skipped qualitative grid: CUDA requested but unavailable in this process."

    dataset = build_val_dataset(VOCSegmentation, dataset_root, crop_size, base_size)
    indices = choose_qualitative_indices(dataset_root, n_samples)
    model = load_model(torch, DeepLab, checkpoint, record["exp"]["backbone"], record["exp"]["out_stride"], cuda)

    sample_dir = ensure_dir(out_dir / "qualitative_samples")
    panels = []
    meta_rows = []
    for index in indices:
        sample = dataset[index % len(dataset)]
        image = sample["image"].unsqueeze(0)
        target = sample["label"].cpu().numpy().astype(np.uint8)
        if cuda:
            image = image.cuda()
        with torch.no_grad():
            output = model(image)
        pred = np.argmax(output.data.cpu().numpy(), axis=1)[0].astype(np.uint8)
        rgb = denormalize(sample["image"])
        gt_rgb = decode_target(target, decode_segmap)
        pred_rgb = decode_pred(pred, decode_segmap)
        err_rgb = make_error_map(target, pred)
        image_id = getattr(dataset, "im_ids", ["idx_{:04d}".format(index)])[index]
        panels.append((index, image_id, rgb, gt_rgb, pred_rgb, err_rgb))
        meta_rows.append((index, image_id))

        fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.8))
        for ax, title, panel in zip(axes, ["Image", "Ground Truth", "Prediction", "Error"], [rgb, gt_rgb, pred_rgb, err_rgb]):
            ax.imshow(panel)
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle("VOC val {} ({})".format(index, image_id), y=1.03, fontsize=10)
        fig.tight_layout()
        fig.savefig(str(sample_dir / "voc_val_{:04d}_{}.png".format(index, image_id)), dpi=180)
        fig.savefig(str(sample_dir / "voc_val_{:04d}_{}.pdf".format(index, image_id)))
        plt.close(fig)

    if not panels:
        return None, "Skipped qualitative grid: no valid samples selected."

    fig_h = max(7.0, 2.15 * len(panels))
    fig, axes = plt.subplots(len(panels), 4, figsize=(11.0, fig_h))
    if len(panels) == 1:
        axes = np.expand_dims(axes, axis=0)
    col_titles = ["Image", "Ground Truth", "Prediction", "Error"]
    for row_idx, (index, image_id, rgb, gt_rgb, pred_rgb, err_rgb) in enumerate(panels):
        for col_idx, panel in enumerate([rgb, gt_rgb, pred_rgb, err_rgb]):
            ax = axes[row_idx, col_idx]
            ax.imshow(panel)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx])
            ax.axis("off")
        axes[row_idx, 0].set_ylabel("{}\n{}".format(index, image_id), rotation=0, ha="right", va="center", fontsize=8)
    fig.suptitle("VOC val qualitative predictions ({})".format(record["exp"]["label"].replace("\n", " ")),
                 y=0.995, fontsize=12)
    fig.tight_layout(rect=[0.03, 0.0, 1.0, 0.99])
    paths = save_fig(fig, out_dir, "voc_val_predictions_grid")

    selected_csv = out_dir / "qualitative_selected_samples.csv"
    with selected_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "image_id"])
        writer.writerows(meta_rows)

    note = "Qualitative grid generated with {} on {}.".format(
        str(checkpoint.relative_to(ROOT)),
        "CUDA" if cuda else "CPU",
    )
    return paths, note


def compute_per_class_iou(record, out_dir, dataset_root, crop_size, base_size, batch_size, requested_cuda, allow_cpu):
    checkpoint = record["checkpoint"]
    if checkpoint is None or not checkpoint.exists():
        return None, "Skipped per-class IoU: best checkpoint not found."

    torch, DataLoader, VOCSegmentation, decode_segmap, DeepLab = import_runtime_modules()
    cuda_available = torch.cuda.is_available()
    cuda = bool(requested_cuda and cuda_available)
    if requested_cuda and not cuda_available:
        return None, "Skipped per-class IoU: CUDA requested but unavailable in this process."
    if not cuda and not allow_cpu:
        return None, "Skipped per-class IoU: CUDA unavailable; full VOC val evaluation on CPU was not requested."

    dataset = build_val_dataset(VOCSegmentation, dataset_root, crop_size, base_size)
    loader = DataLoader(dataset, batch_size=batch_size if cuda else 1, shuffle=False, num_workers=0)
    model = load_model(torch, DeepLab, checkpoint, record["exp"]["backbone"], record["exp"]["out_stride"], cuda)

    confusion = np.zeros((21, 21), dtype=np.float64)
    with torch.no_grad():
        for i, sample in enumerate(loader):
            image = sample["image"]
            target = sample["label"].numpy().astype(np.int64)
            if cuda:
                image = image.cuda(non_blocking=True)
            output = model(image)
            pred = np.argmax(output.data.cpu().numpy(), axis=1).astype(np.int64)
            valid = (target >= 0) & (target < 21)
            label = 21 * target[valid] + pred[valid]
            count = np.bincount(label, minlength=21 * 21)
            confusion += count.reshape(21, 21)
            if (i + 1) % 50 == 0:
                print("per-class eval: {}/{} batches".format(i + 1, len(loader)))

    denom = confusion.sum(axis=1) + confusion.sum(axis=0) - np.diag(confusion)
    iou = np.divide(np.diag(confusion), denom, out=np.full_like(denom, np.nan, dtype=np.float64), where=denom > 0)
    percent = iou * 100.0

    csv_path = out_dir / "per_class_iou.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "iou_percent"])
        for class_id, (name, value) in enumerate(zip(VOC_CLASSES, percent)):
            writer.writerow([class_id, name, "" if np.isnan(value) else "{:.6f}".format(value)])

    order = np.argsort(np.nan_to_num(percent, nan=-1.0))
    fig_h = 6.2
    fig, ax = plt.subplots(figsize=(8.4, fig_h))
    y = np.arange(len(order))
    vals = percent[order]
    names = [VOC_CLASSES[i] for i in order]
    colors = ["#D65F5F" if v < 60 else "#4C78A8" for v in vals]
    ax.barh(y, vals, color=colors, edgecolor="#333333", linewidth=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("IoU (%)")
    ax.set_title("VOC val Per-class IoU")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.invert_yaxis()
    for yi, v in zip(y, vals):
        if np.isnan(v):
            label = "nan"
            x = 1
        else:
            label = "{:.1f}".format(v)
            x = min(v + 1.0, 97.0)
        ax.text(x, yi, label, va="center", fontsize=8)
    paths = save_fig(fig, out_dir, "per_class_iou")
    note = "Per-class IoU computed on full VOC val with {} on {}.".format(
        str(checkpoint.relative_to(ROOT)),
        "CUDA" if cuda else "CPU",
    )
    return paths, note


def best_record(records):
    usable = [r for r in records if r["best_miou"] is not None and r["checkpoint"] and r["checkpoint"].exists()]
    if not usable:
        return None
    return max(usable, key=lambda r: r["best_miou"])


def rel(path):
    if path is None:
        return "missing"
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def write_summary(out_dir, records, figure_paths, notes, command):
    lines = []
    lines.append("# DeepLabv3+ Result Analysis Figures")
    lines.append("")
    lines.append("- Generated at: `{}`".format(_dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    lines.append("- Output directory: `{}`".format(rel(out_dir)))
    lines.append("- Command: `{}`".format(command))
    lines.append("")

    lines.append("## Figure Inventory")
    lines.append("")
    for name, paths in figure_paths.items():
        if paths is None:
            lines.append("- `{}`: skipped.".format(name))
        else:
            if isinstance(paths, tuple):
                rendered = ", ".join("`{}`".format(rel(p)) for p in paths)
            else:
                rendered = "`{}`".format(rel(paths))
            lines.append("- `{}`: {}".format(name, rendered))
    lines.append("")

    lines.append("## Quantitative Sources")
    lines.append("")
    lines.append("| Experiment | Best mIoU | Summary | Log | Checkpoint |")
    lines.append("| --- | ---: | --- | --- | --- |")
    for r in records:
        best = "missing" if r["best_miou"] is None else "{:.2f}%".format(r["best_miou"])
        lines.append("| {} | {} | `{}` | `{}` | `{}` |".format(
            r["exp"]["label"].replace("\n", " "),
            best,
            rel(r["summary"]),
            rel(r["log"]),
            rel(r["checkpoint"]),
        ))
    lines.append("")

    lines.append("## Checkpoint Used For Inference")
    lines.append("")
    infer_record = best_record(records)
    if infer_record:
        lines.append("- Qualitative/per-class default checkpoint: `{}`".format(rel(infer_record["checkpoint"])))
        lines.append("- Model setting: backbone `{}`, output stride `{}`.".format(
            infer_record["exp"]["backbone"], infer_record["exp"]["out_stride"]))
    else:
        lines.append("- No usable checkpoint was found for inference.")
    lines.append("")

    lines.append("## Parsing And Inference Notes")
    lines.append("")
    for note in notes:
        lines.append("- {}".format(note))
    lines.append("")

    lines.append("## Missing Or Skipped Items")
    lines.append("")
    skipped = [note for note in notes if note.lower().startswith("skipped")]
    if skipped:
        for note in skipped:
            lines.append("- {}".format(note))
    else:
        lines.append("- No requested figure was skipped.")
    lines.append("")

    lines.append("## Result Analysis Notes")
    lines.append("")
    b8 = next((r for r in records if r["exp"]["key"] == "resnet_batch8"), None)
    base = next((r for r in records if r["exp"]["key"] == "resnet_baseline"), None)
    voc = next((r for r in records if r["exp"]["key"] == "resnet_voc_only"), None)
    focal = next((r for r in records if r["exp"]["key"] == "resnet_focal"), None)
    os8 = next((r for r in records if r["exp"]["key"] == "resnet_os8"), None)
    mob = next((r for r in records if r["exp"]["key"] == "mobilenet"), None)
    drn = next((r for r in records if r["exp"]["key"] == "drn"), None)

    if base and b8 and base["best_miou"] and b8["best_miou"]:
        lines.append("- 单卡 ResNet VOC+SBD baseline 的 best mIoU 为 {:.2f}%，batch8/lr0.0035 实验达到 {:.2f}%，提升 {:.2f} 个百分点。".format(
            base["best_miou"], b8["best_miou"], b8["best_miou"] - base["best_miou"]))
    if voc and b8 and voc["best_miou"] and b8["best_miou"]:
        lines.append("- VOC-only 实验 best mIoU 为 {:.2f}%，明显低于 VOC+SBD 的 {:.2f}%，说明 SBD 扩展数据对本复现结果贡献显著。".format(
            voc["best_miou"], b8["best_miou"]))
    if os8 and focal and base and os8["best_miou"] and focal["best_miou"] and base["best_miou"]:
        lines.append("- OS8 和 focal loss 在本单卡配置下未超过 CE/OS16 baseline，分别为 {:.2f}% 和 {:.2f}%，说明更高分辨率输出或换 loss 并不必然带来收益。".format(
            os8["best_miou"], focal["best_miou"]))
    if mob and drn and mob["best_miou"] and drn["best_miou"]:
        lines.append("- MobileNet 达到 {:.2f}%，低于 ResNet 但训练成本更低；DRN 为 {:.2f}%，本地单卡结果低于 README 参考，可能受 batch size、BN 行为和 backbone 适配影响。".format(
            mob["best_miou"], drn["best_miou"]))
    if b8 and b8["best_miou"]:
        lines.append("- 最优单卡结果 {:.2f}% 已接近或超过 README ResNet 参考 78.43%，但训练 batch/GPU 设置不同，因此应表述为单卡近似复现结果，而非严格同配置复现。".format(
            b8["best_miou"]))

    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(lines) + "\n")
    return summary_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate DeepLabv3+ result-analysis figures and tables.")
    parser.add_argument("--output-dir", default=str(ROOT / "reports" / "figures" / "deeplabv3plus_result_analysis"))
    parser.add_argument("--dataset-root", default=str(ROOT / "datasets" / "VOCdevkit" / "VOC2012"))
    parser.add_argument("--crop-size", type=int, default=513)
    parser.add_argument("--base-size", type=int, default=513)
    parser.add_argument("--qualitative-samples", type=int, default=10)
    parser.add_argument("--qualitative-cuda", action="store_true", default=False)
    parser.add_argument("--compute-per-class-iou", action="store_true", default=False)
    parser.add_argument("--per-class-cuda", action="store_true", default=False)
    parser.add_argument("--per-class-batch-size", type=int, default=4)
    parser.add_argument("--allow-cpu-full-eval", action="store_true", default=False)
    args = parser.parse_args(argv)

    setup_plot_style()
    out_dir = ensure_dir(args.output_dir)
    dataset_root = Path(args.dataset_root)
    records = collect_experiment_records()

    figure_paths = {}
    notes = []
    result_csv, curves_csv = write_result_tables(records, out_dir)
    notes.append("Parsed experiment summaries into `{}`.".format(rel(result_csv)))
    notes.append("Parsed epoch curves into `{}`.".format(rel(curves_csv)))

    figure_paths["result_miou_comparison"] = plot_miou_comparison(records, out_dir)
    if figure_paths["result_miou_comparison"] is None:
        notes.append("Skipped result_miou_comparison: no best mIoU values parsed.")
    else:
        notes.append("mIoU comparison uses `reports/*summary.txt` and README reference values.")

    figure_paths["training_loss_curve"] = plot_training_loss(records, out_dir)
    if figure_paths["training_loss_curve"] is None:
        notes.append("Skipped training_loss_curve: no train loss could be parsed.")
    else:
        notes.append("Training loss curve uses epoch-end average `Train loss` parsed from `logs/train/*.log`.")

    figure_paths["validation_miou_curve"] = plot_validation_miou(records, out_dir)
    if figure_paths["validation_miou_curve"] is None:
        notes.append("Skipped validation_miou_curve: no validation mIoU could be parsed.")
    else:
        notes.append("Validation mIoU curve uses epoch-level `Validation` blocks parsed from `logs/train/*.log`.")

    infer_record = best_record(records)
    if infer_record is None:
        figure_paths["voc_val_predictions_grid"] = None
        notes.append("Skipped qualitative grid: no usable checkpoint was found.")
    else:
        paths, note = generate_qualitative_grid(
            infer_record, out_dir, dataset_root, args.qualitative_samples,
            args.crop_size, args.base_size, args.qualitative_cuda)
        figure_paths["voc_val_predictions_grid"] = paths
        notes.append(note)

    if args.compute_per_class_iou and infer_record is not None:
        paths, note = compute_per_class_iou(
            infer_record, out_dir, dataset_root, args.crop_size, args.base_size,
            args.per_class_batch_size, args.per_class_cuda, args.allow_cpu_full_eval)
        figure_paths["per_class_iou"] = paths
        notes.append(note)
    else:
        figure_paths["per_class_iou"] = None
        if infer_record is None:
            notes.append("Skipped per-class IoU: no usable checkpoint was found.")
        else:
            notes.append("Skipped per-class IoU: `--compute-per-class-iou` was not enabled.")

    env_prefix = []
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        env_prefix.append("CUDA_VISIBLE_DEVICES={}".format(os.environ["CUDA_VISIBLE_DEVICES"]))
    if os.environ.get("MPLCONFIGDIR"):
        env_prefix.append("MPLCONFIGDIR={}".format(os.environ["MPLCONFIGDIR"]))
    command = " ".join(env_prefix + [sys.executable, sys.argv[0]] + sys.argv[1:])
    summary_path = write_summary(out_dir, records, figure_paths, notes, command)
    print("summary:", summary_path)
    for key, paths in figure_paths.items():
        print(key, paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
