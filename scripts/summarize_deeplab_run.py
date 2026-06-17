#!/usr/bin/env python
from __future__ import print_function

import argparse
import glob
import os
import re
import sys


METRIC_RE = re.compile(r"Acc:([^,]+), Acc_class:([^,]+), mIoU:([^,]+), fwIoU:\s*([^\s]+)")
EPOCH_RE = re.compile(r"\[Epoch:\s*(\d+),\s*numImages:\s*(\d+)\]")


def read_text(path):
    with open(path, "r", errors="replace") as handle:
        return handle.read()


def parse_log(path):
    text = read_text(path)
    lines = text.splitlines()
    entries = []
    current_epoch = None

    for line in lines:
        epoch_match = EPOCH_RE.search(line)
        if epoch_match:
            current_epoch = int(epoch_match.group(1))

        metric_match = METRIC_RE.search(line)
        if metric_match:
            entries.append({
                "log": path,
                "epoch": current_epoch,
                "acc": float(metric_match.group(1)),
                "acc_class": float(metric_match.group(2)),
                "miou": float(metric_match.group(3)),
                "fwiou": float(metric_match.group(4)),
            })
    return entries


def print_log_summary(log_glob):
    print("== Parsed Validation Metrics ==")
    logs = sorted(glob.glob(log_glob))
    if not logs:
        print("[MISSING] no logs matched {}".format(log_glob))
        return []

    all_entries = []
    for path in logs:
        entries = parse_log(path)
        if not entries:
            print("[WARN] no validation metrics found in {}".format(path))
            continue
        all_entries.extend(entries)
        for entry in entries:
            print(
                "{} epoch={} Acc={:.4f} Acc_class={:.4f} mIoU={:.4f} ({:.2f}%) fwIoU={:.4f}".format(
                    entry["log"],
                    entry["epoch"],
                    entry["acc"],
                    entry["acc_class"],
                    entry["miou"],
                    entry["miou"] * 100.0,
                    entry["fwiou"],
                )
            )
    return all_entries


def experiment_id(path):
    try:
        return int(os.path.basename(path).split("_")[-1])
    except ValueError:
        return -1


def file_size(path):
    if not os.path.exists(path):
        return "missing"
    return "{} bytes".format(os.path.getsize(path))


def print_run_summary(dataset, checkname):
    print("== Run Directory ==")
    run_dir = os.path.join("run", dataset, checkname)
    print("run_dir: {}".format(run_dir))
    if not os.path.isdir(run_dir):
        print("[MISSING] {}".format(run_dir))
        return

    model_best = os.path.join(run_dir, "model_best.pth.tar")
    print("model_best: {}".format(file_size(model_best)))

    experiments = sorted(glob.glob(os.path.join(run_dir, "experiment_*")), key=experiment_id)
    if not experiments:
        print("[MISSING] no experiment_* directories")
        return

    best_seen = None
    for exp_dir in experiments:
        checkpoint = os.path.join(exp_dir, "checkpoint.pth.tar")
        best_pred_path = os.path.join(exp_dir, "best_pred.txt")
        parameters = os.path.join(exp_dir, "parameters.txt")
        best_pred = "missing"
        if os.path.exists(best_pred_path):
            best_pred = read_text(best_pred_path).strip()
            try:
                best_seen = max(best_seen or 0.0, float(best_pred))
            except ValueError:
                pass

        print("{}: checkpoint={}, best_pred={}, parameters={}".format(
            exp_dir,
            file_size(checkpoint),
            best_pred,
            "present" if os.path.exists(parameters) else "missing",
        ))

    if best_seen is not None:
        print("best_mIoU: {:.4f} ({:.2f}%)".format(best_seen, best_seen * 100.0))


def main():
    parser = argparse.ArgumentParser(description="Summarize DeepLabv3+ training logs and run directories.")
    parser.add_argument("--dataset", default="pascal")
    parser.add_argument("--checkname", default="deeplab-resnet-smoke")
    parser.add_argument("--log-glob", default="logs/smoke/*.log")
    args = parser.parse_args()

    print_log_summary(args.log_glob)
    print_run_summary(args.dataset, args.checkname)
    return 0


if __name__ == "__main__":
    sys.exit(main())
