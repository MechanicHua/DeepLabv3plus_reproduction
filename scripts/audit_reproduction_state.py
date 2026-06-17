#!/usr/bin/env python
from __future__ import print_function

import argparse
import glob
import hashlib
import os
import subprocess
import sys


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NAMED_ENV_PY = os.path.expanduser("~/.conda/envs/deeplab_py36/bin/python")
TORCH19_ENV_PY = os.path.expanduser("~/.conda/envs/deeplab_torch19/bin/python")
PREFIX_ENV_PY = os.path.join(ROOT_DIR, "env", "deeplab_py36", "bin", "python")
REQUESTED_CONDA_ENV = os.environ.get("CONDA_ENV", "deeplab_torch19")
REQUESTED_ENV_CANDIDATES = [
    os.path.expanduser("~/.conda/envs/{}/bin/python".format(REQUESTED_CONDA_ENV)),
    "/public/apps/anaconda3/envs/{}/bin/python".format(REQUESTED_CONDA_ENV),
]
ENV_PY = os.environ.get("ENV_PY")
if ENV_PY is None:
    ENV_PY = next((path for path in REQUESTED_ENV_CANDIDATES if os.path.exists(path)), None)
if ENV_PY is None:
    if os.path.exists(TORCH19_ENV_PY):
        ENV_PY = TORCH19_ENV_PY
    else:
        ENV_PY = NAMED_ENV_PY if os.path.exists(NAMED_ENV_PY) else PREFIX_ENV_PY
VOC_MD5 = "6cd6e144f989b92b3379bac3b3de84fd"
SBD_MD5 = "82b4d87ceb2ed10f6038a1cba92111cb"
DRN_WEIGHT_SIZE = 143493874


def exists(path):
    return os.path.exists(os.path.join(ROOT_DIR, path))


def is_dir(path):
    return os.path.isdir(os.path.join(ROOT_DIR, path))


def sha256_prefix(path, length=8):
    full_path = os.path.join(ROOT_DIR, path)
    h = hashlib.sha256()
    with open(full_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def md5sum(path):
    full_path = os.path.join(ROOT_DIR, path)
    h = hashlib.md5()
    with open(full_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    with open(os.path.join(ROOT_DIR, path), "r", errors="replace") as handle:
        return handle.read()


def status_line(status, item, evidence):
    return "| `{}` | {} | {} |".format(status, item, evidence)


def run_cmd(command):
    try:
        proc = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=ROOT_DIR,
            universal_newlines=True,
        )
        stdout, stderr = proc.communicate(timeout=20)
        return proc.returncode, stdout.strip(), stderr.strip()
    except Exception as exc:
        return 999, "", repr(exc)


def run_env_python(args):
    python = ENV_PY if os.path.exists(ENV_PY) else sys.executable
    return run_cmd([python] + args)


def parse_key_values(text):
    result = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key.strip()] = value.strip()
    return result


def log_contains(path, markers):
    try:
        with open(path, "r", errors="replace") as handle:
            text = handle.read()
        return any(marker in text for marker in markers)
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="Audit DeepLabv3+ reproduction state.")
    parser.add_argument("--output", default=None, help="optional markdown output path")
    args = parser.parse_args()

    lines = []
    add = lines.append

    add("# DeepLabv3+ Reproduction State Audit")
    add("")
    add("Root: `{}`".format(ROOT_DIR))
    add("")
    add("This audit distinguishes real VOC/SBD reproduction evidence from synthetic fixture checks.")
    add("")

    rows = []

    required_source = [
        "README.md",
        "train.py",
        "mypath.py",
        "train_voc.sh",
        "train_coco.sh",
        "dataloaders",
        "modeling",
        "utils",
    ]
    missing_source = [path for path in required_source if not exists(path)]
    rows.append(status_line(
        "DONE" if not missing_source else "MISSING",
        "Project source tree present",
        "missing: {}".format(", ".join(missing_source)) if missing_source else "required files/directories exist",
    ))

    rows.append(status_line(
        "DONE" if exists("deeplabv3plus_reproduction_log.md") else "MISSING",
        "Reproduction log",
        "`deeplabv3plus_reproduction_log.md`" if exists("deeplabv3plus_reproduction_log.md") else "not found",
    ))
    train_text = read("train.py") if exists("train.py") else ""
    compatibility_markers = ["--use-sbd", "--max-train-iters", "--max-val-iters", "--pretrained", "map_location='cpu'"]
    missing_markers = [marker for marker in compatibility_markers if marker not in train_text]
    rows.append(status_line(
        "DONE" if not missing_markers else "MISSING",
        "Minimal compatibility/smoke args in train.py",
        "markers present" if not missing_markers else "missing markers: {}".format(", ".join(missing_markers)),
    ))

    py_path = os.path.relpath(ENV_PY, ROOT_DIR) if ENV_PY.startswith(ROOT_DIR) else ENV_PY
    rows.append(status_line(
        "DONE" if os.path.exists(ENV_PY) else "MISSING",
        "Selected Python environment",
        "`{}`".format(py_path) if os.path.exists(ENV_PY) else "env missing",
    ))

    smoke_logs_for_gpu_evidence = glob.glob(os.path.join(ROOT_DIR, "logs", "smoke", "*.log"))
    gpu_smoke_evidence = any(
        log_contains(path, ["cuda=True", "Validation:"])
        for path in smoke_logs_for_gpu_evidence
    )

    rc, stdout, stderr = run_env_python([
        "-c",
        "import torch; print('torch_version={}'.format(torch.__version__)); "
        "print('cuda_available={}'.format(torch.cuda.is_available())); "
        "print('cuda_devices={}'.format(torch.cuda.device_count()))",
    ])
    torch_info = parse_key_values(stdout)
    if rc == 0:
        torch_version = torch_info.get("torch_version", "unknown")
        cuda_available = torch_info.get("cuda_available") == "True"
        cuda_devices = int(torch_info.get("cuda_devices", "0"))
        supported_torch = (
            torch_version == "0.4.1"
            or torch_version.startswith("1.9.1")
        )
        rows.append(status_line(
            "DONE" if supported_torch else "WARN",
            "PyTorch version",
            "`{}`".format(torch_version),
        ))
        cuda_status = "READY" if cuda_available else ("SANDBOX_LIMITED" if gpu_smoke_evidence else "BLOCKED")
        rows.append(status_line(
            cuda_status,
            "CUDA availability in direct check",
            "cuda_available={}, cuda_devices={}".format(cuda_available, cuda_devices),
        ))
    else:
        rows.append(status_line("MISSING", "PyTorch import", "rc={}, stderr={}".format(rc, stderr[:120])))
        cuda_available = False

    py36_snapshot_done = exists("environment_deeplab_py36.yml") and exists("requirements_deeplab_py36.txt")
    torch19_snapshot_done = exists("environment_deeplab_torch19.yml") and exists("requirements_deeplab_torch19.txt")
    rows.append(status_line(
        "DONE" if py36_snapshot_done and torch19_snapshot_done else "PENDING",
        "Environment snapshots",
        "py36={}, torch19={}".format(py36_snapshot_done, torch19_snapshot_done),
    ))

    rows.append(status_line(
        "DONE" if exists("logs/local_asset_search.log") else "PENDING",
        "Local asset search log",
        "`logs/local_asset_search.log` exists={}".format(exists("logs/local_asset_search.log")),
    ))

    rc, stdout, stderr = run_env_python(["train.py", "--help"])
    help_ok = rc == 0 and "--max-train-iters" in stdout and "--pretrained" in stdout
    rows.append(status_line(
        "DONE" if help_ok else "FAIL",
        "train.py --help",
        "smoke/pretrained args visible" if help_ok else "rc={}, stderr={}".format(rc, stderr[:120]),
    ))

    voc_paths = [
        "datasets/VOCdevkit/VOC2012/JPEGImages",
        "datasets/VOCdevkit/VOC2012/SegmentationClass",
        "datasets/VOCdevkit/VOC2012/ImageSets/Segmentation/train.txt",
        "datasets/VOCdevkit/VOC2012/ImageSets/Segmentation/val.txt",
    ]
    missing_voc = [path for path in voc_paths if not exists(path)]
    rows.append(status_line(
        "READY" if not missing_voc else "BLOCKED",
        "VOC2012 layout",
        "all required paths present" if not missing_voc else "missing {} path(s)".format(len(missing_voc)),
    ))

    sbd_paths = [
        "datasets/benchmark_RELEASE/dataset/img",
        "datasets/benchmark_RELEASE/dataset/cls",
        "datasets/benchmark_RELEASE/dataset/train.txt",
        "datasets/benchmark_RELEASE/dataset/val.txt",
    ]
    missing_sbd = [path for path in sbd_paths if not exists(path)]
    rows.append(status_line(
        "READY" if not missing_sbd else "BLOCKED",
        "SBD layout",
        "all required paths present" if not missing_sbd else "missing {} path(s)".format(len(missing_sbd)),
    ))

    voc_archive = "datasets/archives/VOCtrainval_11-May-2012.tar"
    if exists(voc_archive):
        voc_md5 = md5sum(voc_archive)
        rows.append(status_line(
            "READY" if voc_md5 == VOC_MD5 else "FAIL",
            "VOC2012 archive MD5",
            voc_md5,
        ))
    else:
        rows.append(status_line("PENDING", "VOC2012 archive", "`{}` missing".format(voc_archive)))

    sbd_archive = "datasets/archives/benchmark.tgz"
    if exists(sbd_archive):
        sbd_md5 = md5sum(sbd_archive)
        rows.append(status_line(
            "READY" if sbd_md5 == SBD_MD5 else "FAIL",
            "SBD archive MD5",
            sbd_md5,
        ))
    else:
        rows.append(status_line("PENDING", "SBD archive", "`{}` missing".format(sbd_archive)))

    resnet_weight = "pretrained/torch_home/models/resnet101-5d3b4d8f.pth"
    if exists(resnet_weight):
        prefix = sha256_prefix(resnet_weight)
        rows.append(status_line(
            "READY" if prefix == "5d3b4d8f" else "FAIL",
            "ResNet101 ImageNet weight",
            "sha256 prefix {}".format(prefix),
        ))
    else:
        rows.append(status_line("PENDING", "ResNet101 ImageNet weight", "`{}` missing".format(resnet_weight)))

    drn_weight = "pretrained/torch_home/hub/checkpoints/drn_d_54-0e0534ff.pth"
    drn_parts_dir = os.path.join(ROOT_DIR, "pretrained/torch_home/hub/checkpoints/drn_d_54-0e0534ff.pth.parts")
    drn_weight_ready = False
    if exists(drn_weight):
        drn_weight_size = os.path.getsize(os.path.join(ROOT_DIR, drn_weight))
        drn_weight_ready = drn_weight_size == DRN_WEIGHT_SIZE
        rows.append(status_line(
            "READY" if drn_weight_ready else "INCOMPLETE",
            "DRN-D-54 ImageNet weight",
            "size {} / {} bytes".format(drn_weight_size, DRN_WEIGHT_SIZE),
        ))
    elif os.path.isdir(drn_parts_dir):
        part_sizes = []
        for part_path in glob.glob(os.path.join(drn_parts_dir, "part_*")):
            part_sizes.append(os.path.getsize(part_path))
        rows.append(status_line(
            "DOWNLOADING" if part_sizes else "PENDING",
            "DRN-D-54 ImageNet weight",
            "{} part file(s), {} bytes downloaded".format(len(part_sizes), sum(part_sizes)),
        ))
    else:
        rows.append(status_line("PENDING", "DRN-D-54 ImageNet weight", "`{}` missing".format(drn_weight)))

    fixture_log = "logs/fixture_smoke/fixture_voc_sbd_smoke.log"
    fixture_model_best = "run/fixture_pascal/deeplab-resnet-fixture-smoke/model_best.pth.tar"
    rows.append(status_line(
        "DONE" if exists(fixture_log) and exists(fixture_model_best) else "MISSING",
        "Synthetic fixture smoke",
        "log and fixture model_best present" if exists(fixture_log) and exists(fixture_model_best) else "fixture evidence incomplete",
    ))

    fixture_visual = "reports/figures/fixture_prediction_panel.png"
    rows.append(status_line(
        "DONE" if exists("scripts/visualize_voc_prediction.py") and exists(fixture_visual) else "PENDING",
        "Prediction/GT visualization",
        "`{}` exists={}".format(fixture_visual, exists(fixture_visual)),
    ))

    real_visuals = glob.glob(os.path.join(ROOT_DIR, "reports", "figures", "voc_val_predictions", "voc_val_*.png"))
    rows.append(status_line(
        "DONE" if real_visuals else "PENDING",
        "Real VOC val visualizations",
        "{} panel file(s)".format(len(real_visuals)),
    ))

    drn_visuals = glob.glob(os.path.join(ROOT_DIR, "reports", "figures", "voc_val_predictions_drn", "voc_val_*.png"))
    rows.append(status_line(
        "DONE" if drn_visuals else "PENDING",
        "DRN VOC val visualizations",
        "{} panel file(s)".format(len(drn_visuals)),
    ))

    real_smoke_logs = glob.glob(os.path.join(ROOT_DIR, "logs", "smoke", "*.log"))
    real_smoke_log_count = len(real_smoke_logs)
    real_smoke_valid_logs = []
    for log_path in real_smoke_logs:
        try:
            with open(log_path, "r", errors="replace") as handle:
                if "Validation:" in handle.read():
                    real_smoke_valid_logs.append(log_path)
        except Exception:
            pass
    real_smoke_best_candidates = glob.glob(os.path.join(ROOT_DIR, "run", "pascal", "deeplab-resnet-smoke*", "model_best.pth.tar"))
    real_smoke_done = bool(real_smoke_valid_logs)
    rows.append(status_line(
        "DONE" if real_smoke_done else "PENDING",
        "Real VOC/SBD smoke test",
        "{} log(s), {} validation log(s), {} model_best file(s); smoke checkpoints may be cleaned after logging".format(
            real_smoke_log_count,
            len(real_smoke_valid_logs),
            len(real_smoke_best_candidates),
        ),
    ))

    formal_best_candidates = []
    formal_best_candidates.extend(glob.glob(os.path.join(ROOT_DIR, "run", "pascal", "deeplab-resnet", "model_best.pth.tar")))
    formal_best_candidates.extend(glob.glob(os.path.join(ROOT_DIR, "run", "pascal", "deeplab-resnet-voc-sbd*", "model_best.pth.tar")))
    formal_best_candidates = [
        path for path in formal_best_candidates
        if "smoke" not in path
    ]
    formal_logs = glob.glob(os.path.join(ROOT_DIR, "logs", "train", "deeplab-resnet-voc-sbd*.log"))
    formal_validation_logs = []
    formal_completed_logs = []
    for log_path in formal_logs:
        try:
            with open(log_path, "r", errors="replace") as handle:
                text = handle.read()
                if "Validation:" in text:
                    formal_validation_logs.append(log_path)
                if "[Epoch: 49" in text and "mIoU:" in text:
                    formal_completed_logs.append(log_path)
        except Exception:
            pass
    formal_completed = bool(formal_completed_logs and formal_best_candidates)
    rows.append(status_line(
        "DONE" if formal_completed else ("CHECKPOINTED" if formal_best_candidates else ("RUNNING" if formal_logs else "PENDING")),
        "Formal VOC/SBD runs",
        "{} train log(s), {} validation log(s), {} completed log(s), {} model_best file(s)".format(
            len(formal_logs),
            len(formal_validation_logs),
            len(formal_completed_logs),
            len(formal_best_candidates),
        ),
    ))

    voc_only_best_candidates = glob.glob(os.path.join(ROOT_DIR, "run", "pascal", "deeplab-resnet-voc-only*", "model_best.pth.tar"))
    voc_only_logs = glob.glob(os.path.join(ROOT_DIR, "logs", "train", "deeplab-resnet-voc-only*.log"))
    voc_only_validation_logs = []
    voc_only_completed_logs = []
    for log_path in voc_only_logs:
        try:
            with open(log_path, "r", errors="replace") as handle:
                text = handle.read()
                if "Validation:" in text:
                    voc_only_validation_logs.append(log_path)
                if "[Epoch: 49" in text and "mIoU:" in text:
                    voc_only_completed_logs.append(log_path)
        except Exception:
            pass
    voc_only_completed = bool(voc_only_completed_logs and voc_only_best_candidates)
    rows.append(status_line(
        "DONE" if voc_only_completed else ("CHECKPOINTED" if voc_only_best_candidates else ("RUNNING" if voc_only_logs else "PENDING")),
        "VOC-only dataset ablation",
        "{} train log(s), {} validation log(s), {} completed log(s), {} model_best file(s)".format(
            len(voc_only_logs),
            len(voc_only_validation_logs),
            len(voc_only_completed_logs),
            len(voc_only_best_candidates),
        ),
    ))

    os8_smoke_logs = glob.glob(os.path.join(ROOT_DIR, "logs", "smoke", "deeplab-resnet-voc-sbd-os8*.log"))
    os8_smoke_valid_logs = []
    for log_path in os8_smoke_logs:
        try:
            with open(log_path, "r", errors="replace") as handle:
                if "Validation:" in handle.read():
                    os8_smoke_valid_logs.append(log_path)
        except Exception:
            pass
    os8_logs = glob.glob(os.path.join(ROOT_DIR, "logs", "train", "deeplab-resnet-voc-sbd-os8*.log"))
    os8_best_candidates = [
        path for path in glob.glob(os.path.join(ROOT_DIR, "run", "pascal", "deeplab-resnet-voc-sbd-os8*", "model_best.pth.tar"))
        if "smoke" not in path
    ]
    os8_completed_logs = []
    os8_validation_logs = []
    for log_path in os8_logs:
        try:
            with open(log_path, "r", errors="replace") as handle:
                text = handle.read()
                if "Validation:" in text:
                    os8_validation_logs.append(log_path)
                if "[Epoch: 49" in text and "mIoU:" in text:
                    os8_completed_logs.append(log_path)
        except Exception:
            pass
    os8_completed = bool(os8_completed_logs and os8_best_candidates)
    rows.append(status_line(
        "DONE" if os8_completed else ("CHECKPOINTED" if os8_best_candidates else ("RUNNING" if os8_logs else ("SMOKE_DONE" if os8_smoke_valid_logs else "PENDING"))),
        "OS8 output stride ablation",
        "{} smoke validation log(s), {} train log(s), {} validation log(s), {} completed log(s), {} model_best file(s)".format(
            len(os8_smoke_valid_logs),
            len(os8_logs),
            len(os8_validation_logs),
            len(os8_completed_logs),
            len(os8_best_candidates),
        ),
    ))

    focal_smoke_logs = glob.glob(os.path.join(ROOT_DIR, "logs", "smoke", "deeplab-resnet-voc-sbd-focal*.log"))
    focal_smoke_valid_logs = []
    for log_path in focal_smoke_logs:
        try:
            with open(log_path, "r", errors="replace") as handle:
                if "Validation:" in handle.read():
                    focal_smoke_valid_logs.append(log_path)
        except Exception:
            pass
    focal_logs = glob.glob(os.path.join(ROOT_DIR, "logs", "train", "deeplab-resnet-voc-sbd-focal*.log"))
    focal_best_candidates = [
        path for path in glob.glob(os.path.join(ROOT_DIR, "run", "pascal", "deeplab-resnet-voc-sbd-focal*", "model_best.pth.tar"))
        if "smoke" not in path
    ]
    focal_completed_logs = []
    focal_validation_logs = []
    for log_path in focal_logs:
        try:
            with open(log_path, "r", errors="replace") as handle:
                text = handle.read()
                if "Validation:" in text:
                    focal_validation_logs.append(log_path)
                if "[Epoch: 49" in text and "mIoU:" in text:
                    focal_completed_logs.append(log_path)
        except Exception:
            pass
    focal_completed = bool(focal_completed_logs and focal_best_candidates)
    rows.append(status_line(
        "DONE" if focal_completed else ("CHECKPOINTED" if focal_best_candidates else ("RUNNING" if focal_logs else ("SMOKE_DONE" if focal_smoke_valid_logs else "PENDING"))),
        "Focal loss ablation",
        "{} smoke validation log(s), {} train log(s), {} validation log(s), {} completed log(s), {} model_best file(s)".format(
            len(focal_smoke_valid_logs),
            len(focal_logs),
            len(focal_validation_logs),
            len(focal_completed_logs),
            len(focal_best_candidates),
        ),
    ))

    mobilenet_smoke_logs = glob.glob(os.path.join(ROOT_DIR, "logs", "smoke", "deeplab-mobilenet-voc-sbd*.log"))
    mobilenet_smoke_valid_logs = []
    for log_path in mobilenet_smoke_logs:
        try:
            with open(log_path, "r", errors="replace") as handle:
                if "Validation:" in handle.read():
                    mobilenet_smoke_valid_logs.append(log_path)
        except Exception:
            pass
    mobilenet_logs = glob.glob(os.path.join(ROOT_DIR, "logs", "train", "deeplab-mobilenet-voc-sbd*.log"))
    mobilenet_best_candidates = [
        path for path in glob.glob(os.path.join(ROOT_DIR, "run", "pascal", "deeplab-mobilenet-voc-sbd*", "model_best.pth.tar"))
        if "smoke" not in path
    ]
    mobilenet_completed_logs = []
    mobilenet_validation_logs = []
    for log_path in mobilenet_logs:
        try:
            with open(log_path, "r", errors="replace") as handle:
                text = handle.read()
                if "Validation:" in text:
                    mobilenet_validation_logs.append(log_path)
                if "[Epoch: 49" in text and "mIoU:" in text:
                    mobilenet_completed_logs.append(log_path)
        except Exception:
            pass
    mobilenet_completed = bool(mobilenet_completed_logs and mobilenet_best_candidates)
    rows.append(status_line(
        "DONE" if mobilenet_completed else ("CHECKPOINTED" if mobilenet_best_candidates else ("RUNNING" if mobilenet_logs else ("SMOKE_DONE" if mobilenet_smoke_valid_logs else "PENDING"))),
        "MobileNet backbone ablation",
        "{} smoke validation log(s), {} train log(s), {} validation log(s), {} completed log(s), {} model_best file(s)".format(
            len(mobilenet_smoke_valid_logs),
            len(mobilenet_logs),
            len(mobilenet_validation_logs),
            len(mobilenet_completed_logs),
            len(mobilenet_best_candidates),
        ),
    ))

    drn_smoke_logs = glob.glob(os.path.join(ROOT_DIR, "logs", "smoke", "deeplab-drn-voc-sbd*.log"))
    drn_smoke_valid_logs = []
    drn_nopretrain_valid_logs = []
    drn_pretrained_valid_logs = []
    for log_path in drn_smoke_logs:
        try:
            with open(log_path, "r", errors="replace") as handle:
                text = handle.read()
                if "Validation:" in text:
                    drn_smoke_valid_logs.append(log_path)
                    if "nopretrain" in os.path.basename(log_path):
                        drn_nopretrain_valid_logs.append(log_path)
                    else:
                        drn_pretrained_valid_logs.append(log_path)
        except Exception:
            pass
    drn_logs = glob.glob(os.path.join(ROOT_DIR, "logs", "train", "deeplab-drn-voc-sbd*.log"))
    drn_best_candidates = [
        path for path in glob.glob(os.path.join(ROOT_DIR, "run", "pascal", "deeplab-drn-voc-sbd*", "model_best.pth.tar"))
        if "smoke" not in path
    ]
    drn_nopretrain_smoke_best = glob.glob(os.path.join(ROOT_DIR, "run", "pascal", "deeplab-drn-voc-sbd*b2-smoke-nopretrain", "model_best.pth.tar"))
    drn_completed_logs = []
    drn_validation_logs = []
    for log_path in drn_logs:
        try:
            with open(log_path, "r", errors="replace") as handle:
                text = handle.read()
                if "Validation:" in text:
                    drn_validation_logs.append(log_path)
                if "[Epoch: 49" in text and "mIoU:" in text:
                    drn_completed_logs.append(log_path)
        except Exception:
            pass
    drn_completed = bool(drn_completed_logs and drn_best_candidates)
    if drn_completed:
        drn_status = "DONE"
    elif drn_best_candidates:
        drn_status = "CHECKPOINTED"
    elif drn_logs:
        drn_status = "RUNNING"
    elif drn_pretrained_valid_logs:
        drn_status = "PRETRAINED_SMOKE_DONE"
    elif drn_nopretrain_valid_logs and drn_nopretrain_smoke_best:
        drn_status = "STRUCTURE_SMOKE_DONE"
    elif not drn_weight_ready:
        drn_status = "PRETRAINED_WEIGHT_PENDING"
    else:
        drn_status = "PENDING"
    rows.append(status_line(
        drn_status,
        "DRN backbone ablation",
        "{} smoke validation log(s), {} no-pretrain smoke log(s), {} pretrained smoke log(s), {} train log(s), {} completed log(s), {} formal model_best file(s)".format(
            len(drn_smoke_valid_logs),
            len(drn_nopretrain_valid_logs),
            len(drn_pretrained_valid_logs),
            len(drn_logs),
            len(drn_completed_logs),
            len(drn_best_candidates),
        ),
    ))

    xception_smoke_logs = glob.glob(os.path.join(ROOT_DIR, "logs", "smoke", "deeplab-xception-voc-sbd*.log"))
    xception_smoke_valid_logs = []
    xception_nopretrain_valid_logs = []
    xception_pretrained_valid_logs = []
    for log_path in xception_smoke_logs:
        try:
            with open(log_path, "r", errors="replace") as handle:
                text = handle.read()
                if "Validation:" in text:
                    xception_smoke_valid_logs.append(log_path)
                    if "nopretrain" in os.path.basename(log_path):
                        xception_nopretrain_valid_logs.append(log_path)
                    else:
                        xception_pretrained_valid_logs.append(log_path)
        except Exception:
            pass
    xception_logs = glob.glob(os.path.join(ROOT_DIR, "logs", "train", "deeplab-xception-voc-sbd*.log"))
    xception_best_candidates = [
        path for path in glob.glob(os.path.join(ROOT_DIR, "run", "pascal", "deeplab-xception-voc-sbd*", "model_best.pth.tar"))
        if "smoke" not in path
    ]
    xception_nopretrain_smoke_best = glob.glob(os.path.join(ROOT_DIR, "run", "pascal", "deeplab-xception-voc-sbd*b2-smoke-nopretrain", "model_best.pth.tar"))
    xception_completed_logs = []
    xception_validation_logs = []
    for log_path in xception_logs:
        try:
            with open(log_path, "r", errors="replace") as handle:
                text = handle.read()
                if "Validation:" in text:
                    xception_validation_logs.append(log_path)
                if "[Epoch: 49" in text and "mIoU:" in text:
                    xception_completed_logs.append(log_path)
        except Exception:
            pass
    xception_completed = bool(xception_completed_logs and xception_best_candidates)
    if xception_completed:
        xception_status = "DONE"
    elif xception_best_candidates:
        xception_status = "CHECKPOINTED"
    elif xception_logs:
        xception_status = "RUNNING"
    elif xception_pretrained_valid_logs:
        xception_status = "PRETRAINED_SMOKE_DONE"
    elif xception_nopretrain_valid_logs and xception_nopretrain_smoke_best:
        xception_status = "STRUCTURE_SMOKE_DONE"
    else:
        xception_status = "PENDING"
    rows.append(status_line(
        xception_status,
        "Xception backbone smoke",
        "{} smoke validation log(s), {} no-pretrain smoke log(s), {} pretrained smoke log(s), {} train log(s), {} completed log(s), {} formal model_best file(s)".format(
            len(xception_smoke_valid_logs),
            len(xception_nopretrain_valid_logs),
            len(xception_pretrained_valid_logs),
            len(xception_logs),
            len(xception_completed_logs),
            len(xception_best_candidates),
        ),
    ))

    add("## Checklist")
    add("")
    add("| Status | Item | Evidence |")
    add("|---|---|---|")
    lines.extend(rows)
    add("")

    add("## Current Blocking Items")
    add("")
    if missing_voc or missing_sbd:
        add("- VOC2012/SBD data must be placed or prepared before real smoke test.")
    if not exists(resnet_weight):
        add("- ResNet101 ImageNet weight must be downloaded/cached or `--pretrained False` must be used only for non-comparable checks.")
    if not drn_weight_ready:
        add("- DRN-D-54 ImageNet weight is not complete; pretrained DRN smoke/formal ablation is pending.")
    if xception_nopretrain_valid_logs and not xception_pretrained_valid_logs:
        add("- Xception no-pretrain smoke is complete, but the original pretrained URL currently fails; do not compare this smoke with official/reference metrics.")
    if not cuda_available and not (gpu_smoke_evidence or formal_best_candidates or voc_only_best_candidates):
        add("- PyTorch CUDA is unavailable in the selected execution context; real GPU smoke/formal training has not started.")
    add("")
    add("## Completion Verdict")
    add("")
    if formal_completed:
        add("`BASELINE_COMPLETE`: formal VOC/SBD baseline has completed epoch 49 and produced `model_best.pth.tar`; compare with README with setting caveats.")
    elif formal_best_candidates:
        add("`IN_PROGRESS`: formal VOC/SBD baseline has produced at least one `model_best.pth.tar`; training may still be running, so compare against README only after the intended schedule completes.")
    elif real_smoke_done and formal_logs:
        add("`IN_PROGRESS`: real VOC/SBD smoke test is done and formal VOC/SBD baseline has been launched, but no formal best checkpoint has been detected yet.")
    elif real_smoke_done:
        add("`INCOMPLETE`: real VOC/SBD smoke test is done and assets are ready, but the formal VOC/SBD baseline is still pending or running.")
    else:
        add("`INCOMPLETE`: the reproducible workflow, scripts, environment, and synthetic fixture checks are in place, but real VOC/SBD smoke test and formal VOC/SBD baseline are still pending external readiness.")
    add("")

    output = "\n".join(lines)
    print(output)

    if args.output:
        out_path = args.output
        if not os.path.isabs(out_path):
            out_path = os.path.join(ROOT_DIR, out_path)
        out_dir = os.path.dirname(out_path)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir)
        with open(out_path, "w") as handle:
            handle.write(output + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
