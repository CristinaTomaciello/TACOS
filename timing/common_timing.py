"""Shared helpers for the inference-time scripts run on the cluster (Docker + SLURM)."""
import os
import re
from pathlib import Path

import torch

# Inside the container the project folder (~/project on the cluster) is mounted on /workspace
# and run_timing.sh passes TESI_BASE_DIR=/workspace. Same layout as tesi_colab on Drive.
BASE = Path(os.environ.get("TESI_BASE_DIR", "/workspace"))


def gpu_name():
    assert torch.cuda.is_available(), "No GPU visible inside the container"
    return torch.cuda.get_device_name(0)


def gpu_tag():
    return re.sub(r"[^A-Za-z0-9]+", "-", gpu_name()).strip("-")


def require(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    assert not missing, "Missing files/folders:\n  " + "\n  ".join(missing)
