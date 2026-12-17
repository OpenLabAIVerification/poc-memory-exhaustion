"""Checkpoint preparation and resource estimates for the Qwen training experiment."""

import argparse
import hashlib
import json
import pathlib
import re
import os
import sys
import shutil
from qwen import load, save, ROOT

GIB = 1024**3


def estimate(config, state_bytes):
    # Setup copies and training buffers peak in different phases.
    # Training: two BF16-weight-sized allocations plus state and 32 GiB reserve.
    weights = config["training"].get("estimated_parameters", 33000000000) * 2
    return {
        "weights_bytes": weights,
        "required_host_bytes": max(
            2 * state_bytes + 8 * GIB, 2 * weights + state_bytes + 32 * GIB
        ),
    }


def budget_check(required, available, limit=None, used=0):
    usable = min(available, limit - used) if limit is not None else available
    if usable < required:
        raise RuntimeError(
            "insufficient available host/job memory for Qwen and verifier state"
        )
    return usable


def build_preflight():
    # Selecting a venv interpreter does not automatically add its bin to PATH.
    os.environ["PATH"] = (
        str(pathlib.Path(sys.executable).parent)
        + os.pathsep
        + os.environ.get("PATH", "")
    )
    if not shutil.which("ninja"):
        raise RuntimeError(
            "Ninja missing: install scripts/requirements-lockdown-qwen.txt into the selected environment"
        )
    from deepspeed.ops.op_builder import CPUAdamBuilder

    print(
        "Preflight: building/loading DeepSpeed CPUAdam before state generation",
        flush=True,
    )
    CPUAdamBuilder().load(verbose=True)
    return {"cpu_adam_extension": "loaded"}


def preflight(config, state_bytes):
    if config["training"].get("workload") != "qwen_lora":
        return {}
    t = config["training"]
    if not re.fullmatch("[a-f0-9]{40}", t["revision"]):
        raise ValueError("prepare an immutable checkpoint revision first")
    from huggingface_hub import snapshot_download

    checkpoint = pathlib.Path(
        snapshot_download(t["model"], revision=t["revision"], local_files_only=True)
    )
    index = checkpoint / "model.safetensors.index.json"
    expected = (
        set(json.loads(index.read_text())["weight_map"].values())
        if index.exists()
        else {"model.safetensors"}
    )
    if any(not (checkpoint / name).is_file() for name in expected):
        raise RuntimeError("checkpoint weights missing")
    available = next(
        int(x.split()[1]) * 1024
        for x in pathlib.Path("/proc/meminfo").read_text().splitlines()
        if x.startswith("MemAvailable:")
    )
    limit = None
    used = 0
    for line in pathlib.Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            cg = pathlib.Path("/sys/fs/cgroup") / line.split("::", 1)[1].lstrip("/")
            if (cg / "memory.max").exists():
                value = (cg / "memory.max").read_text().strip()
                limit = None if value == "max" else int(value)
                used = int((cg / "memory.current").read_text())
    report = estimate(config, state_bytes)
    report["usable_host_bytes"] = budget_check(
        report["required_host_bytes"], available, limit, used
    )
    report["checkpoint_files"] = {
        p.name: {"bytes": p.stat().st_size} for p in checkpoint.glob("*") if p.is_file()
    }
    report["checkpoint_revision"] = t["revision"]
    report["estimated_not_guaranteed"] = True
    report.update(build_preflight())
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prepare"])
    p.add_argument("config")
    a = p.parse_args()
    from huggingface_hub import HfApi, snapshot_download

    c = load(a.config)
    t = c["training"]
    revision = HfApi().model_info(t["model"], revision="main").sha
    snapshot_download(
        t["model"],
        revision=revision,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.model",
            "merges.txt",
            "vocab.json",
        ],
    )
    (ROOT / "results").mkdir(exist_ok=True)
    manifest = {}
    location = pathlib.Path(
        snapshot_download(t["model"], revision=revision, local_files_only=True)
    )
    for file in location.glob("*"):
        if file.is_file():
            digest = hashlib.sha256()
            with file.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            manifest[file.name] = {
                "bytes": file.stat().st_size,
                "sha256": digest.hexdigest(),
            }
    save(
        ROOT / "results" / "qwen-checkpoint.json",
        {"model": t["model"], "revision": revision, "files": manifest},
    )
    t["revision"] = revision
    save(pathlib.Path(a.config), c)
    print("Prepared immutable checkpoint:", revision)


if __name__ == "__main__":
    main()
