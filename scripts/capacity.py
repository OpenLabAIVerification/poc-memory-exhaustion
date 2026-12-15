"""Near-capacity experiment and Slurm submission. No bandwidth claim."""

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from qwen import ROOT, save, load


def sources():
    paths = [
        p
        for directory in ["src", "cuda", "scripts", "configs"]
        for p in (ROOT / directory).glob("*")
        if p.is_file()
    ]
    paths += [ROOT / "Cargo.toml", ROOT / "Cargo.lock"]
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }


def sizing(free, remaining):
    size = (free - remaining - 96) // (1024**2) * 1024**2
    if size <= 0:
        raise ValueError("insufficient HBM")
    return size


def experiment_points(manifest, sizes):
    """Fixed-state runs use one frozen size; others sweep remaining HBM."""
    if manifest.get("fixed_state"):
        return [("fixed", max(sizes))]
    return list(zip(manifest["remaining_gib"], sizes))


def resource_flags(smoke, walltime=None, memory=None):
    return [
        "--gpus=1",
        "--cpus-per-task=" + ("2" if smoke else "8"),
        "--mem=" + (memory or ("16G" if smoke else "256G")),
        "--time=" + (walltime or ("01:00:00" if smoke else "12:00:00")),
    ]


def execute(folder):
    from lockdown import run, TrainingCapacityError

    manifest = load(folder / "submission.json")
    if sources() != manifest["sources"]:
        raise RuntimeError("source changed after submission")
    subprocess.run(["cargo", "build", "--release"], check=True)
    subprocess.run(["bash", "scripts/build_cuda.sh"], check=True)
    info = subprocess.check_output(["target/h100-worker", "--inspect"], text=True)
    if "H100" not in info:
        raise RuntimeError("capacity experiment requires H100")
    (folder / "device.txt").write_text(info)
    free = int(re.search(r"free_bytes=(\d+)", info)[1])
    total = int(re.search(r"total_bytes=(\d+)", info)[1])
    fixed = manifest.get("fixed_state", False)
    if fixed:
        sizes = [manifest["config"]["state_bytes"]]
    else:
        sizes = [sizing(free, g * 1024**3) for g in manifest["remaining_gib"]]
    sizes = [min(size, 1024**2) for size in sizes] if manifest.get("smoke") else sizes
    maximum = max(sizes)
    if fixed and free < maximum:
        raise RuntimeError("fixed state does not fit free HBM")
    if shutil.disk_usage("/dev/shm").free < maximum + 1024**3:
        raise RuntimeError("RAM-backed filesystem too small; no disk fallback")
    available = next(
        int(l.split()[1]) * 1024
        for l in pathlib.Path("/proc/meminfo").read_text().splitlines()
        if l.startswith("MemAvailable:")
    )
    if available < 2 * maximum + 8 * 1024**3:
        raise RuntimeError("insufficient host RAM")
    # Check the job cgroup where available; capture only numerical limits.
    for line in pathlib.Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            cg = pathlib.Path("/sys/fs/cgroup") / line.split("::", 1)[1].lstrip("/")
            if (cg / "memory.max").exists():
                limit = (cg / "memory.max").read_text().strip()
                used = int((cg / "memory.current").read_text())
                if limit != "max" and int(limit) - used < 2 * maximum + 8 * 1024**3:
                    raise RuntimeError("Slurm cgroup host-memory limit too small")
    config = manifest["config"]
    reports = []
    from qwen_lockdown import preflight

    save(folder / "preflight.json", preflight(config, maximum))

    def terminate(signum, frame):
        raise KeyboardInterrupt("batch termination requested")

    signal.signal(signal.SIGTERM, terminate)
    with tempfile.TemporaryDirectory(
        prefix="lockdown-capacity-", dir="/dev/shm"
    ) as tmp:
        state = pathlib.Path(tmp) / "state.bin"
        with (folder / "setup.txt").open("w") as log:
            subprocess.run(
                [
                    "target/release/memory-poc",
                    "gpu-setup",
                    str(maximum // 32),
                    config["setup_seed"],
                    str(state),
                ],
                stdout=log,
                check=True,
            )
        for remaining, size in experiment_points(manifest, sizes):
            c = dict(
                config,
                state_bytes=size,
                state_file=str(state),
                capacity_mode=True,
                worker_reserve_bytes=0,
            )
            cfg = folder / (
                "fixed-state.json" if fixed else f"leave-{remaining}g.json"
            )
            save(cfg, c)
            try:
                result = run(str(cfg), paced=True)
                summary = load(result / "summary.json")
                offloads = config.get("offload_bytes")
                if offloads is None and config.get("offloaded_bytes"):
                    offloads = [config["offloaded_bytes"]]
                reports.append(
                    {
                        "remaining_target_gib": remaining,
                        "state_bytes": size,
                        "state_fraction_total": size / total,
                        "fixed_state": fixed,
                        "offload_candidates": offloads,
                        "selected_offload_bytes": summary.get("offload_bytes"),
                        "smoke": manifest.get("smoke", False),
                        "qwen_smoke": manifest.get("qwen_smoke", False),
                        "diagnostic": manifest.get("qwen_smoke", False)
                        or bool(config.get("diagnostic")),
                        "status": summary["pacing_result"],
                        "deadline_ns": summary["deadline_ns"],
                        "slowdown_range": summary.get("slowdown_range"),
                        "slowdown_sample_size": summary.get("slowdown_sample_size"),
                        "result_directory": str(result.relative_to(ROOT)),
                        "runs": summary["runs"],
                    }
                )
            except TrainingCapacityError:
                reports.append(
                    {
                        "remaining_target_gib": remaining,
                        "state_bytes": size,
                        "fixed_state": fixed,
                        "status": "training capacity-infeasible",
                        "claim": "Only this fixed training configuration failed allocation",
                    }
                )
            except Exception as e:
                reports.append(
                    {
                        "remaining_target_gib": remaining,
                        "state_bytes": size,
                        "fixed_state": fixed,
                        "status": "failed",
                        "error": type(e).__name__,
                        "message": str(e),
                    }
                )
            save(
                folder / "capacity-summary.json",
                {"status": "provisional", "points": reports},
            )
    save(folder / "capacity-summary.json", {"status": "complete", "points": reports})
    print("Results:", folder, flush=True)


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["submit", "execute", "status", "summary"])
    p.add_argument("value", nargs="?")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--mem")
    p.add_argument("--qwen-smoke", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--partition")
    p.add_argument("--nodelist")
    p.add_argument("--time")
    p.add_argument("--config", default="configs/lockdown.json")
    p.add_argument("--remaining-gib", type=int, nargs="+", default=[8, 4, 2])
    p.add_argument("--fixed-state", action="store_true")
    p.add_argument("--reservation")
    a = p.parse_args()
    if a.command == "submit":
        if a.profile and not a.qwen_smoke:
            raise ValueError(
                "--profile requires --qwen-smoke; profiling is diagnostic only"
            )
        if a.smoke and a.qwen_smoke:
            raise ValueError("choose either synthetic or Qwen smoke")
        if a.fixed_state and (a.smoke or a.qwen_smoke):
            raise ValueError("--fixed-state is not a smoke mode")
        folder = ROOT / "results" / ("capacity-" + uuid.uuid4().hex[:12])
        folder.mkdir(parents=True)
        config = load(
            ROOT / ("configs/lockdown-pace-smoke.json" if a.smoke else a.config)
        )
        if a.fixed_state:
            if "fixed_deadline_ns" not in config:
                raise ValueError("fixed-state experiment requires a frozen deadline")
            if not config.get("state_bytes"):
                raise ValueError("fixed-state experiment requires a state size")
        if a.qwen_smoke:
            if config["training"].get("workload") != "qwen_lora":
                raise ValueError("--qwen-smoke requires the Qwen config")
            config.update(
                calibration_sessions=1,
                calibration_rounds=20,
                calibration_warmups=2,
                idle_holdout_rounds=10,
                seeds=[0],
                search_steps=1,
            )
            config["training"].update(warmup_steps=1, steps=2, search_microbatches=[1])
            config["pacing"]["pause_ms"] = [0]
            config["diagnostic"] = True
            config["training"]["profile_steps"] = 1 if a.profile else 0
        save(
            folder / "submission.json",
            {
                "sources": sources(),
                "config": config,
                "remaining_gib": a.remaining_gib,
                "smoke": a.smoke,
                "qwen_smoke": a.qwen_smoke,
                "profile": a.profile,
                "fixed_state": a.fixed_state,
                "reservation": a.reservation,
            },
        )
        cmd = (
            ["sbatch", "--parsable"]
            + resource_flags(
                a.smoke,
                a.time,
                a.mem
                or (
                    "300G"
                    if config["training"].get("workload") == "qwen_lora"
                    else None
                ),
            )
            + ["--chdir=" + str(ROOT), "--output=" + str(folder / "job.log")]
        )
        if a.partition:
            cmd += ["--partition=" + a.partition]
        if a.nodelist:
            cmd += ["--nodelist=" + a.nodelist]
        if a.reservation:
            cmd += ["--reservation=" + a.reservation]
        cmd += ["scripts/lockdown_batch.sh", str(ROOT), str(folder)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("Slurm submission failed: " + result.stderr)
        job = result.stdout.strip().split(";")[0]
        if not job.isdigit():
            raise RuntimeError("unexpected Slurm job ID")
        save(folder / "job.json", {"job_id": job})
        print("Submitted job:", job, "Results:", folder)
    elif a.command == "execute":
        folder = pathlib.Path(a.value)
        try:
            execute(folder)
        except BaseException as e:
            try:
                save(
                    folder / "failure.json",
                    {
                        "status": "incomplete",
                        "error": type(e).__name__,
                        "message": str(e),
                    },
                )
            except OSError:
                print("Could not write failure record", file=sys.stderr)
            raise
    elif a.command == "status":
        if not a.value.isdigit():
            raise ValueError("numeric job ID required")
        subprocess.run(
            ["squeue", "-j", a.value, "-o", "%.18i %.12T %.12M %.12l"], check=True
        )
        subprocess.run(
            ["sacct", "-j", a.value, "--format=JobID,State,Elapsed,ExitCode"],
            check=True,
        )
    else:
        folder = pathlib.Path(a.value)
        print(
            json.dumps(
                load(folder / "capacity-summary.json")
                if (folder / "capacity-summary.json").exists()
                else {"status": "incomplete"},
                indent=2,
            )
        )
        if (folder / "failure.json").exists():
            print(json.dumps(load(folder / "failure.json"), indent=2))


if __name__ == "__main__":
    main()
