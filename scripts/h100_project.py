"""Profile launcher and summaries; standard library only."""

import argparse
import collections
import datetime
import json
import os
import pathlib
import shutil
import subprocess
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parent.parent


def summarize(directory):
    directory = pathlib.Path(directory)
    config = json.loads((directory / "config.json").read_text())
    rows = (
        json.loads((directory / "rounds.json").read_text())
        if (directory / "rounds.json").exists()
        else []
    )
    print(
        f"Results: {directory}\nState: {config['state_bytes']} bytes; deadline: {config['deadline_ms']} ms (exploratory)"
    )
    groups = collections.defaultdict(list)
    for row in rows:
        if not row["warmup"]:
            groups[row["policy"]].append(row)
    complete = not (directory / "failure.txt").exists()
    for policy in config["policies"]:
        rs = groups[policy]
        n = len(rs)
        complete &= n == config["measured_rounds"] and all(r["correct"] for r in rs)
        times = [r["elapsed_ns"] / 1e6 for r in rs]
        interval = (
            f"{min(times):.3f}–{max(times):.3f} ms" if times else "no measured rounds"
        )
        print(
            f"{policy}: n={n}, time={interval}, correct={sum(bool(r['correct']) for r in rs)}/{n}, accepted={sum(bool(r['accepted']) for r in rs)}/{n}"
        )
    print("Status: " + ("complete" if complete else "INCOMPLETE"))
    if (directory / "failure.txt").exists():
        print((directory / "failure.txt").read_text())
    return complete


def launch(profile):
    c = json.loads((ROOT / "configs" / f"h100-{profile}.json").read_text())
    for tool in ["cargo", "python3"]:
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} is not on PATH")
    env = os.environ.copy()
    if not shutil.which("nvcc"):
        fallback = pathlib.Path("/usr/local/cuda/bin/nvcc")
        if not fallback.exists():
            raise RuntimeError("CUDA compiler missing: add its bin directory to PATH")
        env["PATH"] = str(fallback.parent) + os.pathsep + env["PATH"]
    # Inspect before allocating/generating a large state.
    subprocess.run(["cargo", "build", "--release"], cwd=ROOT, check=True)
    subprocess.run(["bash", "scripts/build_cuda.sh"], cwd=ROOT, env=env, check=True)
    subprocess.run(["target/h100-worker", "--inspect"], cwd=ROOT, check=True)
    name = (
        datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    run = ROOT / "results" / f"h100-{profile}-{name}"
    run.mkdir(parents=True)
    print(f"Results: {run}", flush=True)
    c.update(state=str(run / "state.bin"), results=str(run / "rounds"))
    (run / "config.json").write_text(json.dumps(c, indent=2))
    setup = [
        str(ROOT / "target/release/memory-poc"),
        "gpu-setup",
        str(c["state_bytes"] // 32),
        c["setup_seed"],
        c["state"],
    ]
    (run / "setup-command.json").write_text(json.dumps(setup))
    code = 1
    try:
        with (
            (run / "setup.stdout").open("w") as out,
            (run / "setup.stderr").open("w") as err,
        ):
            subprocess.run(setup, cwd=ROOT, stdout=out, stderr=err, check=True)
        code = subprocess.run(
            [sys.executable, "scripts/h100.py", str(run / "config.json")], cwd=ROOT
        ).returncode
    except Exception as e:
        (run / "failure.txt").write_text(str(e))
    finally:
        (run / "exit.json").write_text(json.dumps({"exit": code}))
        directory = run / "rounds" if (run / "rounds" / "config.json").exists() else run
        if directory == run / "rounds" and code:
            (directory / "failure.txt").write_text(
                (directory / "failure.txt").read_text()
                if (directory / "failure.txt").exists()
                else f"runner exited {code}"
            )
        summarize(directory)
        print(f"Results: {run}")
    return code


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "summary"])
    p.add_argument("value")
    a = p.parse_args()
    if a.command == "run":
        if a.value not in ["1m", "64m", "1g", "10g"]:
            p.error("profile must be 1m, 64m, 1g or 10g")
        return launch(a.value)
    d = pathlib.Path(a.value)
    if (d / "rounds" / "config.json").exists():
        d = d / "rounds"
    return 0 if summarize(d) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
