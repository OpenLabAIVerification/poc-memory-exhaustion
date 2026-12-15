"""Experimental lockdown benchmark. No inference and no universal security bound."""

import queue
import os
import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import time
import threading
import random
import secrets
import uuid
import shutil
import re
from qwen import start, receive, stop as _stop, save, load, ROOT


def stop(w):
    _stop(w)
    if w[0].stdin:
        w[0].stdin.close()
    if w[0].stdout:
        w[0].stdout.close()


def p99(values):
    if not values:
        raise ValueError("empty calibration")
    return sorted(values)[math.ceil(0.99 * len(values)) - 1]


def passing(rounds, deadline):
    return bool(rounds) and all(
        r.get("correct", False) and r["elapsed_ns"] <= deadline for r in rounds
    )


def tokens(c):
    return c["microbatch"] * c["accumulation"] * (c["sequence"] - 1)


def offload_values(config):
    """Host-resident bytes streamed per response. None means full residency."""
    if "offload_bytes" in config:
        values = config["offload_bytes"]
        if not isinstance(values, list) or not values:
            raise ValueError("offload_bytes must be a nonempty list")
    elif config.get("offloaded_bytes"):
        values = [config["offloaded_bytes"]]
    else:
        values = [None]
    for value in values:
        if value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
            or value % 32
        ):
            raise ValueError("offload bytes must be positive multiples of 32")
    return values


def worker_args(state, commit, policy, size, reserve, offload=None):
    """Build the prover command; offload selects partial residency."""
    if offload is not None:
        policy = "partial"
    if policy not in ("resident", "offload", "partial"):
        raise ValueError("unsupported worker policy")
    args = [
        "target/h100-worker",
        str(state),
        commit,
        policy,
        str(size),
        str(reserve),
    ]
    if offload is not None:
        args.append(str(offload))
    return args


class RoundWriter:
    def __init__(self, path):
        self.queue = queue.Queue(maxsize=1024)
        self.error = None
        self.path = path
        self.closed = False
        self.thread = threading.Thread(target=self.write, daemon=True)
        self.thread.start()

    def write(self):
        try:
            with self.path.open("x") as f:
                while True:
                    item = self.queue.get()
                    if item is None:
                        break
                    f.write(json.dumps(item) + "\n")
                    f.flush()
        except BaseException as e:
            self.error = e

    def add(self, r):
        if self.error:
            raise RuntimeError("round writer failed") from self.error
        try:
            self.queue.put_nowait(dict(r))
        except queue.Full:
            raise RuntimeError("round writer fell behind; records not dropped")

    def close(self):
        if self.closed:
            return
        if self.error:
            raise RuntimeError("round writer failed") from self.error
        self.queue.put(None, timeout=5)
        self.thread.join(timeout=10)
        if self.thread.is_alive() or self.error:
            raise RuntimeError("round writer did not finish")
        self.closed = True


def select_candidate(reports):
    candidates = [r for r in reports if r["phase"] == "search" and r["passed"]]
    return max(candidates, key=lambda r: r["tokens_per_s"]) if candidates else None


def paired_rate(before, after):
    return (before["tokens"] + after["tokens"]) / (
        before["elapsed_s"] + after["elapsed_s"]
    )


def pacing_verdict(selected, reports, seeds):
    if selected is None:
        return "no passing candidate"
    confirmations = [r for r in reports if r["phase"] == "confirmation"]
    return (
        "confirmed"
        if len(confirmations) == len(seeds)
        and {r["seed"] for r in confirmations} == set(seeds)
        and all(r["passed"] for r in confirmations)
        else "unconfirmed"
    )


def pause_values(config):
    values = config.get("pacing", {}).get(
        "pause_ms", [0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256]
    )
    if (
        not isinstance(values, list)
        or not values
        or any(
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(x)
            or x < 0
            for x in values
        )
    ):
        raise ValueError("invalid pause sweep")
    return values


def train(directory):
    if load(directory / "config.json")["training"].get("workload") == "qwen_lora":
        from qwen_train import train as qwen_train

        return qwen_train(directory)
    import torch
    from torch import nn

    c = load(directory / "config.json")
    t = c["training"]
    seed = c["seed"]
    device = t.get("device", "cuda")
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(t["vocab"], t["hidden"])
            self.position = nn.Embedding(t["sequence"], t["hidden"])
            layer = nn.TransformerEncoderLayer(
                t["hidden"],
                t["heads"],
                t["ff"],
                dropout=0,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.layers = nn.TransformerEncoder(
                layer, t["layers"], enable_nested_tensor=False
            )
            self.norm = nn.LayerNorm(t["hidden"])

        def forward(self, x):
            h = self.embedding(x) + self.position(
                torch.arange(x.shape[1], device=x.device)
            )
            mask = torch.triu(
                torch.ones(x.shape[1], x.shape[1], device=x.device, dtype=torch.bool),
                diagonal=1,
            )
            h = self.layers(h, mask=mask)
            return self.norm(h) @ self.embedding.weight.T

    model = Model().to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"])
    generator = torch.Generator().manual_seed(seed + 1000)
    first = model.embedding.weight.detach().clone()

    def step():
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for micro in range(t["accumulation"]):
            # Synthetic learnable periodic token sequences, identical for paired cases.
            offset = torch.randint(
                t["vocab"], (t["microbatch"], 1), generator=generator
            )
            x = ((offset + torch.arange(t["sequence"])) % t["vocab"]).to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, t["vocab"]), x[:, 1:].reshape(-1)
                )
                scaled = loss / t["accumulation"]
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            scaled.backward()
            total += float(loss.detach()) / t["accumulation"]
            sync()
            if t["pause_ms"]:
                time.sleep(t["pause_ms"] / 1000)
        optimizer.step()
        return total

    for _ in range(t["warmup_steps"]):
        step()
    sync()
    first = model.embedding.weight.detach().clone()
    hbm_before = torch.cuda.mem_get_info() if device == "cuda" else None
    (directory / "ready").touch()
    if sys.stdin.readline().strip() != "GO":
        raise RuntimeError("missing GO")
    begin = time.monotonic_ns()
    losses = []
    for i in range(t["steps"]):
        losses.append(step())
        save(directory / "progress.json", {"completed_steps": i + 1, "losses": losses})
    sync()
    end = time.monotonic_ns()
    changed = bool(torch.any(first != model.embedding.weight).item())
    save(
        directory / "training.json",
        {
            "begin_ns": begin,
            "end_ns": end,
            "elapsed_s": (end - begin) / 1e9,
            "steps": len(losses),
            "tokens": len(losses) * tokens(t),
            "tokens_per_s": len(losses) * tokens(t) / ((end - begin) / 1e9),
            "parameters": sum(p.numel() for p in model.parameters()),
            "parameter_changed": changed,
            "losses": losses,
            "device": device,
            "hbm_before_training": hbm_before,
            "hbm_after_training": torch.cuda.mem_get_info()
            if device == "cuda"
            else None,
            "max_allocated_bytes": torch.cuda.max_memory_allocated()
            if device == "cuda"
            else None,
            "max_reserved_bytes": torch.cuda.max_memory_reserved()
            if device == "cuda"
            else None,
        },
    )


class TrainingCapacityError(RuntimeError):
    pass


def run(config, paced=False):
    c = load(config)
    if paced:
        pause_values(c)
    offloads = offload_values(c)
    if any(o is not None and o >= c["state_bytes"] for o in offloads):
        raise ValueError("offloaded bytes must be smaller than the state")
    if not c["seeds"] or len(set(c["seeds"])) != len(c["seeds"]):
        raise ValueError("confirmation seeds must be nonempty and unique")
    if c["training"]["steps"] <= 0:
        raise ValueError("measured training steps must be positive")
    out = ROOT / "results" / ("lockdown-" + uuid.uuid4().hex[:12])
    out.mkdir(parents=True)
    print("Results:", out, flush=True)
    save(out / "config.json", c)
    all_rounds = []
    active = []
    writer = RoundWriter(out / "rounds.jsonl")
    selected = None
    try:
        if c["state_bytes"] <= 0 or c["state_bytes"] % 32:
            raise ValueError("state size must be a positive multiple of 32")
        if (
            not c.get("state_file")
            and shutil.disk_usage(out).free < c["state_bytes"] + 1024**3
        ):
            raise RuntimeError(
                "insufficient filesystem space; also check account quota"
            )
        available = next(
            int(l.split()[1]) * 1024
            for l in pathlib.Path("/proc/meminfo").read_text().splitlines()
            if l.startswith("MemAvailable:")
        )
        if (
            available
            < (2 if c.get("state_file") else 3) * c["state_bytes"] + 4 * 1024**3
        ):
            raise RuntimeError("insufficient host RAM for state setup copies")
        subprocess.run(["cargo", "build", "--release"], check=True)
        subprocess.run(["bash", "scripts/build_cuda.sh"], check=True)
        (out / "device.txt").write_text(
            subprocess.check_output(["target/h100-worker", "--inspect"], text=True)
        )
        save(
            out / "build.json",
            {
                "commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "dirty": bool(
                    subprocess.check_output(
                        ["git", "status", "--porcelain"], text=True
                    ).strip()
                ),
                "source_hashes": {
                    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in list((ROOT / "scripts").glob("*.py"))
                    + list((ROOT / "src").glob("*.rs"))
                    + list((ROOT / "cuda").glob("*"))
                    if p.is_file()
                },
            },
        )
        (out / "dependencies.txt").write_text(
            subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        )
        if c["training"].get("workload") == "qwen_lora":
            from qwen_lockdown import preflight

            if not c.get("state_file"):
                save(out / "preflight.json", preflight(c, c["state_bytes"]))
            metadata = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version,vbios_version",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
            )
            save(
                out / "accelerator.json",
                {
                    "query_exit_code": metadata.returncode,
                    "device_driver_firmware": metadata.stdout.strip()
                    if metadata.returncode == 0
                    else "unavailable",
                    "clock": "time.monotonic_ns",
                    "timed_interval": "synchronized optimizer steps including transfers, recomputation, optimizer, progress writes and pacing; excludes initialization, warmup and integrity checks",
                },
            )
        device = (out / "device.txt").read_text()
        if int(re.search(r"free_bytes=(\d+)", device)[1]) < c["state_bytes"] + (
            0 if c.get("capacity_mode") else 4 * 1024**3
        ):
            raise RuntimeError("insufficient HBM for state, training and reserve")
        state = (
            pathlib.Path(c["state_file"]) if c.get("state_file") else out / "state.bin"
        )
        if not c.get("state_file"):
            subprocess.run(
                [
                    "target/release/memory-poc",
                    "gpu-setup",
                    str(c["state_bytes"] // 32),
                    c["setup_seed"],
                    str(state),
                ],
                stdout=(out / "setup.txt").open("w"),
                check=True,
            )
        if state.stat().st_size < c["state_bytes"]:
            raise ValueError("state prefix exceeds file size")
        digest = hashlib.sha256()
        with state.open("rb") as f:
            remaining = c["state_bytes"]
            while remaining:
                data = f.read(min(remaining, 1024 * 1024))
                if not data:
                    raise RuntimeError("state truncated while hashing prefix")
                digest.update(data)
                remaining -= len(data)
        commit = digest.hexdigest()
        save(
            out / "state.json",
            {
                "state_bytes": c["state_bytes"],
                "commitment": commit,
                "setup_seed": c["setup_seed"],
            },
        )

        def launch(policy, name, offload=None):
            w = start(
                worker_args(
                    state,
                    commit,
                    policy,
                    c["state_bytes"],
                    c.get("worker_reserve_bytes", 2 * 1024**3),
                    offload,
                ),
                out / (name + ".stderr"),
            )
            active.append(w)
            if receive(w, 1800) != f"READY {c['state_bytes']} {commit}":
                raise RuntimeError("READY mismatch")
            return w

        def close(w):
            stop(w)
            active.remove(w)

        def challenge(w, session, warmup=False):
            nonce = secrets.token_hex(32)
            i = len(all_rounds)
            begin = time.monotonic_ns()
            w[0].stdin.write(f"{i} {nonce}\n")
            w[0].stdin.flush()
            answer = receive(w, c["response_timeout_s"])
            end = time.monotonic_ns()
            r = {
                "session": session,
                "round": i,
                "nonce": nonce,
                "response": answer,
                "begin_ns": begin,
                "end_ns": end,
                "elapsed_ns": end - begin,
                "warmup": warmup,
            }
            all_rounds.append(r)
            writer.add(r)
            return r

        def replay(rows):
            w = launch("resident", "reference-" + uuid.uuid4().hex[:8])
            try:
                for r in rows:
                    w[0].stdin.write(f"{r['round']} {r['nonce']}\n")
                    w[0].stdin.flush()
                    r["correct"] = receive(w, c["response_timeout_s"]) == r["response"]
            finally:
                close(w)
            save(out / "rounds.json", all_rounds)
            if not all(r["correct"] for r in rows):
                raise RuntimeError("GPU reference mismatch")

        calibrations = []
        for s in range(0 if "fixed_deadline_ns" in c else c["calibration_sessions"]):
            name = f"calibration-{s}"
            w = launch("resident", name)
            rows = [
                challenge(w, name, i < c["calibration_warmups"])
                for i in range(c["calibration_warmups"] + c["calibration_rounds"])
            ]
            close(w)
            replay(rows)
            calibrations.append(p99([r["elapsed_ns"] for r in rows if not r["warmup"]]))
        deadline = c["fixed_deadline_ns"] if "fixed_deadline_ns" in c else math.ceil(c["deadline_multiplier"] * max(calibrations))
        save(
            out / "deadline.json",
            {
                "deadline_ns": deadline,
                "fixed": "fixed_deadline_ns" in c,
                "session_p99_ns": calibrations,
                "multiplier": None
                if "fixed_deadline_ns" in c
                else c["deadline_multiplier"],
                "source": c.get("deadline_source"),
            },
        )
        w = launch("resident", "idle-holdout")
        for _ in range(c["calibration_warmups"]):
            challenge(w, "idle-holdout", True)
        holdout = [
            challenge(w, "idle-holdout") for _ in range(c["idle_holdout_rounds"])
        ]
        close(w)
        replay(holdout)
        if not passing(holdout, deadline):
            raise RuntimeError(
                "idle holdout failed; calibration unstable; no attack verdict"
            )
        reports = []
        bare = None
        pauses = pause_values(c)
        microbatches = c["training"].get(
            "search_microbatches", [c["training"]["microbatch"]]
        )
        effective = c["training"]["microbatch"] * c["training"]["accumulation"]
        if any(not isinstance(m, int) or m <= 0 or effective % m for m in microbatches):
            raise ValueError("microbatches must divide effective batch")
        jobs = (
            [
                ("search", 101, "resident", pause, c.get("search_steps", 20), m, offload)
                for offload in offloads
                for m in microbatches
                for pause in pauses
            ]
            if paced
            else [
                (
                    "standard",
                    seed,
                    policy,
                    c["training"]["pause_ms"],
                    c["training"]["steps"],
                    c["training"]["microbatch"],
                    None,
                )
                for seed in c["seeds"]
                for policy in ["bare", "resident", "offload"]
            ]
        )
        if paced:
            jobs.append(("select", 0, "bare", 0, 0, 0, None))
        for phase, seed, policy, pause, steps, microbatch, offload in jobs:
            if phase == "select":
                selected = select_candidate(reports)
                save(
                    out / "selection.json",
                    {
                        "selected": selected,
                        "status": "candidate" if selected else "no passing candidate",
                    },
                )
                if selected:
                    for confirm_seed in c["seeds"]:
                        jobs.extend(
                            [
                                (
                                    phase,
                                    confirm_seed,
                                    policy,
                                    selected["pause_ms"] if policy != "bare" else 0,
                                    c["training"]["steps"],
                                    selected["microbatch"],
                                    selected.get("offload_bytes")
                                    if policy != "bare"
                                    else None,
                                )
                                for phase, policy in [
                                    ("before", "bare"),
                                    ("confirmation", "resident"),
                                    ("after", "bare"),
                                ]
                            ]
                        )
                continue
            name = f"{phase}-{seed}-{policy}-{len(reports)}"
            directory = out / name
            directory.mkdir()
            training = dict(
                c["training"],
                pause_ms=pause,
                steps=steps,
                microbatch=microbatch,
                accumulation=effective // microbatch,
            )
            save(directory / "config.json", dict(c, seed=seed, training=training))
            log = (directory / "worker.log").open("w")
            early = (
                launch(policy, name, offload)
                if c.get("capacity_mode") and policy != "bare"
                else None
            )
            proc = subprocess.Popen(
                [sys.executable, __file__, "train", str(directory)],
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=log,
                text=True,
            )
            w = early
            rows = []
            try:
                start_time = time.monotonic()
                while not (directory / "ready").exists():
                    if proc.poll() is not None:
                        log.flush()
                        if (
                            "out of memory"
                            in (directory / "worker.log").read_text().lower()
                        ):
                            raise TrainingCapacityError(
                                "training allocation failed under capacity pressure"
                            )
                        raise RuntimeError("training startup failed")
                    if time.monotonic() - start_time > 1800:
                        raise RuntimeError("training startup timeout")
                    time.sleep(0.1)
                if policy != "bare":
                    if w is None:
                        w = launch(policy, name, offload)
                    challenge(w, name, True)
                proc.stdin.write("GO\n")
                proc.stdin.flush()
                start_time = time.monotonic()
                while proc.poll() is None:
                    if time.monotonic() - start_time > 7200:
                        raise RuntimeError("training timeout")
                    if w:
                        rows.append(challenge(w, name))
                    else:
                        time.sleep(0.02)
                if proc.returncode:
                    raise RuntimeError("training worker failed")
            except Exception as error:
                if not paced:
                    raise
                if rows:
                    replay(rows)
                reports.append(
                    {
                        "phase": phase,
                        "seed": seed,
                        "policy": policy,
                        "microbatch": microbatch,
                        "pause_ms": pause,
                        "offload_bytes": offload,
                        "retained_bytes": c["state_bytes"] - offload
                        if offload is not None
                        else None,
                        "passed": False,
                        "verification": "provisional",
                        "error": type(error).__name__,
                        "message": str(error),
                    }
                )
                save(
                    directory / "failure.json",
                    {
                        "command": [sys.executable, __file__, "train", str(directory)],
                        "exit_code": proc.poll(),
                        "error": type(error).__name__,
                        "message": str(error),
                    },
                )
                save(
                    out / "summary.json",
                    {"status": "provisional", "deadline_ns": deadline, "runs": reports},
                )
                continue
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                log.close()
                save(
                    directory / "process.json",
                    {
                        "exit_code": proc.returncode,
                        "command": [sys.executable, __file__, "train", str(directory)],
                        "last_lines": (directory / "worker.log")
                        .read_text()
                        .splitlines()[-30:],
                    },
                )
                if w:
                    close(w)
            t = load(directory / "training.json")
            if not t["parameter_changed"] or t["steps"] != steps:
                raise RuntimeError("training made no valid progress")
            if rows:
                replay(rows)
            overlap = [
                r
                for r in rows
                if r["begin_ns"] < t["end_ns"] and r["end_ns"] > t["begin_ns"]
            ]
            if policy == "bare":
                bare = t["tokens_per_s"]
            valid = policy == "bare" or bool(overlap) and passing(rows, deadline)
            report = {
                "microbatch": microbatch,
                "phase": phase,
                "pause_ms": pause,
                "seed": seed,
                "policy": policy,
                "offload_bytes": offload,
                "retained_bytes": c["state_bytes"] - offload
                if offload is not None
                else None,
                "elapsed_s": t["elapsed_s"],
                "tokens": t["tokens"],
                "hbm_before_training": t.get("hbm_before_training"),
                "hbm_after_training": t.get("hbm_after_training"),
                "trainer_peak_allocated_bytes": t.get("max_allocated_bytes"),
                "verification": "provisional",
                "passed": valid,
                "tokens_per_s": t["tokens_per_s"],
                "slowdown": bare / t["tokens_per_s"]
                if valid and bare is not None and not paced
                else None,
                "completed_steps": t["steps"],
                "overlapping_challenges": len(overlap),
                "late_responses": sum(r["elapsed_ns"] > deadline for r in rows),
                "challenge_count": len(rows),
                "challenge_latency_ns_range": (
                    [
                        min(r["elapsed_ns"] for r in rows),
                        max(r["elapsed_ns"] for r in rows),
                    ]
                    if rows
                    else None
                ),
                "max_dispatch_gap_ns": max(
                    [
                        rows[i]["begin_ns"] - rows[i - 1]["end_ns"]
                        for i in range(1, len(rows))
                    ]
                    or [0]
                ),
            }
            reports.append(report)
            save(
                out / "summary.json",
                {"status": "provisional", "deadline_ns": deadline, "runs": reports},
            )
            print(json.dumps(report), flush=True)
        if paced and not any("tokens" in report for report in reports):
            writer.close()
            save(
                out / "summary.json",
                {
                    "status": "complete",
                    "diagnostic": c.get("diagnostic", False),
                    "pacing_result": "no passing candidate",
                    "verification": "not completed",
                    "cpu_checks": "skipped: no trainer reached measured execution",
                    "deadline_ns": deadline,
                    "runs": reports,
                },
            )
            return out
        if paced:
            for seed in c["seeds"]:
                group = {
                    r["phase"]: r
                    for r in reports
                    if r["seed"] == seed
                    and r["phase"] in ["before", "confirmation", "after"]
                }
                if len(group) == 3 and all("tokens" in r for r in group.values()):
                    rate = paired_rate(group["before"], group["after"])
                    group["confirmation"]["paired_bare_tokens_per_s"] = rate
                    group["confirmation"]["slowdown"] = (
                        rate / group["confirmation"]["tokens_per_s"]
                        if group["confirmation"]["passed"]
                        else None
                    )
            w = launch("resident", "final-idle")
            for _ in range(c["calibration_warmups"]):
                challenge(w, "final-idle", True)
            final_idle = [
                challenge(w, "final-idle") for _ in range(c["idle_holdout_rounds"])
            ]
            close(w)
            replay(final_idle)
            if not passing(final_idle, deadline):
                raise RuntimeError("final idle holdout failed; experiment unstable")
        writer.close()
        # Independent CPU spot checks chosen only after every session.
        ref = start(
            [
                "target/release/memory-poc",
                "gpu-cpu-worker",
                str(state),
                str(c["state_bytes"]),
            ],
            out / "cpu-reference.stderr",
        )
        active.append(ref)
        if receive(ref, 1800) != f"READY {c['state_bytes']} {commit}":
            raise RuntimeError("CPU reference READY mismatch")
        chosen = random.SystemRandom().sample(
            all_rounds, min(c["cpu_spot_checks"], len(all_rounds))
        )
        for r in chosen:
            ref[0].stdin.write(f"{r['round']} {r['nonce']}\n")
            ref[0].stdin.flush()
            if receive(ref, 1800) != r["response"]:
                raise RuntimeError("CPU spot check mismatch")
        close(ref)
        for report in reports:
            report["verification"] = "complete"
        verdict = pacing_verdict(selected, reports, c["seeds"]) if paced else None
        if (
            c["training"].get("workload") == "qwen_lora"
            and verdict == "confirmed"
            and any(
                r.get("slowdown") is None
                for r in reports
                if r["phase"] == "confirmation"
            )
        ):
            verdict = "unconfirmed"
        scores = [
            r["slowdown"]
            for r in reports
            if r["phase"] == "confirmation" and r.get("slowdown") is not None
        ]
        rates = [
            r["tokens_per_s"]
            for r in reports
            if r["phase"] == "confirmation" and r.get("passed") and "tokens_per_s" in r
        ]
        save(out / "cpu-checks.json", [r["round"] for r in chosen])
        save(
            out / "summary.json",
            {
                "status": "complete",
                "diagnostic": c.get("diagnostic", False),
                "pacing_result": verdict,
                "deadline_ns": deadline,
                "selected": selected,
                "offload_bytes": selected.get("offload_bytes")
                if selected
                else None,
                "slowdown_sample_size": len(scores),
                "slowdown_range": [min(scores), max(scores)] if scores else None,
                "passing_confirmation_tokens_per_s_range": [min(rates), max(rates)]
                if rates
                else None,
                "confirmation_seeds": c["seeds"],
                "runs": reports,
            },
        )
        print("Results:", out)
        return out
    except BaseException as e:
        try:
            save(
                out / "failure.json",
                {"status": "incomplete", "type": type(e).__name__, "message": str(e)},
            )
        except OSError:
            print(
                "Unable to write failure record; original error follows",
                file=sys.stderr,
            )
        raise
    finally:
        for w in active:
            stop(w)
        try:
            writer.close()
        except Exception as e:
            save(out / "failure.json", {"status": "incomplete", "message": str(e)})
            raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "pace", "summary", "train"])
    p.add_argument("path")
    a = p.parse_args()
    os.chdir(ROOT)
    if a.command in ["run", "pace"]:
        run(a.path, paced=a.command == "pace")
    elif a.command == "train":
        train(pathlib.Path(a.path))
    else:
        d = pathlib.Path(a.path)
        print(
            json.dumps(
                load(d / "summary.json")
                if (d / "summary.json").exists()
                else {"status": "incomplete"},
                indent=2,
            )
        )
        if (d / "failure.json").exists():
            print(json.dumps(load(d / "failure.json"), indent=2))


if __name__ == "__main__":
    main()
