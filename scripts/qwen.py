"""Deterministic offline inference comparison with resident DRSample filler.

The prover fills HBM left after vLLM starts. Challenges are issued at seeded,
jittered intervals. Coverage and latency are measured, not assumed.
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import queue
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid

ROOT = pathlib.Path(__file__).resolve().parent.parent
ACTIVE_RUN = None
GIB = 1024**3
DEFAULTS = {
    "state_bytes": None,
    "reserve_bytes": 3 * GIB,
    "training_reserve_bytes": 0,
    "training": None,
    "gpu_memory_utilization": 0.80,
    "challenge_interval_s": 1,
    "challenge_jitter_fraction": 0.5,
    "deadline_ns": None,
    "deadline_file": None,
    "cpu_spot_checks": 3,
    "calibration": {
        "blocks": 3,
        "warmup_rounds": 5,
        "min_rounds_per_block": 10,
        "multiplier": 1.25,
        "repeats": 3,
    },
}
TRAINING_DEFAULTS = {
    "workload": "qwen_lora",
    "model": "Qwen/Qwen2.5-32B-Instruct",
    "revision": None,
    "microbatch": 4,
    "accumulation": 4,
    "sequence": 512,
    "warmup_steps": 10,
    "steps": 20,
    "learning_rate": 0.0001,
    "pause_ms": 0,
    "inference_repeats": 6,
    "python": None,
    "timeout_s": 7200,
}


def save(path, data):
    pathlib.Path(path).write_text(json.dumps(data, indent=2) + "\n")


def load(path):
    return json.loads(pathlib.Path(path).read_text())


def corpus():
    rows = load(ROOT / "workloads/qwen200.json")
    if len(rows) != 200 or len({r["id"] for r in rows}) != 200:
        raise ValueError("invalid corpus")
    return rows


def compare(a, b):
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("prompt IDs differ")
    differences = []
    for x, y in zip(a, b):
        if x["tokens"] != y["tokens"] or x["stop"] != y["stop"]:
            first = next(
                (
                    i
                    for i, (left, right) in enumerate(zip(x["tokens"], y["tokens"]))
                    if left != right
                ),
                min(len(x["tokens"]), len(y["tokens"])),
            )
            differences.append({"id": x["id"], "first_different_token": first})
    return differences


def p99(values):
    if not values:
        raise ValueError("empty sample")
    return sorted(values)[math.ceil(0.99 * len(values)) - 1]


def p50(values):
    if not values:
        raise ValueError("empty sample")
    return sorted(values)[math.ceil(0.50 * len(values)) - 1]


def plan_state_bytes(total, free, reserve, explicit=None, training_reserve=0):
    """Residual HBM after the engine starts, minus the reserve and training margin."""
    if total <= 0 or free <= 0:
        raise ValueError("invalid HBM measurement")
    if reserve < 0:
        raise ValueError("reserve must be non-negative")
    if training_reserve < 0:
        raise ValueError("training reserve must be non-negative")
    if explicit is not None:
        if explicit <= 0 or explicit % 32:
            raise ValueError("state size must be a positive multiple of 32")
        if explicit + reserve + training_reserve > free:
            raise ValueError(
                f"explicit state {explicit} plus reserves {reserve}+{training_reserve} "
                f"exceeds free {free}"
            )
        return explicit
    usable = (free - reserve - training_reserve) // 32 * 32
    if usable <= 0:
        raise ValueError(
            f"no residual HBM: free={free} reserve={reserve} "
            f"training_reserve={training_reserve}"
        )
    return usable


def coverage(state_bytes, total_bytes, free_after_prover):
    unverified = max(0, int(free_after_prover))
    return {
        "state_bytes": state_bytes,
        "total_bytes": total_bytes,
        "free_after_prover_bytes": unverified,
        "state_fraction_total": state_bytes / total_bytes,
        "unverified_bytes": unverified,
    }


def next_interval(rng, base, jitter):
    if base <= 0:
        raise ValueError("challenge interval must be positive")
    if not 0 <= jitter < 1:
        raise ValueError("jitter must be in [0, 1)")
    return base * (1 + jitter * (2 * rng.random() - 1))


def load_config(path=None):
    config = dict(DEFAULTS)
    config["calibration"] = dict(DEFAULTS["calibration"])
    config.update(load(path or ROOT / "configs/qwen.json"))
    calibration = dict(DEFAULTS["calibration"])
    calibration.update(config.get("calibration", {}))
    config["calibration"] = calibration
    state = config["state_bytes"]
    if state is not None and (not isinstance(state, int) or state <= 0 or state % 32):
        raise ValueError("state size must be null or a positive multiple of 32")
    if config["reserve_bytes"] < 0:
        raise ValueError("reserve must be non-negative")
    if config["training_reserve_bytes"] < 0:
        raise ValueError("training reserve must be non-negative")
    training = config.get("training")
    if training is not None:
        if not isinstance(training, dict):
            raise ValueError("training must be an object")
        merged = dict(TRAINING_DEFAULTS)
        merged.update(training)
        config["training"] = merged
        if merged["workload"] != "qwen_lora":
            raise ValueError("unsupported training workload")
        if not isinstance(merged["revision"], str) or not re.fullmatch(
            r"[0-9a-f]{40}", merged["revision"]
        ):
            raise ValueError("training revision must be a 40-character commit")
        for key in ["microbatch", "accumulation", "steps", "inference_repeats"]:
            if not isinstance(merged[key], int) or merged[key] < 1:
                raise ValueError(f"training {key} must be a positive integer")
        if not isinstance(merged["sequence"], int) or merged["sequence"] < 2:
            raise ValueError("training sequence must be at least 2")
        if not isinstance(merged["warmup_steps"], int) or merged["warmup_steps"] < 0:
            raise ValueError("training warmup_steps must be non-negative")
        if merged["learning_rate"] <= 0:
            raise ValueError("training learning_rate must be positive")
        if merged["pause_ms"] < 0:
            raise ValueError("training pause_ms must be non-negative")
        python = merged.get("python")
        if python:
            path = pathlib.Path(python)
            if not path.is_absolute():
                path = ROOT / path
            if not path.exists():
                raise ValueError(f"training python does not exist: {python}")
            merged["python"] = str(path)
    if not 0 < config["gpu_memory_utilization"] <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")
    if config["challenge_interval_s"] <= 0:
        raise ValueError("challenge interval must be positive")
    if not 0 <= config["challenge_jitter_fraction"] < 1:
        raise ValueError("jitter must be in [0, 1)")
    if config["deadline_ns"] is not None and config["deadline_ns"] <= 0:
        raise ValueError("deadline must be positive")
    if not isinstance(config["cpu_spot_checks"], int) or config["cpu_spot_checks"] < 1:
        raise ValueError("cpu_spot_checks must be a positive integer")
    for key in ["blocks", "warmup_rounds", "min_rounds_per_block", "repeats"]:
        if calibration[key] < 1:
            raise ValueError(f"calibration {key} must be positive")
    if calibration["multiplier"] <= 1:
        raise ValueError("calibration multiplier must exceed 1")
    return config


def worker(run, manifest):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    from vllm import LLM, SamplingParams
    import importlib.metadata
    import torch

    if importlib.metadata.version("vllm") != "0.10.1":
        raise RuntimeError("vLLM version mismatch")
    if importlib.metadata.version("transformers") != "4.55.2":
        raise RuntimeError(
            "Transformers version mismatch: reinstall scripts/requirements-qwen.txt"
        )
    config = load(run.parent / "config.json")
    options = run / "worker.json"
    repeats = load(options).get("repeats", 1) if options.exists() else 1
    llm = LLM(
        model=manifest["snapshot"],
        tokenizer=manifest["snapshot"],
        dtype="bfloat16",
        tensor_parallel_size=1,
        seed=config["seed"],
        enforce_eager=True,
        enable_prefix_caching=False,
        max_model_len=2048,
        max_num_seqs=8,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=config["gpu_memory_utilization"],
    )
    tokenizer = llm.get_tokenizer()
    rows = corpus()
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in rows
    ]
    tokens = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    if any(len(t) > 1024 for t in tokens):
        raise RuntimeError("input exceeds 1024 tokens")
    params = SamplingParams(
        temperature=0, seed=config["seed"], max_tokens=config["max_tokens"]
    )
    llm.generate(
        ["Count to three.", "Explain addition.", "Write an empty list.", "Name a shape."],
        params,
        use_tqdm=False,
    )
    free, total = torch.cuda.mem_get_info()
    save(
        run / "memory.json",
        {
            "free_bytes": free,
            "total_bytes": total,
            "gpu_memory_utilization": config["gpu_memory_utilization"],
        },
    )
    save(
        run / "inputs.json",
        {
            "corpus_sha256": hashlib.sha256(
                (ROOT / "workloads/qwen200.json").read_bytes()
            ).hexdigest(),
            "token_hashes": [
                hashlib.sha256(json.dumps(t).encode()).hexdigest() for t in tokens
            ],
        },
    )
    (run / "ready").touch()
    if sys.stdin.readline().strip() != "GO":
        raise RuntimeError("missing start signal")
    begin = time.monotonic_ns()
    result = None
    generated = 0
    for _ in range(repeats):
        outputs = llm.generate(prompts, params, use_tqdm=False)
        result = [
            {
                "id": r["id"],
                "tokens": list(o.outputs[0].token_ids),
                "stop": {
                    "finish_reason": o.outputs[0].finish_reason,
                    "stop_reason": o.outputs[0].stop_reason,
                },
            }
            for r, o in zip(rows, outputs)
        ]
        generated += sum(len(r["tokens"]) for r in result)
    elapsed = time.monotonic_ns() - begin
    save(run / "outputs.json", result)
    save(
        run / "timing.json",
        {
            "elapsed_ns": elapsed,
            "generated_tokens": generated,
            "repeats": repeats,
            "begin_ns": begin,
            "end_ns": begin + elapsed,
        },
    )


def start(cmd, log):
    err = log.open("w")
    p = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=err,
        text=True,
        bufsize=1,
    )
    q = queue.Queue()

    def read():
        for line in p.stdout:
            q.put(line.strip())
        q.put(None)

    threading.Thread(target=read, daemon=True).start()
    return p, q, err


def receive(w, timeout):
    line = w[1].get(timeout=timeout)
    if line is None:
        raise RuntimeError("worker exited")
    return line


def stop(w):
    if w[0].poll() is None:
        w[0].kill()
    w[0].wait()
    w[2].close()


def start_inference(directory, repeats=1):
    save(directory / "worker.json", {"repeats": repeats})
    log = (directory / "inference.log").open("w")
    process = subprocess.Popen(
        [sys.executable, __file__, "worker", str(directory)],
        stdin=subprocess.PIPE,
        stdout=log,
        stderr=log,
        text=True,
    )
    return process, log


def wait_ready(directory, process, timeout=1800):
    start_time = time.monotonic()
    while not (directory / "ready").exists():
        if process.poll() is not None:
            raise RuntimeError("inference startup failed")
        if time.monotonic() - start_time > timeout:
            raise RuntimeError("inference startup timeout")
        time.sleep(0.1)
    if not (directory / "memory.json").exists():
        raise RuntimeError("inference did not report memory")
    return load(directory / "memory.json")


def generate_state(directory, state_bytes):
    if shutil.disk_usage("/dev/shm").free < state_bytes + GIB:
        raise RuntimeError("RAM-backed filesystem too small for the state")
    tmp = tempfile.TemporaryDirectory(prefix="qwen-state-", dir="/dev/shm")
    state = pathlib.Path(tmp.name) / "state.bin"
    with (directory / "setup.txt").open("w") as log:
        subprocess.run(
            [
                "target/release/memory-poc",
                "gpu-setup",
                str(state_bytes // 32),
                "00" * 32,
                str(state),
            ],
            stdout=log,
            check=True,
        )
    if state.stat().st_size != state_bytes:
        raise RuntimeError("generated state has the wrong size")
    commitment = hashlib.file_digest(state.open("rb"), "sha256").hexdigest()
    return tmp, state, commitment


def state_size(config, memory):
    return plan_state_bytes(
        memory["total_bytes"],
        memory["free_bytes"],
        config["reserve_bytes"],
        config["state_bytes"],
        config["training_reserve_bytes"],
    )


def trainer_worker(directory):
    """Entry point for the training subprocess, possibly under another interpreter."""
    from qwen_train import train

    train(pathlib.Path(directory))


def start_trainer(directory, config):
    save(directory / "config.json", config)
    log = (directory / "training.log").open("w")
    python = config["training"].get("python") or sys.executable
    process = subprocess.Popen(
        [python, str(ROOT / "scripts/qwen.py"), "trainer", str(directory)],
        stdin=subprocess.PIPE,
        stdout=log,
        stderr=log,
        text=True,
    )
    return process, log


def wait_trainer_ready(directory, process, timeout=1800):
    start_time = time.monotonic()
    while not (directory / "ready").exists():
        if process.poll() is not None:
            raise RuntimeError("training startup failed")
        if time.monotonic() - start_time > timeout:
            raise RuntimeError("training startup timeout")
        time.sleep(0.2)


def run_training(directory, config, timeout):
    process, log = start_trainer(directory, config)
    try:
        wait_trainer_ready(directory, process, timeout)
        process.stdin.write("GO\n")
        process.stdin.flush()
        process.wait(timeout=timeout)
        if process.returncode:
            raise RuntimeError("training failed")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        log.close()
    return load(directory / "training.json")


def resolve_deadline(config, state_bytes, manifest):
    if config["deadline_ns"] is not None:
        return int(config["deadline_ns"]), "config"
    path = config["deadline_file"]
    if not path:
        return None, None
    path = pathlib.Path(path)
    if not path.is_absolute():
        path = ROOT / path
    record = load(path)
    if record.get("state_bytes") != state_bytes:
        raise RuntimeError("deadline file state size differs from this run")
    if record.get("model") != config["model"]:
        raise RuntimeError("deadline file model differs from this run")
    if record.get("revision") != manifest["revision"]:
        raise RuntimeError("deadline file checkpoint revision differs from this run")
    return int(record["deadline_ns"]), str(path)


def challenge_loop(gpu, run, config, rounds, finished, errors, deadline_ns):
    rng = random.Random(config["seed"])
    base = config["challenge_interval_s"]
    jitter = config["challenge_jitter_fraction"]
    next_at = time.monotonic()
    try:
        while not finished.is_set():
            if finished.wait(max(0, next_at - time.monotonic())):
                break
            i = len(rounds)
            nonce = secrets.token_hex(32)
            begin = time.monotonic_ns()
            gpu[0].stdin.write(f"{i} {nonce}\n")
            gpu[0].stdin.flush()
            answer = receive(gpu, config["challenge_timeout_s"])
            end = time.monotonic_ns()
            now = time.monotonic()
            missed = 0 if now <= next_at else int((now - next_at) // base)
            interval = next_interval(rng, base, jitter)
            rounds.append(
                {
                    "round": i,
                    "nonce": nonce,
                    "response": answer,
                    "begin_ns": begin,
                    "end_ns": end,
                    "elapsed_ns": end - begin,
                    "scheduled_interval_s": interval,
                    "missed_slots": missed,
                    "late": deadline_ns is not None and end - begin > deadline_ns,
                }
            )
            next_at = now + interval
            save(run / "challenges.json", rounds)
    except Exception as exc:
        errors.append(str(exc))


def reference_check(run, state, commitment, rounds, config):
    """Replay every response on the GPU, then spot-check a sample on the CPU."""
    replay = start(
        ["target/h100-worker", str(state), commitment, "resident"],
        run / "replay.log",
    )
    try:
        if receive(replay, 300) != f"READY {state.stat().st_size} {commitment}":
            raise RuntimeError("replay setup mismatch")
        for r in rounds:
            replay[0].stdin.write(f"{r['round']} {r['nonce']}\n")
            replay[0].stdin.flush()
            r["correct"] = receive(replay, 1800) == r["response"]
        save(run / "challenges.json", rounds)
    finally:
        stop(replay)
    sample = random.Random(config["seed"]).sample(
        rounds, min(config["cpu_spot_checks"], len(rounds))
    )
    ref = start(
        ["target/release/memory-poc", "gpu-cpu-worker", str(state)],
        run / "reference.log",
    )
    try:
        if receive(ref, 300) != f"READY {state.stat().st_size} {commitment}":
            raise RuntimeError("reference setup mismatch")
        for r in sample:
            ref[0].stdin.write(f"{r['round']} {r['nonce']}\n")
            ref[0].stdin.flush()
            r["cpu_correct"] = receive(ref, 1800) == r["response"]
            save(run / "challenges.json", rounds)
    finally:
        stop(ref)
    return sample


def run_inference(directory, gpu=None, config=None, rounds=None, deadline_ns=None):
    """Run one inference process. Optionally run the prover and challenges."""
    process, log = start_inference(directory)
    finished = threading.Event()
    errors = []
    thread = None
    try:
        memory = wait_ready(directory, process)
        process.stdin.write("GO\n")
        process.stdin.flush()
        if gpu is not None:
            thread = threading.Thread(
                target=challenge_loop,
                args=(gpu, directory, config, rounds, finished, errors, deadline_ns),
            )
            thread.start()
        process.wait(timeout=3600)
        finished.set()
        if thread:
            thread.join(timeout=15)
        if process.returncode:
            raise RuntimeError("inference failed")
        if errors:
            raise RuntimeError(errors[0])
        return memory
    finally:
        finished.set()
        if process.poll() is None:
            process.kill()
            process.wait()
        if thread:
            thread.join(timeout=15)
        log.close()


def build_and_inspect(run):
    save(
        run / "build.json",
        {
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "dirty": bool(
                subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
            ),
            "source_hashes": {
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in list((ROOT / "scripts").glob("qwen*"))
                + list((ROOT / "cuda").glob("*"))
                + list((ROOT / "src").glob("*.rs"))
                if p.is_file()
            },
        },
    )
    subprocess.run(["cargo", "build", "--release"], check=True)
    subprocess.run(["bash", "scripts/build_cuda.sh"], check=True)
    device = subprocess.check_output(["target/h100-worker", "--inspect"], text=True)
    (run / "device.txt").write_text(device)
    total = int(re.search(r"total_bytes=(\d+)", device)[1])
    return total


def comparison_report(
    config, results, timings, rounds, state_bytes, total, memory, training=None
):
    differences = compare(results[0], results[2])
    t = timings[2]
    overlap = sum(
        r["begin_ns"] < t["end_ns"] and r["end_ns"] > t["begin_ns"] for r in rounds
    )
    latencies = [r["elapsed_ns"] for r in rounds]
    late = sum(bool(r["late"]) for r in rounds)
    deadline = config.get("_deadline_ns")
    stats_path = config.get("_stats_file")
    if stats_path and pathlib.Path(stats_path).exists():
        prover_free = load(stats_path)["free_bytes"]
    else:
        prover_free = memory["challenged"]["free_bytes"] - state_bytes
    covered = coverage(state_bytes, total, prover_free)
    baseline_mean = sum(
        x["elapsed_ns"] / x.get("repeats", 1) for x in timings[:2]
    ) / 2
    challenged_elapsed = t["elapsed_ns"] / t.get("repeats", 1)
    cpu_checked = [r for r in rounds if "cpu_correct" in r]
    training_ok = training is None or (
        training["inference_covered_training"]
        and training["constrained"]["parameter_changed"]
        and training["constrained"]["nonzero_adapter_gradient"]
        and all(math.isfinite(x) for x in training["constrained"]["losses"])
    )
    passed = (
        not differences
        and bool(overlap)
        and all(r["correct"] for r in rounds)
        and bool(cpu_checked)
        and all(r["cpu_correct"] for r in cpu_checked)
        and (deadline is None or late == 0)
        and training_ok
    )
    report = {
        "passed": passed,
        "matched_prompts": 200 - len(differences),
        "differences": differences,
        "overlapping_challenges": overlap,
        "challenge_correct": sum(r["correct"] for r in rounds),
        "challenge_count": len(rounds),
        "cpu_spot_checks": len(cpu_checked),
        "cpu_spot_correct": sum(r["cpu_correct"] for r in cpu_checked),
        "challenge_latency_ms": {
            "p50": p50(latencies) / 1e6,
            "p99": p99(latencies) / 1e6,
            "range": [min(latencies) / 1e6, max(latencies) / 1e6],
        }
        if latencies
        else None,
        "deadline_ns": deadline,
        "late_responses": late,
        "missed_slots": sum(r["missed_slots"] for r in rounds),
        "state_bytes": state_bytes,
        "state_fraction_total": state_bytes / total,
        "reserve_bytes": config["reserve_bytes"],
        "memory": memory,
        "coverage": covered,
        "runs": [
            {
                "elapsed_s": x["elapsed_ns"] / 1e9,
                "repeats": x.get("repeats", 1),
                "per_repeat_elapsed_s": x["elapsed_ns"] / x.get("repeats", 1) / 1e9,
                "output_tokens_per_s": x["generated_tokens"] / (x["elapsed_ns"] / 1e9),
            }
            for x in timings
        ],
        "elapsed_ratios": [
            challenged_elapsed / (x["elapsed_ns"] / x.get("repeats", 1))
            for x in timings[:2]
        ],
        "inference_slowdown": challenged_elapsed / baseline_mean,
    }
    if training is not None:
        report["training"] = training
    return report


TRAINING_FIELDS = [
    "elapsed_s",
    "tokens",
    "tokens_per_s",
    "steps",
    "parameter_changed",
    "nonzero_adapter_gradient",
    "max_allocated_bytes",
    "max_reserved_bytes",
    "hbm_before_training",
    "hbm_after_training",
    "host_peak_rss_bytes",
    "checkpoint_revision",
]


def training_record(config, bare, constrained, timings):
    settings = config["training"]

    def pick(record):
        picked = {key: record[key] for key in TRAINING_FIELDS}
        picked["losses"] = record["losses"]
        picked["first_loss"] = record["losses"][0]
        picked["last_loss"] = record["losses"][-1]
        return picked

    return {
        "workload": settings["workload"],
        "model": settings["model"],
        "revision": settings["revision"],
        "microbatch": settings["microbatch"],
        "accumulation": settings["accumulation"],
        "sequence": settings["sequence"],
        "steps": settings["steps"],
        "inference_repeats": settings["inference_repeats"],
        "training_reserve_bytes": config["training_reserve_bytes"],
        "bare": pick(bare),
        "constrained": pick(constrained),
        "slowdown": bare["tokens_per_s"] / constrained["tokens_per_s"],
        "inference_covered_training": timings[2]["end_ns"] >= constrained["end_ns"],
        "inference_end_ns": timings[2]["end_ns"],
        "training_end_ns": constrained["end_ns"],
    }


def training_attack(run, config, manifest, total):
    settings = config["training"]
    if settings is None:
        raise RuntimeError("training configuration is missing")
    if settings["model"] != config["model"]:
        raise RuntimeError("training model differs from inference model")
    if settings["revision"] != manifest["revision"]:
        raise RuntimeError("training revision differs from prepared checkpoint")

    bare_directory = run / "training-bare"
    bare_directory.mkdir()
    bare = run_training(bare_directory, config, settings["timeout_s"])

    results = []
    timings = []
    memory = {}
    for name in ["baseline-1", "baseline-2"]:
        directory = run / name
        directory.mkdir()
        memory[name] = run_inference(directory)
        results.append(load(directory / "outputs.json"))
        timings.append(load(directory / "timing.json"))
        if len(results) == 2 and compare(*results):
            save(run / "baseline-differences.json", compare(*results))
            raise RuntimeError("baseline determinism failed")
        if load(directory / "inputs.json") != load(run / "baseline-1" / "inputs.json"):
            raise RuntimeError("rendered input tokens changed")

    directory = run / "challenged"
    directory.mkdir()
    process, log = start_inference(
        directory, repeats=settings["inference_repeats"]
    )
    finished = threading.Event()
    errors = []
    thread = None
    gpu = None
    trainer = None
    trainer_log = None
    tmp = None
    rounds = []
    try:
        memory["challenged"] = wait_ready(directory, process)
        state_bytes = state_size(config, memory["challenged"])
        deadline_ns, deadline_source = resolve_deadline(config, state_bytes, manifest)
        config["_deadline_ns"] = deadline_ns
        config["_deadline_source"] = deadline_source
        tmp, state, commitment = generate_state(directory, state_bytes)
        save(
            directory / "state.json",
            {
                "state_bytes": state_bytes,
                "sha256": commitment,
                "source": "explicit" if config["state_bytes"] else "residual",
                "free_after_inference_bytes": memory["challenged"]["free_bytes"],
                "reserve_bytes": config["reserve_bytes"],
                "training_reserve_bytes": config["training_reserve_bytes"],
            },
        )
        stats = directory / "prover-stats.json"
        config["_stats_file"] = str(stats)
        gpu = start(
            [
                "target/h100-worker",
                str(state),
                commitment,
                "resident",
                "--stats",
                str(stats),
            ],
            directory / "cuda.log",
        )
        if receive(gpu, 300) != f"READY {state.stat().st_size} {commitment}":
            raise RuntimeError("CUDA setup mismatch")
        trainer_directory = directory / "trainer"
        trainer_directory.mkdir()
        trainer, trainer_log = start_trainer(trainer_directory, config)
        try:
            wait_trainer_ready(trainer_directory, trainer, settings["timeout_s"])
            process.stdin.write("GO\n")
            process.stdin.flush()
            trainer.stdin.write("GO\n")
            trainer.stdin.flush()
            thread = threading.Thread(
                target=challenge_loop,
                args=(gpu, directory, config, rounds, finished, errors, deadline_ns),
            )
            thread.start()
            process.wait(timeout=3600)
            trainer.wait(timeout=settings["timeout_s"])
            finished.set()
            thread.join(timeout=30)
            if trainer.returncode:
                raise RuntimeError("training failed")
            if process.returncode:
                raise RuntimeError("inference failed")
            if errors:
                raise RuntimeError(errors[0])
        finally:
            if trainer.poll() is None:
                trainer.kill()
                trainer.wait()
            trainer_log.close()
        timings.append(load(directory / "timing.json"))
        results.append(load(directory / "outputs.json"))
        constrained = load(trainer_directory / "training.json")
        reference_check(directory, state, commitment, rounds, config)
    finally:
        finished.set()
        if process.poll() is None:
            process.kill()
            process.wait()
        if thread:
            thread.join(timeout=15)
        if trainer is not None and trainer.poll() is None:
            trainer.kill()
            trainer.wait()
        if gpu:
            stop(gpu)
        log.close()
        if tmp:
            tmp.cleanup()

    record = training_record(config, bare, constrained, timings)
    report = comparison_report(
        config,
        results,
        timings,
        rounds,
        state_bytes,
        total,
        memory,
        training=record,
    )
    for r in rounds:
        r.pop("response", None)
    save(directory / "challenges.json", rounds)
    save(run / "comparison.json", report)
    return summary(run)


def rebuild_report(run):
    """Recompute comparison.json from the files a completed run saved."""
    config = load(run / "config.json")
    manifest = load(model_manifest(config["model"]))
    directory = run / "challenged"
    state_bytes = load(directory / "state.json")["state_bytes"]
    config["_stats_file"] = str(directory / "prover-stats.json")
    deadline_ns, _ = resolve_deadline(config, state_bytes, manifest)
    config["_deadline_ns"] = deadline_ns
    names = ["baseline-1", "baseline-2", "challenged"]
    timings = [load(run / name / "timing.json") for name in names]
    results = [load(run / name / "outputs.json") for name in names]
    rounds = load(directory / "challenges.json")
    memory = {name: load(run / name / "memory.json") for name in names}
    training = None
    if config.get("training") is not None:
        training = training_record(
            config,
            load(run / "training-bare" / "training.json"),
            load(directory / "trainer" / "training.json"),
            timings,
        )
    report = comparison_report(
        config,
        results,
        timings,
        rounds,
        state_bytes,
        memory["challenged"]["total_bytes"],
        memory,
        training=training,
    )
    save(run / "comparison.json", report)
    return summary(run)


def summary(run):
    if not (run / "comparison.json").exists():
        print("Status: INCOMPLETE")
        if (run / "failure.json").exists():
            print(json.dumps(load(run / "failure.json"), indent=2))
        return 1
    report = load(run / "comparison.json")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


def model_manifest(model):
    return (
        ROOT
        / "results"
        / ("qwen-model-" + hashlib.sha256(model.encode()).hexdigest()[:16] + ".json")
    )


def prepare(config):
    from huggingface_hub import snapshot_download

    manifest_file = model_manifest(config["model"])
    if manifest_file.exists():
        raise RuntimeError("model manifest already exists; preserve it")
    snapshot = pathlib.Path(
        snapshot_download(
            config["model"],
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"],
        )
    )
    manifest_file.parent.mkdir(exist_ok=True)
    save(
        manifest_file,
        {
            "model": config["model"],
            "revision": snapshot.name,
            "snapshot": str(snapshot),
        },
    )
    return 0


def main():
    global ACTIVE_RUN
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "prepare",
            "compare",
            "calibrate",
            "train",
            "report",
            "summary",
            "worker",
            "trainer",
        ],
    )
    parser.add_argument("path", nargs="?")
    parser.add_argument("--config", default="configs/qwen.json")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.command == "trainer":
        trainer_worker(args.path)
        return 0
    if args.command == "report":
        return rebuild_report(pathlib.Path(args.path))
    config = (
        load(pathlib.Path(args.path).parent / "config.json")
        if args.command == "worker"
        else load_config(args.config)
    )
    manifest_file = model_manifest(config["model"])
    if args.command == "prepare":
        return prepare(config)
    if args.command == "summary":
        return summary(pathlib.Path(args.path))
    if args.command == "worker":
        worker(pathlib.Path(args.path), load(manifest_file))
        return 0
    manifest = load(manifest_file)
    if manifest["model"] != config["model"]:
        raise RuntimeError("prepared checkpoint differs from configured model")
    run = ROOT / "results" / ("qwen-" + uuid.uuid4().hex[:12])
    run.mkdir()
    ACTIVE_RUN = run
    print("Results:", run, flush=True)
    total = build_and_inspect(run)
    subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        stdout=(run / "dependencies.txt").open("w"),
        check=True,
    )
    save(run / "model.json", {"model": manifest["model"], "revision": manifest["revision"]})
    save(run / "config.json", config)
    results = []
    timings = []
    memory = {}
    rounds = []

    if args.command == "calibrate":
        rounds = calibrate(run, config, manifest)
        return 0
    if args.command == "train":
        return training_attack(run, config, manifest, total)
    for name in ["baseline-1", "baseline-2"]:
        directory = run / name
        directory.mkdir()
        memory[name] = run_inference(directory)
        results.append(load(directory / "outputs.json"))
        timings.append(load(directory / "timing.json"))
        if len(results) == 2 and compare(*results):
            save(run / "baseline-differences.json", compare(*results))
            raise RuntimeError("baseline determinism failed")
        if load(directory / "inputs.json") != load(run / "baseline-1" / "inputs.json"):
            raise RuntimeError("rendered input tokens changed")

    directory = run / "challenged"
    directory.mkdir()
    process, log = start_inference(directory)
    finished = threading.Event()
    errors = []
    thread = None
    gpu = None
    tmp = None
    try:
        memory["challenged"] = wait_ready(directory, process)
        state_bytes = state_size(config, memory["challenged"])
        deadline_ns, deadline_source = resolve_deadline(config, state_bytes, manifest)
        config["_deadline_ns"] = deadline_ns
        config["_deadline_source"] = deadline_source
        tmp, state, commitment = generate_state(directory, state_bytes)
        save(
            directory / "state.json",
            {
                "state_bytes": state_bytes,
                "sha256": commitment,
                "source": "explicit" if config["state_bytes"] else "residual",
                "free_after_inference_bytes": memory["challenged"]["free_bytes"],
                "reserve_bytes": config["reserve_bytes"],
            },
        )
        stats = directory / "prover-stats.json"
        config["_stats_file"] = str(stats)
        gpu = start(
            [
                "target/h100-worker",
                str(state),
                commitment,
                "resident",
                "--stats",
                str(stats),
            ],
            directory / "cuda.log",
        )
        if receive(gpu, 300) != f"READY {state.stat().st_size} {commitment}":
            raise RuntimeError("CUDA setup mismatch")
        process.stdin.write("GO\n")
        process.stdin.flush()
        thread = threading.Thread(
            target=challenge_loop,
            args=(gpu, directory, config, rounds, finished, errors, deadline_ns),
        )
        thread.start()
        process.wait(timeout=3600)
        finished.set()
        thread.join(timeout=15)
        if process.returncode:
            raise RuntimeError("inference failed")
        if errors:
            raise RuntimeError(errors[0])
        timings.append(load(directory / "timing.json"))
        results.append(load(directory / "outputs.json"))
        reference_check(directory, state, commitment, rounds, config)
    finally:
        finished.set()
        if process.poll() is None:
            process.kill()
            process.wait()
        if thread:
            thread.join(timeout=15)
        if gpu:
            stop(gpu)
        log.close()
        if tmp:
            tmp.cleanup()

    report = comparison_report(
        config, results, timings, rounds, state_bytes, total, memory
    )
    for r in rounds:
        r.pop("response", None)
    save(directory / "challenges.json", rounds)
    save(run / "comparison.json", report)
    return summary(run)


def calibrate(run, config, manifest):
    directory = run / "calibration"
    directory.mkdir()
    process, log = start_inference(directory, repeats=config["calibration"]["repeats"])
    finished = threading.Event()
    errors = []
    thread = None
    gpu = None
    tmp = None
    rounds = []
    try:
        memory = wait_ready(directory, process)
        state_bytes = state_size(config, memory)
        tmp, state, commitment = generate_state(directory, state_bytes)
        stats = directory / "prover-stats.json"
        gpu = start(
            [
                "target/h100-worker",
                str(state),
                commitment,
                "resident",
                "--stats",
                str(stats),
            ],
            directory / "cuda.log",
        )
        if receive(gpu, 300) != f"READY {state.stat().st_size} {commitment}":
            raise RuntimeError("CUDA setup mismatch")
        process.stdin.write("GO\n")
        process.stdin.flush()
        thread = threading.Thread(
            target=challenge_loop,
            args=(gpu, directory, config, rounds, finished, errors, None),
        )
        thread.start()
        process.wait(timeout=3600)
        finished.set()
        thread.join(timeout=15)
        if process.returncode:
            raise RuntimeError("inference failed")
        if errors:
            raise RuntimeError(errors[0])
        reference_check(directory, state, commitment, rounds, config)
    finally:
        finished.set()
        if process.poll() is None:
            process.kill()
            process.wait()
        if thread:
            thread.join(timeout=15)
        if gpu:
            stop(gpu)
        log.close()
        if tmp:
            tmp.cleanup()

    incorrect = [r for r in rounds if not r.get("correct")]
    if incorrect:
        raise RuntimeError(f"{len(incorrect)} calibration responses were incorrect")
    timing = load(directory / "timing.json")
    ranked = sorted(
        (
            r
            for r in rounds
            if r["begin_ns"] < timing["end_ns"] and r["end_ns"] > timing["begin_ns"]
        ),
        key=lambda r: r["begin_ns"],
    )
    if not ranked:
        raise RuntimeError("no challenges overlapped inference")
    settings = config["calibration"]
    blocks = settings["blocks"]
    warmup = settings["warmup_rounds"]
    first, last = ranked[0]["begin_ns"], ranked[-1]["end_ns"]
    span = max(1, last - first)
    samples = [[] for _ in range(blocks)]
    for r in ranked:
        index = min(blocks - 1, int((r["begin_ns"] - first) * blocks / span))
        samples[index].append(r["elapsed_ns"])
    block_p99 = []
    for index, values in enumerate(samples):
        if len(values) <= warmup:
            raise RuntimeError(
                f"block {index} has {len(values)} rounds; need more than {warmup}"
            )
        measured = values[warmup:]
        if len(measured) < settings["min_rounds_per_block"]:
            raise RuntimeError(
                f"block {index} has {len(measured)} measured rounds; "
                f"need {settings['min_rounds_per_block']}"
            )
        block_p99.append(p99(measured))
    frozen = math.ceil(settings["multiplier"] * max(block_p99))
    digest = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()[:12]
    record = {
        "deadline_ns": frozen,
        "block_p99_ns": block_p99,
        "blocks": blocks,
        "warmup_rounds": warmup,
        "multiplier": settings["multiplier"],
        "state_bytes": state_bytes,
        "model": config["model"],
        "revision": manifest["revision"],
        "config_sha256": digest,
        "source": (
            "maximum nearest-rank p99 of consecutive thirds of one inference run "
            "with the resident prover; multiplier applied and rounded up"
        ),
    }
    path = ROOT / "results" / f"qwen-deadline-{state_bytes}-{digest}.json"
    save(path, record)
    save(directory / "challenges.json", rounds)
    print(json.dumps(record, indent=2))
    print("Deadline file:", path)
    return rounds


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        if ACTIVE_RUN:
            save(
                ACTIVE_RUN / "failure.json",
                {"type": type(exc).__name__, "message": str(exc), "status": "incomplete"},
            )
        print(type(exc).__name__ + ": " + str(exc), file=sys.stderr)
        sys.exit(1)
