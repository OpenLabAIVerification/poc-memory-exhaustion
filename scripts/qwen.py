"""Deterministic offline inference comparison. Hardware validation required."""

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
import threading
import queue
import secrets
import uuid

ROOT = pathlib.Path(__file__).resolve().parent.parent
ACTIVE_RUN = None


def save(p, data):
    p.write_text(json.dumps(data, indent=2) + "\n")


def load(p):
    return json.loads(pathlib.Path(p).read_text())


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
                (i for i, (l, r) in enumerate(zip(x["tokens"], y["tokens"])) if l != r),
                min(len(x["tokens"]), len(y["tokens"])),
            )
            differences.append({"id": x["id"], "first_different_token": first})
    return differences


def worker(run, manifest):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    from vllm import LLM, SamplingParams
    import importlib.metadata

    if importlib.metadata.version("vllm") != "0.10.1":
        raise RuntimeError("vLLM version mismatch")
    if importlib.metadata.version("transformers") != "4.55.2":
        raise RuntimeError(
            "Transformers version mismatch: reinstall scripts/requirements-qwen.txt"
        )
    config = load(run.parent / "config.json")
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
        gpu_memory_utilization=0.80,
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
        [
            "Count to three.",
            "Explain addition.",
            "Write an empty list.",
            "Name a shape.",
        ],
        params,
        use_tqdm=False,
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
    outputs = llm.generate(prompts, params, use_tqdm=False)
    elapsed = time.monotonic_ns() - begin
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
    save(run / "outputs.json", result)
    save(
        run / "timing.json",
        {
            "elapsed_ns": elapsed,
            "generated_tokens": sum(len(r["tokens"]) for r in result),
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


def main():
    global ACTIVE_RUN
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prepare", "compare", "summary", "worker"])
    p.add_argument("path", nargs="?")
    a = p.parse_args()
    os.chdir(ROOT)
    config = (
        load(pathlib.Path(a.path).parent / "config.json")
        if a.command == "worker"
        else load(ROOT / "configs/qwen.json")
    )
    model = config["model"]
    manifest_file = model_manifest(model)
    if a.command == "prepare":
        from huggingface_hub import snapshot_download

        if manifest_file.exists():
            raise RuntimeError("model manifest already exists; preserve it")
        snapshot = pathlib.Path(
            snapshot_download(
                model,
                allow_patterns=[
                    "*.json",
                    "*.safetensors",
                    "*.model",
                    "*.txt",
                    "*.jinja",
                ],
            )
        )
        manifest_file.parent.mkdir(exist_ok=True)
        save(
            manifest_file,
            {"model": model, "revision": snapshot.name, "snapshot": str(snapshot)},
        )
        return 0
    if a.command == "summary":
        return summary(pathlib.Path(a.path))
    if a.command == "worker":
        worker(pathlib.Path(a.path), load(manifest_file))
        return 0
    config = load(ROOT / "configs/qwen.json")
    manifest = load(manifest_file)
    if manifest["model"] != model:
        raise RuntimeError("prepared checkpoint differs from configured model")
    run = ROOT / "results" / ("qwen-" + uuid.uuid4().hex[:12])
    run.mkdir()
    ACTIVE_RUN = run
    print("Results:", run, flush=True)
    if config["state_bytes"] % 32 or config["state_bytes"] <= 0:
        raise ValueError("state size must be a positive multiple of 32")
    save(
        run / "build.json",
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
    import re

    total = int(re.search(r"total_bytes=(\d+)", device)[1])
    free = int(re.search(r"free_bytes=(\d+)", device)[1])
    if 0.8 * total + config["state_bytes"] + 2 * 1024**3 > free:
        raise RuntimeError(
            "insufficient HBM for configured inference budget, challenge state and reserve"
        )
    subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        stdout=(run / "dependencies.txt").open("w"),
        check=True,
    )
    save(
        run / "model.json",
        {"model": manifest["model"], "revision": manifest["revision"]},
    )
    save(run / "config.json", load(ROOT / "configs/qwen.json"))
    state = run / "state.bin"
    subprocess.run(
        [
            "target/release/memory-poc",
            "gpu-setup",
            str(config["state_bytes"] // 32),
            "00" * 32,
            str(state),
        ],
        check=True,
        stdout=(run / "setup.txt").open("w"),
    )
    commitment = hashlib.file_digest(state.open("rb"), "sha256").hexdigest()
    rounds = []
    results = []
    for name in ["baseline-1", "baseline-2", "challenged"]:
        directory = run / name
        directory.mkdir()
        infer = None
        gpu = None
        finished = threading.Event()
        errors = []
        thread = None
        try:
            log = (directory / "inference.log").open("w")
            infer = subprocess.Popen(
                [sys.executable, __file__, "worker", str(directory)],
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=log,
                text=True,
            )
            start_time = time.monotonic()
            while not (directory / "ready").exists():
                if infer.poll() is not None:
                    raise RuntimeError("inference startup failed")
                if time.monotonic() - start_time > 1800:
                    raise RuntimeError("inference startup timeout")
                time.sleep(0.1)
            if name == "challenged":
                gpu = start(
                    ["target/h100-worker", str(state), commitment, "resident"],
                    directory / "cuda.log",
                )
                if receive(gpu, 300) != f"READY {state.stat().st_size} {commitment}":
                    raise RuntimeError("CUDA setup mismatch")

                def challenges():
                    target = time.monotonic()
                    try:
                        while not finished.is_set():
                            if finished.wait(max(0, target - time.monotonic())):
                                break
                            i = len(rounds)
                            nonce = secrets.token_hex(32)
                            begin = time.monotonic_ns()
                            gpu[0].stdin.write(f"{i} {nonce}\n")
                            gpu[0].stdin.flush()
                            answer = receive(gpu, config["challenge_timeout_s"])
                            end = time.monotonic_ns()
                            now = time.monotonic()
                            missed = max(
                                0, int((now - target) // config["challenge_interval_s"])
                            )
                            target += (missed + 1) * config["challenge_interval_s"]
                            rounds.append(
                                {
                                    "round": i,
                                    "nonce": nonce,
                                    "response": answer,
                                    "begin_ns": begin,
                                    "end_ns": end,
                                    "elapsed_ns": end - begin,
                                    "missed_slots": missed,
                                }
                            )
                            save(run / "challenges.json", rounds)
                    except Exception as e:
                        errors.append(str(e))

                thread = threading.Thread(target=challenges)
                thread.start()
            infer.stdin.write("GO\n")
            infer.stdin.flush()
            infer.wait(timeout=3600)
            finished.set()
            if thread:
                thread.join(timeout=15)
            if infer.returncode:
                raise RuntimeError("inference failed")
            if errors:
                raise RuntimeError(errors[0])
            result = load(directory / "outputs.json")
            results.append(result)
            if len(results) == 2 and compare(*results):
                save(run / "baseline-differences.json", compare(*results))
                raise RuntimeError("baseline determinism failed")
            if load(directory / "inputs.json") != load(
                run / "baseline-1" / "inputs.json"
            ):
                raise RuntimeError("rendered input tokens changed")
        finally:
            finished.set()
            if infer and infer.poll() is None:
                infer.kill()
                infer.wait()
            if thread:
                thread.join(timeout=15)
            if gpu:
                stop(gpu)
            if "log" in locals():
                log.close()
    # Verify after inference, outside its measured interval.
    ref = start(
        ["target/release/memory-poc", "gpu-cpu-worker", str(state)],
        run / "reference.log",
    )
    try:
        if receive(ref, 300) != f"READY {state.stat().st_size} {commitment}":
            raise RuntimeError("reference setup mismatch")
        for r in rounds:
            ref[0].stdin.write(f"{r['round']} {r['nonce']}\n")
            ref[0].stdin.flush()
            r["correct"] = receive(ref, 1800) == r["response"]
    finally:
        stop(ref)
    save(run / "challenges.json", rounds)
    differences = compare(results[0], results[2])
    timings = [
        load(run / n / "timing.json")
        for n in ["baseline-1", "baseline-2", "challenged"]
    ]
    t = timings[2]
    overlap = sum(
        r["begin_ns"] < t["end_ns"] and r["end_ns"] > t["begin_ns"] for r in rounds
    )
    report = {
        "passed": not differences
        and bool(overlap)
        and all(r["correct"] for r in rounds),
        "matched_prompts": 200 - len(differences),
        "differences": differences,
        "overlapping_challenges": overlap,
        "challenge_correct": sum(r["correct"] for r in rounds),
        "challenge_count": len(rounds),
        "challenge_latency_ms_range": (
            [
                min(r["elapsed_ns"] for r in rounds) / 1e6,
                max(r["elapsed_ns"] for r in rounds) / 1e6,
            ]
            if rounds
            else None
        ),
        "missed_slots": sum(r["missed_slots"] for r in rounds),
        "runs": [
            dict(
                elapsed_s=x["elapsed_ns"] / 1e9,
                output_tokens_per_s=x["generated_tokens"] / (x["elapsed_ns"] / 1e9),
            )
            for x in timings
        ],
        "elapsed_ratios": [t["elapsed_ns"] / x["elapsed_ns"] for x in timings[:2]],
    }
    save(run / "comparison.json", report)
    return summary(run)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        if ACTIVE_RUN:
            save(
                ACTIVE_RUN / "failure.json",
                {"type": type(e).__name__, "message": str(e), "status": "incomplete"},
            )
        print(type(e).__name__ + ": " + str(e), file=sys.stderr)
        sys.exit(1)
