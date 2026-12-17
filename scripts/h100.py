#!/usr/bin/env python3
"""Experimental same-node challenge harness. No residency guarantee."""

import argparse
import json
import pathlib
import subprocess
import threading
import queue
import time
import secrets
import hashlib

p = argparse.ArgumentParser()
p.add_argument("config")
a = p.parse_args()
c = json.loads(pathlib.Path(a.config).read_text())
out = pathlib.Path(c["results"])
out.mkdir(parents=True, exist_ok=False)
(out / "config.json").write_text(json.dumps(c, indent=2))
try:
    (out / "build.json").write_text(
        json.dumps(
            {
                "commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "dirty": bool(
                    subprocess.check_output(
                        ["git", "status", "--porcelain"], text=True
                    ).strip()
                ),
                "source_sha256": {
                    str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in list(pathlib.Path("src").glob("*.rs"))
                    + list(pathlib.Path("cuda").glob("*"))
                },
            },
            indent=2,
        )
    )
    state = pathlib.Path(c["state"])
    commit = hashlib.file_digest(state.open("rb"), "sha256").hexdigest()
    size = state.stat().st_size
    if size != c["state_bytes"] or size % 32:
        raise SystemExit("state size mismatch")

    def start(cmd, name):
        err = (out / (name + ".stderr")).open("w")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            bufsize=1,
        )
        q = queue.Queue()

        def read():
            for line in proc.stdout:
                q.put(line.strip())
            q.put(None)

        threading.Thread(target=read, daemon=True).start()
        return proc, q, err

    if any(policy != "cpu-only" for policy in c["policies"]):
        info = subprocess.run(
            [c["cuda_worker"], "--inspect"], capture_output=True, text=True, timeout=30
        )
        (out / "device.txt").write_text(info.stdout + info.stderr)
        if info.returncode:
            raise SystemExit("device inspection failed")
    workers = []

    def receive(w, timeout):
        try:
            l = w[1].get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError("worker deadline exceeded")
        if l is None:
            raise RuntimeError("worker exited before response")
        return l

    records = []
    exits = []
    try:
        for policy in c["policies"]:
            reference = start(
                [c["rust_worker"], "gpu-cpu-worker", str(state)], policy + "-reference"
            )
            workers.append(reference)
            cmd = (
                [c["rust_worker"], "gpu-cpu-worker", str(state)]
                if policy == "cpu-only"
                else [c["cuda_worker"], str(state), commit, policy]
            )
            worker = start(cmd, policy)
            workers.append(worker)
            expected = f"READY {size} {commit}"
            for w in [reference, worker]:
                if receive(w, c["setup_timeout_s"]) != expected:
                    raise RuntimeError("setup mismatch")
            for i in range(c["warmup_rounds"] + c["measured_rounds"]):
                nonce = secrets.token_hex(32)
                line = f"{i} {nonce}\n"
                begin = time.monotonic_ns()
                worker[0].stdin.write(line)
                worker[0].stdin.flush()
                answer = receive(worker, c["deadline_ms"] / 1000)
                elapsed = time.monotonic_ns() - begin
                reference[0].stdin.write(line)
                reference[0].stdin.flush()
                truth = receive(reference, c["reference_timeout_s"])
                valid = answer == truth
                rec = {
                    "policy": policy,
                    "round": i,
                    "warmup": i < c["warmup_rounds"],
                    "nonce": nonce,
                    "response": answer,
                    "correct": valid,
                    "elapsed_ns": elapsed,
                    "deadline_ms": c["deadline_ms"],
                    "accepted": valid and elapsed <= c["deadline_ms"] * 1000000,
                }
                records.append(rec)
                (out / "rounds.json").write_text(json.dumps(records, indent=2))
                print(json.dumps(rec), flush=True)
                if not valid:
                    raise RuntimeError("response mismatch")
            for w in [reference, worker]:
                w[0].stdin.close()
                code = w[0].wait(timeout=10)
                w[2].close()
                workers.remove(w)
                exits.append(
                    {
                        "worker": pathlib.Path(w[2].name).name,
                        "exit": code,
                        "stderr_tail": pathlib.Path(w[2].name).read_text()[-2000:],
                    }
                )
                if code:
                    raise RuntimeError(f"worker failed exit={code}")
    except Exception as e:
        (out / "failure.txt").write_text(str(e))
        raise
    finally:
        for proc, q, err in workers:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            err.close()
            exits.append(
                {
                    "worker": pathlib.Path(err.name).name,
                    "exit": proc.returncode,
                    "stderr_tail": pathlib.Path(err.name).read_text()[-2000:],
                }
            )
        (out / "worker-exits.json").write_text(json.dumps(exits, indent=2))
        (out / "config.json").write_text(json.dumps(c, indent=2))
        (out / "state.json").write_text(
            json.dumps(
                {
                    "bytes": size,
                    "commitment": commit,
                    "interval": "monotonic dispatch through full response; reference check excluded",
                }
            )
        )
except BaseException as e:
    (out / "failure.txt").write_text(str(e))
    raise
