"""Resident-prover capacity search. Observed occupancy, not attestation."""

import argparse
import os
import hashlib
import pathlib
import secrets
import subprocess
import tempfile
import time
import uuid
import shutil
import signal
import re
from qwen import ROOT, save, start, receive
from lockdown import stop, p99

STEP = 16 * 1024**2


def source_commit():
    revision = os.environ.get("PROVER_SOURCE_COMMIT")
    if revision is None:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise RuntimeError("invalid source commit; provide a full Git revision")
    return revision


def validate_response(answer, index):
    if not re.fullmatch(str(index) + r" [0-9a-f]{64}", answer):
        raise RuntimeError("malformed response or wrong round")


def candidates(free):
    return range((free - 96) // STEP * STEP, 0, -STEP)


def deadline(sessions):
    return __import__("math").ceil(1.25 * max(p99(s) for s in sessions))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-state-mib", type=int)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.max_state_mib is not None and a.max_state_mib < 16:
        p.error("--max-state-mib must be at least 16")
    out = ROOT / "results" / ("prover-capacity-" + uuid.uuid4().hex[:12])
    out.mkdir(parents=True)
    reports = []
    active = []
    observations = []
    seed = "0" * 64

    def terminate(signum, frame):
        raise KeyboardInterrupt("termination requested")

    signal.signal(signal.SIGTERM, terminate)

    def launch(state, size, commit, policy="resident", cpu=False):
        cmd = (
            ["target/release/memory-poc", "gpu-cpu-worker", str(state), str(size)]
            if cpu
            else ["target/h100-worker", str(state), commit, policy, str(size), "0"]
        )
        log = out / (uuid.uuid4().hex + ".stderr")
        save(
            log.with_suffix(".command.json"),
            {
                "command": [
                    part if part != str(state) else "[ephemeral-state]" for part in cmd
                ]
            },
        )
        w = start(cmd, log)
        active.append(w)
        if receive(w, 1800) != f"READY {size} {commit}":
            raise RuntimeError("READY mismatch")
        observations.append(
            {
                "state_bytes": size,
                "policy": "cpu-reference" if cpu else policy,
                "log": log.name,
                "observed_counters": log.read_text(errors="replace"),
            }
        )
        save(out / "memory-observations.json", observations)
        return w

    def close(w):
        stop(w)
        active.remove(w)
        log = pathlib.Path(w[2].name)
        save(
            log.with_suffix(".exit.json"),
            {
                "exit_code": w[0].returncode,
                "last_lines": log.read_text(errors="replace").splitlines()[-30:],
            },
        )

    def rounds(w, count, warmups, limit=None):
        rows = []
        for i in range(count + warmups):
            nonce = secrets.token_hex(32)
            begin = time.monotonic_ns()
            w[0].stdin.write(f"{i} {nonce}\n")
            w[0].stdin.flush()
            answer = receive(w, 30)
            elapsed = time.monotonic_ns() - begin
            validate_response(answer, i)
            rows.append(
                dict(
                    round=i,
                    nonce=nonce,
                    response=answer,
                    elapsed_ns=elapsed,
                    warmup=i < warmups,
                    ontime=limit is None or elapsed <= limit,
                )
            )
        return rows

    def replay(state, size, commit, rows, cpu=False):
        w = launch(state, size, commit, cpu=cpu)
        try:
            for r in rows:
                w[0].stdin.write(f"{r['round']} {r['nonce']}\n")
                w[0].stdin.flush()
                r["correct"] = receive(w, 1800) == r["response"]
                if not r["correct"]:
                    raise RuntimeError("reference mismatch")
        finally:
            close(w)

    try:
        subprocess.run(["cargo", "build", "--release"], check=True)
        subprocess.run(["bash", "scripts/build_cuda.sh"], check=True)
        info = subprocess.check_output(["target/h100-worker", "--inspect"], text=True)
        (out / "device.txt").write_text(info)
        free = int(re.search(r"free_bytes=(\d+)", info)[1])
        total = int(re.search(r"total_bytes=(\d+)", info)[1])
        save(
            out / "build.json",
            {
                "commit": source_commit(),
                "command": __import__("sys").argv,
                "sources": {
                    str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                    for d in ["src", "cuda", "scripts"]
                    for f in (ROOT / d).glob("*")
                    if f.is_file()
                },
            },
        )
        metadata = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,vbios_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
        )
        save(
            out / "versions.json",
            {
                "device_driver_firmware": metadata.stdout.strip()
                if metadata.returncode == 0
                else "unavailable",
                "python": __import__("sys").version,
                "query_exit_code": metadata.returncode,
            },
        )
        cap = min(
            free,
            (a.max_state_mib or (16 if a.smoke else free // 1024**2)) * 1024**2 + 96,
        )
        maximum = None
        for size in candidates(cap):
            print("Allocation probe", size, flush=True)
            proc = subprocess.run(
                ["target/h100-worker", "--probe", str(size)],
                capture_output=True,
                text=True,
            )
            reports.append(
                {
                    "phase": "allocation",
                    "state_bytes": size,
                    "exit_code": proc.returncode,
                    "output": proc.stdout,
                    "error": proc.stderr,
                }
            )
            save(out / "probes.json", reports)
            if proc.returncode == 0:
                maximum = size
                break
        if maximum is None:
            raise RuntimeError("no allocatable candidate")
        available = next(
            int(x.split()[1]) * 1024
            for x in pathlib.Path("/proc/meminfo").read_text().splitlines()
            if x.startswith("MemAvailable:")
        )
        if (
            available < 2 * maximum + 8 * 1024**3
            or shutil.disk_usage("/dev/shm").free < maximum + 1024**3
        ):
            raise RuntimeError("insufficient host or shared-memory space")
        for line in pathlib.Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                cg = (
                    pathlib.Path("/sys/fs/cgroup") / line.split("::", 1)[1].lstrip("/")
                ).resolve()
                while cg.is_relative_to(pathlib.Path("/sys/fs/cgroup")):
                    if (cg / "memory.max").exists():
                        limit = (cg / "memory.max").read_text().strip()
                        used = int((cg / "memory.current").read_text())
                        if (
                            limit != "max"
                            and int(limit) - used < 2 * maximum + 8 * 1024**3
                        ):
                            raise RuntimeError("insufficient cgroup memory")
                    cg = cg.parent
        with tempfile.TemporaryDirectory(
            prefix="prover-capacity-", dir="/dev/shm"
        ) as tmp:
            state = pathlib.Path(tmp) / "state.bin"
            setup = [
                "target/release/memory-poc",
                "gpu-setup",
                str(maximum // 32),
                seed,
                str(state),
            ]
            result = subprocess.run(setup, check=False)
            save(
                out / "setup.json",
                {
                    "command": [
                        "target/release/memory-poc",
                        "gpu-setup",
                        str(maximum // 32),
                        seed,
                        "[ephemeral-state]",
                    ],
                    "exit_code": result.returncode,
                },
            )
            result.check_returncode()

            def commitment(size):
                print("Hashing prefix", size, flush=True)
                h = hashlib.sha256()
                with state.open("rb") as f:
                    remaining = size
                    while remaining:
                        b = f.read(min(remaining, 8 * 1024**2))
                        if not b:
                            raise RuntimeError("truncated state")
                        h.update(b)
                        remaining -= len(b)
                return h.hexdigest()

            # The probe can fit while real worker initialization needs slightly more.
            while maximum > 0:
                commit = commitment(maximum)
                try:
                    w = launch(state, maximum, commit)
                    close(w)
                    break
                except Exception as error:
                    save(
                        out / f"initialization-{maximum}-failure.json",
                        {"error": type(error).__name__, "message": str(error)},
                    )
                    for worker in list(active):
                        close(worker)
                    maximum -= STEP
            if maximum <= 0:
                raise RuntimeError("no initialized resident candidate")
            sessions = []
            for session in range(3):
                print("Calibration", session, flush=True)
                w = launch(state, maximum, commit)
                rows = rounds(w, 10 if a.smoke else 200, 2 if a.smoke else 10)
                close(w)
                replay(state, maximum, commit, rows)
                save(out / f"calibration-{session}.json", rows)
                sessions.append([r["elapsed_ns"] for r in rows if not r["warmup"]])
            limit = deadline(sessions)
            save(out / "deadline.json", {"deadline_ns": limit, "frozen": True})
            w = launch(state, maximum, commit)
            hold = rounds(w, 10 if a.smoke else 100, 2 if a.smoke else 10, limit)
            close(w)
            replay(state, maximum, commit, hold)
            save(out / "holdout.json", hold)
            if not all(r["ontime"] for r in hold if not r["warmup"]):
                raise RuntimeError("holdout failed; deadline unchanged")
            selected = None
            for size in range(maximum, 0, -STEP):
                commit = commitment(size)
                allrows = []
                passed = True
                for session in range(3):
                    print("Confirmation", size, session, flush=True)
                    try:
                        w = launch(state, size, commit)
                        rows = rounds(
                            w, 10 if a.smoke else 100, 2 if a.smoke else 10, limit
                        )
                        close(w)
                        replay(state, size, commit, rows)
                        allrows += rows
                        save(out / f"candidate-{size}-{session}.json", rows)
                        passed = passed and all(
                            r["ontime"] for r in rows if not r["warmup"]
                        )
                    except Exception as e:
                        passed = False
                        save(
                            out / f"candidate-{size}-{session}-failure.json",
                            {"error": type(e).__name__, "message": str(e)},
                        )
                    finally:
                        for worker in list(active):
                            close(worker)
                if passed:
                    replay(
                        state,
                        size,
                        commit,
                        secrets.SystemRandom().sample(allrows, min(3, len(allrows))),
                        cpu=True,
                    )
                    selected = {"state_bytes": size, "commitment": commit}
                    save(
                        out / "selection.json",
                        {
                            "selected": selected,
                            "verification": "GPU replay and three CPU spot checks completed",
                            "offload_test": "pending",
                        },
                    )
                    break
            attack = None
            if selected:
                w = launch(
                    state, selected["state_bytes"], selected["commitment"], "offload"
                )
                rows = rounds(w, 10 if a.smoke else 100, 2 if a.smoke else 10, limit)
                close(w)
                replay(state, selected["state_bytes"], selected["commitment"], rows)
                save(out / "offload.json", rows)
                attack = all(r["ontime"] for r in rows if not r["warmup"])
            save(
                out / "summary.json",
                {
                    "status": "complete",
                    "diagnostic": a.smoke,
                    "selected": selected,
                    "deadline_ns": limit,
                    "grid_bytes": STEP,
                    "clock": "time.monotonic_ns",
                    "timed_interval": "dispatch through complete response, excludes reference replay",
                    "total_bytes": total,
                    "confirmation_sample_size": len(
                        [r for r in allrows if not r["warmup"]]
                    )
                    if selected
                    else 0,
                    "confirmation_latency_ns_range": [
                        min(r["elapsed_ns"] for r in allrows if not r["warmup"]),
                        max(r["elapsed_ns"] for r in allrows if not r["warmup"]),
                    ]
                    if selected
                    else None,
                    "offload_passed": attack,
                    "seed": seed,
                    "claim": "largest confirmed passing candidate on tested grid",
                },
            )
    except BaseException as e:
        save(out / "failure.json", {"error": type(e).__name__, "message": str(e)})
        raise
    finally:
        for w in list(active):
            close(w)
        print("Results:", out, flush=True)


if __name__ == "__main__":
    main()
