import unittest
import tempfile
import pathlib
import sys
import queue
import subprocess
from unittest.mock import patch
import lockdown
from qwen import start, receive
from lockdown import stop
from lockdown import p99, passing, tokens


class ScoringTests(unittest.TestCase):
    def test_cli_summary(self):
        with tempfile.TemporaryDirectory() as d:
            result = subprocess.run(
                [
                    sys.executable,
                    str(pathlib.Path(lockdown.__file__).resolve()),
                    "summary",
                    d,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("incomplete", result.stdout)

    def test_cli_run_dispatch(self):
        with (
            patch.object(sys, "argv", ["lockdown.py", "run", "configs/lockdown.json"]),
            patch.object(lockdown, "run") as run,
        ):
            lockdown.main()
            run.assert_called_once_with("configs/lockdown.json", paced=False)

    def test_cli_pace_dispatch(self):
        with (
            patch.object(sys, "argv", ["lockdown.py", "pace", "configs/lockdown.json"]),
            patch.object(lockdown, "run") as run,
        ):
            lockdown.main()
            run.assert_called_once_with("configs/lockdown.json", paced=True)

    def test_candidate_selection(self):
        rows = [
            dict(phase="search", passed=True, tokens_per_s=10, pause_ms=0.25),
            dict(phase="search", passed=True, tokens_per_s=20, pause_ms=2),
            dict(phase="search", passed=False, tokens_per_s=100, pause_ms=0),
        ]
        self.assertEqual(lockdown.select_candidate(rows)["pause_ms"], 2)
        self.assertIsNone(lockdown.select_candidate([rows[-1]]))

    def test_paired_rate(self):
        self.assertEqual(
            lockdown.paired_rate(
                dict(tokens=100, elapsed_s=1), dict(tokens=100, elapsed_s=3)
            ),
            50,
        )

    def test_writer(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "rounds.jsonl"
            writer = lockdown.RoundWriter(p)
            row = {"round": 0}
            writer.add(row)
            row["round"] = 7
            writer.close()
            writer.close()
            import json

            self.assertEqual(json.loads(p.read_text()), {"round": 0})

    def test_writer_error(self):
        with tempfile.TemporaryDirectory() as d:
            writer = lockdown.RoundWriter(pathlib.Path(d))
            writer.thread.join(timeout=3)
            with self.assertRaises(RuntimeError):
                writer.close()

    def test_confirmation(self):
        rows = [dict(phase="confirmation", seed=i, passed=True) for i in [0, 1, 2]]
        self.assertEqual(lockdown.pacing_verdict({}, rows, [0, 1, 2]), "confirmed")
        rows[1]["passed"] = False
        self.assertEqual(lockdown.pacing_verdict({}, rows, [0, 1, 2]), "unconfirmed")
        self.assertEqual(lockdown.pacing_verdict({}, [], [0, 1, 2]), "unconfirmed")

    def test_pause_validation(self):
        self.assertIn(0.25, lockdown.pause_values({}))
        for value in [[], [-1], [float("nan")], [True], ["1"]]:
            with self.assertRaises(ValueError):
                lockdown.pause_values({"pacing": {"pause_ms": value}})

    def test_percentile(self):
        self.assertEqual(p99(list(range(1, 201))), 198)
        with self.assertRaises(ValueError):
            p99([])

    def test_deadlines(self):
        self.assertTrue(passing([{"correct": True, "elapsed_ns": 100}], 100))
        self.assertFalse(passing([{"correct": True, "elapsed_ns": 101}], 100))
        self.assertFalse(passing([{"correct": False, "elapsed_ns": 1}], 100))
        self.assertFalse(passing([], 100))
        self.assertFalse(passing([{"elapsed_ns": 1}], 100))

    def test_protocol_and_timeout(self):
        with tempfile.TemporaryDirectory() as d:
            w = start(
                [
                    sys.executable,
                    "-u",
                    "-c",
                    'import sys; print("READY"); [print(line.strip(),flush=True) for line in sys.stdin]',
                ],
                pathlib.Path(d) / "worker.log",
            )
            try:
                self.assertEqual(receive(w, 3), "READY")
                w[0].stdin.write("7 nonce\n")
                w[0].stdin.flush()
                self.assertEqual(receive(w, 3), "7 nonce")
                with self.assertRaises(queue.Empty):
                    receive(w, 0.01)
            finally:
                stop(w)

    def test_token_count(self):
        self.assertEqual(tokens(dict(microbatch=4, accumulation=4, sequence=512)), 8176)

    def test_offload_values(self):
        self.assertEqual(lockdown.offload_values({}), [None])
        self.assertEqual(lockdown.offload_values({"offloaded_bytes": 32}), [32])
        self.assertEqual(
            lockdown.offload_values({"offload_bytes": [1024, 2048]}), [1024, 2048]
        )
        for value in [[], [0], [-32], [33], ["32"], [True], 1024]:
            with self.assertRaises(ValueError):
                lockdown.offload_values({"offload_bytes": value})

    def test_worker_args(self):
        self.assertEqual(
            lockdown.worker_args("s.bin", "ab" * 32, "resident", 64, 0),
            ["target/h100-worker", "s.bin", "ab" * 32, "resident", "64", "0"],
        )
        self.assertEqual(
            lockdown.worker_args("s.bin", "ab" * 32, "resident", 64, 0, 32),
            ["target/h100-worker", "s.bin", "ab" * 32, "partial", "64", "0", "32"],
        )
        with self.assertRaises(ValueError):
            lockdown.worker_args("s.bin", "ab" * 32, "cpu", 64, 0)

    def test_candidate_retains_offload(self):
        rows = [
            dict(phase="search", passed=True, tokens_per_s=10, offload_bytes=32),
            dict(phase="search", passed=True, tokens_per_s=20, offload_bytes=64),
        ]
        self.assertEqual(lockdown.select_candidate(rows)["offload_bytes"], 64)


if __name__ == "__main__":
    unittest.main()
