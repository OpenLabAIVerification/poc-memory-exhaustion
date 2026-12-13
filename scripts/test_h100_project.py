import contextlib
import io
import json
import pathlib
import subprocess
import tempfile
import unittest
from h100_project import summarize, ROOT


class SummaryTests(unittest.TestCase):
    def fixture(self, rows):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = pathlib.Path(tmp.name)
        (p / "config.json").write_text(
            json.dumps(
                dict(
                    state_bytes=64,
                    deadline_ms=120000,
                    policies=["cpu-only"],
                    measured_rounds=1,
                )
            )
        )
        (p / "rounds.json").write_text(json.dumps(rows))
        return p

    def test_complete_excludes_warmup(self):
        p = self.fixture(
            [
                dict(policy="cpu-only", warmup=True),
                dict(
                    policy="cpu-only",
                    warmup=False,
                    elapsed_ns=1000000,
                    correct=True,
                    accepted=True,
                ),
            ]
        )
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertTrue(summarize(p))
        self.assertIn("n=1", out.getvalue())
        self.assertIn("1.000", out.getvalue())

    def test_partial_and_warmup_only(self):
        for rows in [[], [dict(policy="cpu-only", warmup=True)]]:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(summarize(self.fixture(rows)))

    def test_malformed(self):
        p = self.fixture([])
        (p / "rounds.json").write_text("{")
        with self.assertRaises(ValueError):
            summarize(p)

    def test_cpu_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            state = p / "state.bin"
            subprocess.run(
                [
                    str(ROOT / "target/release/memory-poc"),
                    "gpu-setup",
                    "8",
                    "00" * 32,
                    str(state),
                ],
                check=True,
                capture_output=True,
            )
            c = dict(
                state=str(state),
                state_bytes=256,
                rust_worker=str(ROOT / "target/release/memory-poc"),
                cuda_worker="not-used",
                policies=["cpu-only"],
                results=str(p / "run"),
                warmup_rounds=1,
                measured_rounds=1,
                deadline_ms=10000,
                setup_timeout_s=10,
                reference_timeout_s=10,
            )
            cfg = p / "config.json"
            cfg.write_text(json.dumps(c))
            subprocess.run(
                ["python3", str(ROOT / "scripts/h100.py"), str(cfg)],
                cwd=ROOT,
                check=True,
                capture_output=True,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(summarize(p / "run"))


if __name__ == "__main__":
    unittest.main()
