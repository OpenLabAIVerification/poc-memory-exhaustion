import json
import pathlib
import random
import tempfile
import unittest

import qwen


class WorkloadTests(unittest.TestCase):
    def test_model_manifests(self):
        a = qwen.model_manifest("Qwen/Qwen2.5-7B-Instruct")
        b = qwen.model_manifest("Qwen/Qwen2.5-32B-Instruct")
        self.assertNotEqual(a, b)
        self.assertEqual(a, qwen.model_manifest("Qwen/Qwen2.5-7B-Instruct"))

    def test_corpus(self):
        rows = qwen.corpus()
        self.assertEqual(len(rows), 200)
        for category in [
            "arithmetic",
            "reasoning",
            "code",
            "summarization",
            "extraction",
        ]:
            self.assertEqual(sum(r["category"] == category for r in rows), 40)

    def test_equality(self):
        a = [dict(id="x", tokens=[1, 2], stop="stop")]
        self.assertEqual(qwen.compare(a, a), [])
        self.assertEqual(
            qwen.compare(a, [dict(id="x", tokens=[1, 3], stop="stop")])[0][
                "first_different_token"
            ],
            1,
        )

    def test_length_and_identity(self):
        a = [dict(id="x", tokens=[1, 2], stop="stop")]
        self.assertEqual(
            qwen.compare(a, [dict(id="x", tokens=[1], stop="stop")])[0][
                "first_different_token"
            ],
            1,
        )
        with self.assertRaises(ValueError):
            qwen.compare(a, [])


class SizingTests(unittest.TestCase):
    def test_residual_rounds_down(self):
        self.assertEqual(qwen.plan_state_bytes(1000, 800, 100), 672)
        self.assertEqual(qwen.plan_state_bytes(1000, 800, 0), 800)

    def test_explicit_fits(self):
        self.assertEqual(qwen.plan_state_bytes(1000, 800, 100, 640), 640)

    def test_explicit_too_large(self):
        with self.assertRaises(ValueError):
            qwen.plan_state_bytes(1000, 800, 100, 704)

    def test_explicit_multiple_of_32(self):
        with self.assertRaises(ValueError):
            qwen.plan_state_bytes(1000, 800, 100, 33)

    def test_no_residual(self):
        with self.assertRaises(ValueError):
            qwen.plan_state_bytes(1000, 100, 100)

    def test_coverage(self):
        report = qwen.coverage(600, 1000, 200)
        self.assertEqual(report["unverified_bytes"], 200)
        self.assertAlmostEqual(report["state_fraction_total"], 0.6)


class LatencyTests(unittest.TestCase):
    def test_nearest_rank(self):
        values = list(range(1, 101))
        self.assertEqual(qwen.p99(values), 99)
        self.assertEqual(qwen.p50(values), 50)
        self.assertEqual(qwen.p99([7]), 7)
        with self.assertRaises(ValueError):
            qwen.p99([])

    def test_jitter_bounds(self):
        rng = random.Random(0)
        values = [qwen.next_interval(rng, 2.0, 0.5) for _ in range(1000)]
        self.assertTrue(all(1.0 <= v <= 3.0 for v in values))
        self.assertGreater(max(values), 2.9)
        self.assertLess(min(values), 1.1)

    def test_jitter_validation(self):
        with self.assertRaises(ValueError):
            qwen.next_interval(random.Random(0), 1.0, 1.0)


class ConfigTests(unittest.TestCase):
    def write(self, overrides):
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(overrides, handle)
        handle.close()
        self.addCleanup(pathlib.Path(handle.name).unlink)
        return handle.name

    def test_defaults(self):
        config = qwen.load_config(self.write({"model": "m"}))
        self.assertIsNone(config["state_bytes"])
        self.assertEqual(config["reserve_bytes"], 3 * 1024**3)
        self.assertEqual(config["calibration"]["blocks"], 3)

    def test_state_validation(self):
        with self.assertRaises(ValueError):
            qwen.load_config(self.write({"model": "m", "state_bytes": 33}))
        config = qwen.load_config(self.write({"model": "m", "state_bytes": 64}))
        self.assertEqual(config["state_bytes"], 64)

    def test_jitter_validation(self):
        with self.assertRaises(ValueError):
            qwen.load_config(self.write({"model": "m", "challenge_jitter_fraction": 1}))

    def test_spot_check_validation(self):
        with self.assertRaises(ValueError):
            qwen.load_config(self.write({"model": "m", "cpu_spot_checks": 0}))

    def test_calibration_validation(self):
        with self.assertRaises(ValueError):
            qwen.load_config(
                self.write({"model": "m", "calibration": {"multiplier": 1.0}})
            )

    def test_deadline_file(self):
        record = {
            "deadline_ns": 123,
            "state_bytes": 640,
            "model": "m",
            "revision": "r",
        }
        path = self.write(record)
        config = {"deadline_ns": None, "deadline_file": path, "model": "m"}
        deadline, source = qwen.resolve_deadline(
            config, 640, {"revision": "r"}
        )
        self.assertEqual((deadline, source), (123, path))
        with self.assertRaises(RuntimeError):
            qwen.resolve_deadline(config, 672, {"revision": "r"})


if __name__ == "__main__":
    unittest.main()
