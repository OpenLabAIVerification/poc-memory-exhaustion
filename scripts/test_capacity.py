import unittest
import tempfile
import pathlib
from unittest.mock import patch
import capacity


class CapacityTests(unittest.TestCase):
    def test_resource_requests(self):
        smoke = capacity.resource_flags(True)
        full = capacity.resource_flags(False)
        self.assertIn("--mem=16G", smoke)
        self.assertIn("--time=01:00:00", smoke)
        self.assertIn("--cpus-per-task=2", smoke)
        self.assertIn("--mem=256G", full)
        self.assertIn("--time=12:00:00", full)
        self.assertIn("--time=00:20:00", capacity.resource_flags(True, "00:20:00"))
        self.assertIn("--mem=300G", capacity.resource_flags(False, memory="300G"))

    def test_sizing(self):
        g = 1024**3
        size = capacity.sizing(92 * g, 2 * g)
        self.assertLessEqual(size + 96 + 2 * g, 92 * g)
        self.assertEqual(size % (1024**2), 0)
        self.assertGreater(
            capacity.sizing(92 * g, 4 * g), capacity.sizing(92 * g, 8 * g)
        )
        with self.assertRaises(ValueError):
            capacity.sizing(g, 2 * g)

    def test_fixed_state_points(self):
        self.assertEqual(
            capacity.experiment_points(
                {"fixed_state": True, "remaining_gib": [8, 4, 2]}, [100, 50, 25]
            ),
            [("fixed", 100)],
        )
        self.assertEqual(
            capacity.experiment_points({"remaining_gib": [8, 4]}, [100, 50]),
            [(8, 100), (4, 50)],
        )

    def test_source_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            for name in ["scripts", "src", "cuda", "configs"]:
                (root / name).mkdir()
            for name in ["Cargo.toml", "Cargo.lock"]:
                (root / name).write_text("test")
            with patch.object(capacity, "ROOT", root):
                before = capacity.sources()
                (root / "src/example.rs").write_text("changed")
                self.assertNotEqual(before, capacity.sources())


if __name__ == "__main__":
    unittest.main()
