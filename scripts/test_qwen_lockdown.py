import unittest
from unittest.mock import patch
from qwen_lockdown import build_preflight
from qwen_lockdown import budget_check, estimate, GIB
from lockdown import select_candidate, pacing_verdict, tokens


class QwenLockdownTests(unittest.TestCase):
    def test_missing_ninja_fails_before_deepspeed_import(self):
        with patch("qwen_lockdown.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Ninja missing"):
                build_preflight()

    def test_job_limit_takes_precedence(self):
        with self.assertRaises(RuntimeError):
            budget_check(200, 1000, 256, 100)
        self.assertEqual(budget_check(200, 1000, 300, 50), 250)

    def test_estimate_counts_state_and_weights(self):
        c = {"training": {"estimated_parameters": 100}}
        self.assertEqual(
            estimate(c, 1000)["required_host_bytes"],
            max(2000 + 8 * GIB, 400 + 1000 + 32 * GIB),
        )

    def test_accumulation_preserves_tokens(self):
        self.assertEqual(
            {
                tokens({"microbatch": m, "accumulation": 4 // m, "sequence": 512})
                for m in [1, 2, 4]
            },
            {2044},
        )

    def test_failed_search_has_no_throughput(self):
        bad = {"phase": "search", "passed": False, "error": "OOM"}
        good = {"phase": "search", "passed": True, "tokens_per_s": 4, "microbatch": 2}
        self.assertIs(select_candidate([bad, good]), good)
        self.assertIsNone(select_candidate([bad]))

    def test_failed_confirmation_is_unconfirmed(self):
        self.assertEqual(
            pacing_verdict(
                {"microbatch": 1},
                [{"phase": "confirmation", "seed": 0, "passed": False}],
                [0],
            ),
            "unconfirmed",
        )


if __name__ == "__main__":
    unittest.main()
