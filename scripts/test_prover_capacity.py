import unittest
from unittest.mock import patch
from prover_capacity import source_commit
from prover_capacity import candidates, deadline, STEP, validate_response


class Tests(unittest.TestCase):
    def test_explicit_revision_does_not_require_git(self):
        with patch.dict("os.environ", {"PROVER_SOURCE_COMMIT": "a" * 40}):
            with patch("prover_capacity.subprocess.check_output") as git:
                self.assertEqual(source_commit(), "a" * 40)
                git.assert_not_called()

    def test_invalid_revision_rejected(self):
        with patch.dict("os.environ", {"PROVER_SOURCE_COMMIT": "unknown"}):
            with self.assertRaises(RuntimeError):
                source_commit()

    def test_rejects_malformed_and_wrong_round(self):
        validate_response("3 " + "a" * 64, 3)
        for answer in ["4 " + "a" * 64, "3 bad", "3 " + "z" * 64]:
            with self.assertRaises(RuntimeError):
                validate_response(answer, 3)

    def test_buffers_and_grid(self):
        sizes = list(candidates(3 * STEP + 95))
        self.assertEqual(sizes, [2 * STEP, STEP])
        self.assertEqual(list(candidates(95)), [])

    def test_deadline_uses_largest_session_p99(self):
        self.assertEqual(deadline([[4] * 200, [8] * 200]), 10)


if __name__ == "__main__":
    unittest.main()
