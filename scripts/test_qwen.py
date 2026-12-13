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


if __name__ == "__main__":
    unittest.main()
