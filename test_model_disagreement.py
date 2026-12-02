"""Run with python -m unittest -v test_model_disagreement."""
import unittest
from model_disagreement import evaluate_model_disagreement, REQUIRED_MODELS


class TestDisagreement(unittest.TestCase):
    # Keep the test inputs explicit so each rejection rule is easy to see.
    def check(self, values, flow, **kwargs):
        return evaluate_model_disagreement(dict(zip(REQUIRED_MODELS, values)), flow, **kwargs)

    def test_agreement(self):
        self.assertTrue(self.check([4000, 4010, 3990], 3000)["accepted"])

    def test_large_spread(self):
        self.assertFalse(self.check([4000, 4500, 3500], 2000)["accepted"])

    def test_boundary(self):
        result = self.check([4000, 4010, 3990], 3990)
        self.assertTrue(result["boundary_disagreement"])
        self.assertFalse(result["accepted"])

    def test_status(self):
        result = self.check([4000, 4010, 3990], 3400)
        self.assertTrue(result["status_disagreement"])
        self.assertFalse(result["accepted"])

    def test_missing(self):
        self.assertFalse(self.check([4000, 4000], 3000)["accepted"])

    def test_invalid(self):
        for bad in (float("nan"), float("inf"), 0, -1):
            self.assertFalse(self.check([4000, 4000, bad], 3000)["accepted"])

    def test_invalid_flow(self):
        self.assertFalse(self.check([4000]*3, -1)["accepted"])

    def test_exact_threshold(self):
        self.assertTrue(self.check([3900, 4000, 4100], 2000, relative_threshold=5)["accepted"])


if __name__ == "__main__":
    unittest.main()
