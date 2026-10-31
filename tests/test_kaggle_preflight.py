"""Offline tests for conservative Kaggle hardware planning gates."""
from copy import deepcopy
import unittest
from tools.kaggle_preflight import GIB, evaluate_report


class KagglePreflightTests(unittest.TestCase):
    def report(self):
        return {
            "kaggle_working_directory": True, "system": "Linux",
            "python_version": [3, 12, 0], "cuda_available": True,
            "torch_cuda_version": "12.4", "working_disk_free_bytes": 12 * GIB,
            "gpus": [{"name": "T4", "total_bytes": 16 * GIB, "free_bytes": 12 * GIB}],
        }

    def test_candidate_gpu(self):
        self.assertEqual(evaluate_report(self.report()), [])

    def test_no_local_inference_candidate(self):
        report = self.report()
        report.update(kaggle_working_directory=False, system="Windows", cuda_available=False)
        self.assertGreaterEqual(len(evaluate_report(report)), 3)

    def test_two_small_gpus_are_not_pooled(self):
        report = self.report()
        report["gpus"] = [{"total_bytes": 4 * GIB, "free_bytes": 4 * GIB}] * 2
        self.assertTrue(any("one GPU" in reason for reason in evaluate_report(report)))

    def test_insufficient_free_vram(self):
        report = self.report()
        report["gpus"][0]["free_bytes"] = 4 * GIB
        self.assertTrue(evaluate_report(report))

    def test_unknown_versions_and_invalid_values_fail_closed(self):
        for changes in ({"python_version": [3, 13]}, {"working_disk_free_bytes": float("nan")},
                        {"gpus": []}, {"gpus": [{"total_bytes": float("nan"), "free_bytes": 12 * GIB}]}):
            report = self.report()
            report.update(changes)
            self.assertTrue(evaluate_report(report))

    def test_insufficient_disk(self):
        report = self.report()
        report["working_disk_free_bytes"] = GIB
        self.assertTrue(any("disk" in reason for reason in evaluate_report(report)))


if __name__ == "__main__":
    unittest.main()
