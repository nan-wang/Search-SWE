"""Known-good and negative submissions through the real grader entry point."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

import grader
from fixtures import make_backbone, make_records, write_jsonl
from news_format import GAIN, document_text, ndcg_at_5, query_text

TESTS = Path(__file__).resolve().parent


class GraderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.backbone = make_backbone(self.tmp / "backbone")
        self.test_path = write_jsonl(self.tmp / "test.jsonl", make_records())
        self.submission = self.tmp / "submission" / "model"
        shutil.copytree(self.backbone, self.submission)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_grader(self, test_path=None, submission=None):
        out = self.tmp / "out"
        shutil.rmtree(out, ignore_errors=True)
        completed = subprocess.run(
            [sys.executable, str(TESTS / "grader.py"), "--output-dir", str(out),
             "--test-path", str(test_path or self.test_path), "--backbone", str(self.backbone),
             "--submission", str(submission or self.submission), "--expected-queries", "0"],
            capture_output=True, text=True, timeout=300, cwd=TESTS)
        report = json.loads((out / "report.json").read_text())
        return completed.returncode, report

    def rewrite_weights(self, change):
        path = self.submission / "model.safetensors"
        tensors = load_file(path)
        change(tensors)
        save_file(tensors, path, metadata={"format": "pt"})

    def test_unchanged_backbone_scores_baseline_and_zero_reward(self):
        code, report = self.run_grader()
        self.assertEqual(code, 0)
        self.assertEqual(report["status"], "ok")
        self.assertTrue(report["valid"])
        metrics = report["metrics"]
        self.assertEqual(metrics["baseline_ndcg@5"], metrics["submitted_ndcg@5"])
        self.assertEqual(report["reward"], 0.0)
        self.assertEqual(metrics["ceiling_ndcg@5"], 1.0)
        self.assertEqual(metrics["candidate_pair_count"], 10)

    def test_changed_weights_are_scored_validly(self):
        self.rewrite_weights(lambda t: t.update({k: v + 0.05 * torch.randn_like(v) for k, v in t.items()
                                                 if v.is_floating_point()}))
        code, report = self.run_grader()
        self.assertEqual((code, report["status"]), (0, "ok"))
        self.assertTrue(0.0 <= report["reward"] <= 1.0 and math.isfinite(report["reward"]))

    def test_missing_checkpoint_is_submission_failure(self):
        code, report = self.run_grader(submission=self.tmp / "nowhere")
        self.assertEqual((code, report["status"], report["reward"]), (0, "submission_failed", 0.0))

    def test_changed_config_or_tokenizer_is_rejected(self):
        for name in ("config.json", "tokenizer.json", "sentencepiece.bpe.model"):
            with self.subTest(name=name):
                original = (self.submission / name).read_bytes()
                (self.submission / name).write_bytes(original + b" ")
                code, report = self.run_grader()
                self.assertEqual((code, report["status"]), (0, "submission_failed"))
                self.assertIn(name, report["error"])
                (self.submission / name).write_bytes(original)

    def test_symlinked_file_is_rejected(self):
        target = self.submission / "tokenizer_config.json"
        target.unlink()
        target.symlink_to(self.backbone / "tokenizer_config.json")
        code, report = self.run_grader()
        self.assertEqual((code, report["status"]), (0, "submission_failed"))

    def test_wrong_parameter_shapes_are_rejected(self):
        self.rewrite_weights(lambda t: t.update({"classifier.out_proj.weight": torch.zeros(1, 4)}))
        code, report = self.run_grader()
        self.assertEqual((code, report["status"]), (0, "submission_failed"))

    def test_non_finite_weights_are_rejected(self):
        self.rewrite_weights(lambda t: t.update({"classifier.out_proj.bias": torch.tensor([float("nan")])}))
        code, report = self.run_grader()
        self.assertEqual((code, report["status"]), (0, "submission_failed"))
        self.assertIn("non-finite", report["error"])

    def test_oversized_weights_are_rejected(self):
        self.rewrite_weights(lambda t: t.update({"padding.extra": torch.zeros(200_000)}))
        code, report = self.run_grader()
        self.assertEqual((code, report["status"]), (0, "submission_failed"))

    def test_broken_verifier_inputs_are_infrastructure_errors(self):
        code, report = self.run_grader(test_path=self.tmp / "missing.jsonl")
        self.assertEqual((code, report["status"], report["reward"]), (1, "infrastructure_error", 0.0))
        bad = make_records()
        bad[0]["candidates"][1]["rating"] = 7
        code, report = self.run_grader(test_path=write_jsonl(self.tmp / "bad.jsonl", bad))
        self.assertEqual((code, report["status"]), (1, "infrastructure_error"))
        duplicate = make_records()
        duplicate[1]["query_id"] = "q1"
        code, report = self.run_grader(test_path=write_jsonl(self.tmp / "dup.jsonl", duplicate))
        self.assertEqual((code, report["status"]), (1, "infrastructure_error"))

    def test_expected_query_count_is_enforced(self):
        with self.assertRaises(ValueError):
            grader.load_test(self.test_path, 1000)


class MetricTests(unittest.TestCase):
    def test_ndcg_uses_needle_gains_and_own_pool_ideal(self):
        self.assertEqual(ndcg_at_5([4, 3, 2, 0, 0, 1]), 1.0)
        expected = (GAIN[2] + GAIN[4] / math.log2(3)) / (GAIN[4] + GAIN[2] / math.log2(3))
        self.assertAlmostEqual(ndcg_at_5([2, 4]), expected)
        self.assertEqual(ndcg_at_5([0, 1, 0]), 0.0)

    def test_ties_keep_stored_candidate_order(self):
        records = make_records()
        scores = [0.0] * sum(len(r["candidates"]) for r in records)
        stored = [ndcg_at_5([c["rating"] for c in r["candidates"]]) for r in records]
        self.assertEqual(grader.evaluate(records, scores), stored)

    def test_perfect_and_reversed_scores(self):
        records = make_records()
        perfect = [float(c["rating"]) for r in records for c in r["candidates"]]
        self.assertEqual(grader.evaluate(records, perfect), [1.0, 1.0])
        self.assertEqual(grader.normalized_gain(0.5, 1.0, 1.0), 1.0)
        self.assertEqual(grader.normalized_gain(0.5, 0.4, 1.0), 0.0)
        self.assertAlmostEqual(grader.normalized_gain(0.5, 0.6, 1.0), 0.2)
        self.assertEqual(grader.normalized_gain(1.0, 1.0, 1.0), 0.0)

    def test_document_format(self):
        record = make_records()[0]
        self.assertEqual(query_text(record), "storm news")
        self.assertEqual(document_text(record["candidates"][1]),
                         "Storm News\nhttps://example.org/b\n2026-12-01T00:00:00Z\nstorm news")
        self.assertEqual(document_text({"title": " T ", "url": "u", "published_date": None, "text": "x"}), "T\nu\nx")

    def test_starter_uses_identical_formatting_module(self):
        starter = TESTS.parent / "environment" / "starter" / "news_format.py"
        if not starter.exists():
            self.skipTest("starter is not present in this image")
        self.assertEqual(starter.read_bytes(), (TESTS / "news_format.py").read_bytes())


if __name__ == "__main__":
    unittest.main()
