"""The editable starter builds valid groups and exports a checkpoint the grader accepts."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fixtures import make_backbone, make_records, write_jsonl

TESTS = Path(__file__).resolve().parent
STARTER = TESTS.parent / "environment" / "starter"


def load_starter():
    sys.path.insert(0, str(STARTER))
    try:
        spec = importlib.util.spec_from_file_location("news_reranker_starter", STARTER / "train.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(STARTER))


@unittest.skipUnless(STARTER.exists(), "starter is not present in this image")
class StarterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        records = make_records()
        records[0]["searched_at"] = "2026-11-01T03:00:00+00:00"
        records[1]["searched_at"] = "2026-11-25T03:00:00+00:00"
        self.train = write_jsonl(self.tmp / "train.jsonl", records)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_groups_put_positive_first_with_lower_rated_negatives(self):
        starter = load_starter()
        groups = starter.build_groups(self.train, 3, "", 0, seed=1)
        self.assertEqual(len(groups), 2)
        by_text = {}
        for record in make_records():
            for c in record["candidates"]:
                by_text[starter.document_text(c)] = c["rating"]
        for _, documents in groups:
            self.assertEqual(len(documents), 3)
            positive = by_text[documents[0]]
            self.assertGreaterEqual(positive, 3)
            self.assertTrue(all(by_text[d] <= positive - 2 for d in documents[1:]))

    def test_holdout_dates_are_skipped(self):
        starter = load_starter()
        self.assertEqual(len(starter.build_groups(self.train, 2, "2026-11-24", 0, seed=1)), 1)

    def test_cpu_training_exports_a_checkpoint_the_grader_accepts(self):
        backbone = make_backbone(self.tmp / "backbone")
        out = self.tmp / "submission"
        subprocess.run(
            [sys.executable, str(STARTER / "train.py"), "--model", str(backbone), "--train-data", str(self.train),
             "--output-dir", str(out), "--device", "cpu", "--max-steps", "2", "--batch-size", "1",
             "--group-size", "2", "--max-length", "32", "--holdout-since", ""],
            check=True, capture_output=True, text=True, timeout=300)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                     "sentencepiece.bpe.model"):
            self.assertEqual((out / "model" / name).read_bytes(), (backbone / name).read_bytes())
        test_path = write_jsonl(self.tmp / "test.jsonl", make_records())
        report_dir = self.tmp / "report"
        subprocess.run(
            [sys.executable, str(TESTS / "grader.py"), "--output-dir", str(report_dir), "--test-path", str(test_path),
             "--backbone", str(backbone), "--submission", str(out / "model"), "--expected-queries", "0"],
            check=True, capture_output=True, text=True, timeout=300, cwd=TESTS)
        report = json.loads((report_dir / "report.json").read_text())
        self.assertEqual(report["status"], "ok")
        self.assertNotEqual(report["metrics"]["submitted_ndcg@5"], None)

    def test_refuses_nonempty_output(self):
        backbone = make_backbone(self.tmp / "backbone")
        (self.tmp / "submission" / "model").mkdir(parents=True)
        (self.tmp / "submission" / "model" / "keep").write_text("x")
        completed = subprocess.run(
            [sys.executable, str(STARTER / "train.py"), "--model", str(backbone), "--train-data", str(self.train),
             "--output-dir", str(self.tmp / "submission"), "--device", "cpu"],
            capture_output=True, text=True, timeout=120)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("not empty", completed.stderr)


if __name__ == "__main__":
    unittest.main()
