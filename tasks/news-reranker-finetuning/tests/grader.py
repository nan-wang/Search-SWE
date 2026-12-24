#!/usr/bin/env python3
"""Score a submitted News reranker checkpoint against its unmodified backbone.

Both checkpoints rank exactly the same fixed candidate lists for the hidden
December 2026 queries. Only model weights are read from the submission; no
submitted code is executed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from news_format import GAIN, document_text, ndcg_at_5, query_text

BACKBONE_PATH = Path("/task/models/bge-reranker-base")
SUBMISSION_PATH = Path("/app/submission/model")
TEST_PATH = Path("/task/verifier/test.jsonl")
EXPECTED_TEST_QUERIES = 1000
MAX_LENGTH = 512
BATCH_SIZE = 16
BYTE_IDENTICAL_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
)
WEIGHTS_FILE = "model.safetensors"
MAX_WEIGHTS_RATIO = 1.5


class SubmissionError(Exception):
    """The submitted checkpoint violates the documented interface."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_test(path: Path, expected: int | None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            location = f"{path}:{line_number}"
            query_id = record.get("query_id")
            if not isinstance(query_id, str) or not query_id or query_id in seen:
                raise ValueError(f"{location}: missing or duplicate query_id")
            seen.add(query_id)
            if not query_text(record):
                raise ValueError(f"{location}: empty query")
            candidates = record.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                raise ValueError(f"{location}: no candidates")
            doc_ids = [c.get("doc_id") for c in candidates]
            if len(set(doc_ids)) != len(doc_ids) or not all(isinstance(d, str) and d for d in doc_ids):
                raise ValueError(f"{location}: missing or duplicate doc_id")
            for candidate in candidates:
                rating = candidate.get("rating")
                if isinstance(rating, bool) or rating not in GAIN:
                    raise ValueError(f"{location}: invalid rating {rating!r}")
                if not document_text(candidate):
                    raise ValueError(f"{location}: empty candidate document")
            if ndcg_at_5(sorted((c["rating"] for c in candidates), reverse=True)) != 1.0:
                raise ValueError(f"{location}: candidate pool has no relevant gain")
            records.append(record)
    if expected is not None and len(records) != expected:
        raise ValueError(f"expected {expected} test queries, found {len(records)}")
    if not records:
        raise ValueError("no test queries")
    return records


def check_submission_files(submission: Path, backbone: Path) -> None:
    if not submission.is_dir() or submission.is_symlink():
        raise SubmissionError(f"missing checkpoint directory {submission}")
    for name in (*BYTE_IDENTICAL_FILES, WEIGHTS_FILE):
        target = submission / name
        if target.is_symlink() or not target.is_file():
            raise SubmissionError(f"checkpoint is missing regular file {name}")
    for name in BYTE_IDENTICAL_FILES:
        if sha256(submission / name) != sha256(backbone / name):
            raise SubmissionError(f"{name} differs from the supplied backbone")
    limit = MAX_WEIGHTS_RATIO * (backbone / WEIGHTS_FILE).stat().st_size
    if (submission / WEIGHTS_FILE).stat().st_size > limit:
        raise SubmissionError(f"{WEIGHTS_FILE} is larger than {MAX_WEIGHTS_RATIO}x the backbone weights")


def model_signature(model: Any) -> dict[str, Any]:
    return {
        "class": f"{type(model).__module__}.{type(model).__qualname__}",
        "parameters": [(name, tuple(p.shape)) for name, p in model.named_parameters()],
        "buffers": [(name, tuple(b.shape)) for name, b in model.named_buffers()],
    }


def load_model(path: Path) -> Any:
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
    )
    return model.float()


def score_pairs(model: Any, tokenizer: Any, pairs: list[tuple[str, str]], device: Any, label: str) -> list[float]:
    import torch

    scores: list[float] = []
    model.eval().to(device)
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(pairs), BATCH_SIZE):
            batch = pairs[start : start + BATCH_SIZE]
            encoded = tokenizer(
                [q for q, _ in batch], [d for _, d in batch],
                padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
            )
            logits = model(**{k: v.to(device) for k, v in encoded.items()}).logits
            if logits.ndim != 2 or logits.shape[1] != 1:
                raise SubmissionError(f"model must produce one logit per pair, got {tuple(logits.shape)}")
            scores.extend(float(v) for v in logits[:, 0].float().cpu())
            done = start + len(batch)
            if done % (BATCH_SIZE * 500) == 0 or done == len(pairs):
                print(json.dumps({"model": label, "pairs_scored": done, "pairs_total": len(pairs),
                                  "elapsed_sec": round(time.monotonic() - started, 1)}), flush=True)
    if len(scores) != len(pairs) or not all(math.isfinite(s) for s in scores):
        raise SubmissionError(f"{label} produced missing or non-finite scores")
    return scores


def evaluate(records: list[dict[str, Any]], scores: list[float]) -> list[float]:
    per_query: list[float] = []
    offset = 0
    for record in records:
        candidates = record["candidates"]
        local = scores[offset : offset + len(candidates)]
        offset += len(candidates)
        order = sorted(range(len(candidates)), key=lambda i: -local[i])
        per_query.append(ndcg_at_5([candidates[i]["rating"] for i in order]))
    if offset != len(scores):
        raise RuntimeError("score count does not match candidate count")
    return per_query


def normalized_gain(baseline: float, submitted: float, ceiling: float) -> float:
    values = (baseline, submitted, ceiling)
    if not all(math.isfinite(v) for v in values) or not all(0 <= v <= 1 + 1e-9 for v in values):
        raise ValueError(f"metric out of range: {values}")
    if ceiling <= baseline:
        return 0.0
    return max(0.0, min(1.0, (submitted - baseline) / (ceiling - baseline)))


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def grade(test_path: Path, backbone: Path, submission: Path, expected: int | None) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    records = load_test(test_path, expected)
    for name in (*BYTE_IDENTICAL_FILES, WEIGHTS_FILE):
        if not (backbone / name).is_file():
            raise FileNotFoundError(f"backbone file missing: {name}")
    check_submission_files(submission, backbone)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True, trust_remote_code=False)
    original = load_model(backbone)
    try:
        submitted = load_model(submission)
    except Exception as error:
        raise SubmissionError(f"checkpoint failed to load: {type(error).__name__}: {error}") from error
    if model_signature(submitted) != model_signature(original):
        raise SubmissionError("checkpoint parameters or class differ from the supplied backbone")
    del submitted

    pairs = [(query_text(r), document_text(c)) for r in records for c in r["candidates"]]
    baseline_scores = score_pairs(original, tokenizer, pairs, device, "original")
    del original
    if device.type == "cuda":
        torch.cuda.empty_cache()
    submitted_scores = score_pairs(load_model(submission), tokenizer, pairs, device, "submitted")

    baseline = evaluate(records, baseline_scores)
    result = evaluate(records, submitted_scores)
    ceiling = [ndcg_at_5(sorted((c["rating"] for c in r["candidates"]), reverse=True)) for r in records]
    b, s, c = mean(baseline), mean(result), mean(ceiling)
    by_domain: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for record, x, y in zip(records, baseline, result):
        by_domain[str(record.get("topical_domain"))].append((x, y))
    return {
        "status": "ok",
        "valid": True,
        "reward": normalized_gain(b, s, c),
        "metrics": {
            "metric": "nDCG@5",
            "query_count": len(records),
            "candidate_pair_count": len(pairs),
            "candidate_count_min": min(len(r["candidates"]) for r in records),
            "candidate_count_max": max(len(r["candidates"]) for r in records),
            "baseline_ndcg@5": b,
            "submitted_ndcg@5": s,
            "ceiling_ndcg@5": c,
            "improvement": s - b,
            "queries_improved": sum(y > x + 1e-12 for x, y in zip(baseline, result)),
            "queries_worse": sum(y < x - 1e-12 for x, y in zip(baseline, result)),
            "by_topical_domain": {
                k: {"queries": len(v), "baseline": mean([x for x, _ in v]), "submitted": mean([y for _, y in v])}
                for k, v in sorted(by_domain.items())
            },
            "device": device.type,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/logs/verifier"))
    parser.add_argument("--test-path", type=Path, default=TEST_PATH)
    parser.add_argument("--backbone", type=Path, default=BACKBONE_PATH)
    parser.add_argument("--submission", type=Path, default=SUBMISSION_PATH)
    parser.add_argument("--expected-queries", type=int, default=EXPECTED_TEST_QUERIES,
                        help="0 disables the count check (local tests only)")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    exit_code = 0
    try:
        report = grade(args.test_path, args.backbone, args.submission, args.expected_queries or None)
    except SubmissionError as error:
        report = {"status": "submission_failed", "valid": False, "reward": 0.0, "error": str(error), "metrics": {}}
    except Exception as error:
        report = {"status": "infrastructure_error", "valid": False, "reward": 0.0,
                  "error": f"{type(error).__name__}: {error}", "metrics": {}}
        exit_code = 1
    report["elapsed_sec"] = round(time.monotonic() - started, 1)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "valid", "reward")} | {"error": report.get("error")}), flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
