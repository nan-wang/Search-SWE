"""Local nDCG@5 self-check on held-out training queries, using the fixed ranking policy."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from news_format import document_text, ndcg_at_5, query_text


def load_queries(path: Path, since: str, until: str, max_queries: int) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            day = record["searched_at"][:10]
            if day < since or (until and day > until):
                continue
            records.append(record)
            if max_queries and len(records) >= max_queries:
                break
    if not records:
        raise ValueError("no queries in the selected date range")
    return records


def mean_ndcg(model_path: Path, tokenizer, records: list[dict], device: str, batch_size: int) -> float:
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, use_safetensors=True).float().eval().to(device)
    pairs = [(query_text(r), document_text(c)) for r in records for c in r["candidates"]]
    scores: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            encoded = tokenizer([q for q, _ in batch], [d for _, d in batch], padding=True,
                                truncation=True, max_length=512, return_tensors="pt")
            scores.extend(float(v) for v in model(**{k: v.to(device) for k, v in encoded.items()}).logits[:, 0].cpu())
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("non-finite scores")
    total, offset = 0.0, 0
    for record in records:
        candidates = record["candidates"]
        local = scores[offset : offset + len(candidates)]
        offset += len(candidates)
        order = sorted(range(len(candidates)), key=lambda i: -local[i])
        total += ndcg_at_5([candidates[i]["rating"] for i in order])
    return total / len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="checkpoint directory to score")
    parser.add_argument("--baseline", type=Path, default=Path("/task/models/bge-reranker-base"),
                        help="reference checkpoint; scored too unless --skip-baseline")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("/task/data/train.jsonl"))
    parser.add_argument("--since", default="2026-11-24", help="first searched_at date to include")
    parser.add_argument("--until", default="", help="last searched_at date to include")
    parser.add_argument("--max-queries", type=int, default=200)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.baseline, local_files_only=True, trust_remote_code=False)
    records = load_queries(args.data, args.since, args.until, args.max_queries)
    result = {"queries": len(records), "candidate_pairs": sum(len(r["candidates"]) for r in records)}
    result["model_ndcg@5"] = mean_ndcg(args.model, tokenizer, records, args.device, args.batch_size)
    if not args.skip_baseline:
        baseline = mean_ndcg(args.baseline, tokenizer, records, args.device, args.batch_size)
        result["baseline_ndcg@5"] = baseline
        result["normalized_gain"] = max(0.0, min(1.0, (result["model_ndcg@5"] - baseline) / (1.0 - baseline))) if baseline < 1 else 0.0
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
