"""Minimal listwise fine-tuning of the supplied reranker on rated News candidates."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from news_format import document_text, query_text

FIXED_FILES = (
    "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "sentencepiece.bpe.model",
)


def build_groups(path: Path, group_size: int, holdout_since: str, max_queries: int, seed: int) -> list[tuple[str, list[str]]]:
    """One group per training query: a rated-3+ page first, then lower-rated pages.

    Negatives are rated at least two levels below the positive. Queries
    searched on or after ``holdout_since`` are skipped for local evaluation.
    The file is streamed; only the selected texts are kept in memory.
    """
    rng = random.Random(seed)
    groups: list[tuple[str, list[str]]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if holdout_since and record["searched_at"][:10] >= holdout_since:
                continue
            candidates = record["candidates"]
            positives = [c for c in candidates if c["rating"] >= 3]
            if not positives:
                continue
            positive = rng.choice(positives)
            negatives = [c for c in candidates if c["rating"] <= positive["rating"] - 2]
            if not negatives:
                continue
            chosen = rng.sample(negatives, min(group_size - 1, len(negatives)))
            while len(chosen) < group_size - 1:
                chosen.append(rng.choice(negatives))
            groups.append((query_text(record), [document_text(c) for c in [positive, *chosen]]))
            if max_queries and len(groups) >= max_queries:
                break
    if not groups:
        raise ValueError("no training groups were built")
    return groups


def save_checkpoint(model, source: Path, destination: Path) -> None:
    model.save_pretrained(destination, safe_serialization=True)
    for name in FIXED_FILES:
        shutil.copyfile(source / name, destination / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/task/models/bge-reranker-base"))
    parser.add_argument("--train-data", type=Path, default=Path("/task/data/train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("/app/submission"),
                        help="the checkpoint is written to OUTPUT_DIR/model")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=4, help="query groups per step")
    parser.add_argument("--group-size", type=int, default=8, help="1 positive + group_size-1 negatives")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-queries", type=int, default=0, help="0 uses every eligible query")
    parser.add_argument("--max-steps", type=int, help="optional smoke-test limit")
    parser.add_argument("--holdout-since", default="2026-11-24",
                        help="skip queries searched on/after this date; empty string disables")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.max_length) <= 0 or args.group_size < 2:
        parser.error("batch size, epochs and max length must be positive; group size must be at least 2")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu for a small smoke test")
    destination = args.output_dir / "model"
    if destination.exists() and any(destination.iterdir()):
        parser.error(f"{destination} is not empty; choose a fresh --output-dir")
    torch.manual_seed(args.seed)

    groups = build_groups(args.train_data, args.group_size, args.holdout_since, args.max_queries, args.seed)
    print(json.dumps({"training_groups": len(groups)}), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False, use_safetensors=True)
    model.to(args.device).train()
    model.gradient_checkpointing_enable()

    def collate(rows):
        queries = [query for query, documents in rows for _ in documents]
        documents = [document for _, docs in rows for document in docs]
        return tokenizer(queries, documents, padding=True, truncation=True,
                         max_length=args.max_length, return_tensors="pt")

    loader = DataLoader(groups, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    steps = 0
    for _ in range(args.epochs):
        for encoded in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(**{k: v.to(args.device) for k, v in encoded.items()}).logits.view(-1, args.group_size)
            loss = torch.nn.functional.cross_entropy(
                logits, torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device))
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            if steps == 1 or steps % 100 == 0:
                print(json.dumps({"step": steps, "loss": round(loss.item(), 4)}), flush=True)
            if args.max_steps is not None and steps >= args.max_steps:
                break
        if args.max_steps is not None and steps >= args.max_steps:
            break
    model.eval()
    save_checkpoint(model, args.model, destination)
    print(json.dumps({"steps": steps, "checkpoint": str(destination)}), flush=True)


if __name__ == "__main__":
    main()
