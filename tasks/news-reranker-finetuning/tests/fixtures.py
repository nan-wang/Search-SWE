"""Small offline XLM-R checkpoints and News records for grader and starter tests."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, XLMRobertaConfig, XLMRobertaTokenizer

VOCAB = ("<s>", "<pad>", "</s>", "<unk>", "<mask>", "▁news", "news", "▁storm", "storm", "▁vote",
         "vote", "▁city", "city", "▁", "n", "e", "w", "s", "t", "o", "r", "m", "v", "c", "i", "y")


def make_backbone(directory: Path, seed: int = 7) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    XLMRobertaTokenizer(vocab=[(token, 0.0) for token in VOCAB]).save_pretrained(directory)
    (directory / "special_tokens_map.json").write_text(json.dumps({"pad_token": "<pad>"}))
    (directory / "sentencepiece.bpe.model").write_bytes(b"fixture placeholder")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = AutoModelForSequenceClassification.from_config(XLMRobertaConfig(
            vocab_size=len(VOCAB), hidden_size=8, intermediate_size=16, num_attention_heads=2,
            num_hidden_layers=1, num_labels=1, max_position_embeddings=600))
    model.save_pretrained(directory, safe_serialization=True)
    return directory


def candidate(doc_id: str, rating: int, text: str) -> dict:
    return {"doc_id": doc_id, "url": f"https://example.org/{doc_id}", "title": text.title(),
            "published_date": "2026-12-01T00:00:00Z", "text": text, "rating": rating,
            "engines": {"engine-a": 1}}


def make_records() -> list[dict]:
    return [
        {"query_id": "q1", "query": "storm news", "searched_at": "2026-12-01T00:00:00+00:00",
         "topical_domain": "weather", "judge_model": "fixture",
         "candidates": [candidate("a", 0, "city vote"), candidate("b", 4, "storm news"),
                        candidate("c", 2, "storm"), candidate("d", 1, "news"),
                        candidate("e", 3, "storm city"), candidate("f", 0, "vote")]},
        {"query_id": "q2", "query": "city vote", "searched_at": "2026-12-02T00:00:00+00:00",
         "topical_domain": "local_civic", "judge_model": "fixture",
         "candidates": [candidate("g", 3, "city vote news"), candidate("h", 0, "storm"),
                        candidate("i", 4, "city vote"), candidate("j", 1, "news")]},
    ]


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path
