#!/usr/bin/env python3
"""Build the training and hidden test files from a local NEEDLE results checkout.

Author-only tool. It reads keenable-ai/needle-results (a local clone at a fixed
commit), pools every engine's News results per query, deduplicates them by
NEEDLE's URL normalization and writes one JSON record per query. The output is
deterministic for a given results commit and seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit

TRAIN_START = "2026-08-12"
TRAIN_END = "2026-11-30"
TEST_START = "2026-12-01"
TEST_END = "2026-12-31"
EXCLUDED_ENGINES = {"ultimate"}
TRACKING_PARAMS = {
    "_hsenc",
    "_hsmi",
    "dclid",
    "epik",
    "fbclid",
    "gbraid",
    "gclid",
    "igshid",
    "mc_cid",
    "mc_eid",
    "mkt_tok",
    "msclkid",
    "msockid",
    "oly_anon_id",
    "oly_enc_id",
    "srsltid",
    "ttclid",
    "twclid",
    "vero_id",
    "wbraid",
    "yclid",
}
GAIN = {4: 1.0, 3: 0.667, 2: 0.117, 1: 0.0, 0: 0.0}


def normalize_url(url: str) -> str:
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return url
    host = (parts.hostname or "").removeprefix("www.")
    path = unquote(parts.path).rstrip("/")
    params = sorted(
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not (k.startswith("utm_") or k in TRACKING_PARAMS)
    )
    query = f"?{urlencode(params)}" if params else ""
    return f"{host}{path}{query}"


def dcg5(ratings: list[int]) -> float:
    return sum(GAIN.get(r, 0.0) / math.log2(i + 2) for i, r in enumerate(ratings[:5]))


def load_per_query(run_dir: Path, entry: dict) -> list[dict]:
    if entry.get("per_query") is not None:
        return entry["per_query"]
    return json.loads((run_dir / entry["per_query_path"]).read_text())["per_query"]


def normalized_text(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def build_run(run_dir: Path) -> tuple[list[dict], Counter]:
    stats: Counter = Counter()
    report = json.loads((run_dir / "ndcg.json").read_text())
    engines = report["engines"]
    if "ultimate" not in engines:
        stats["run_without_ultimate"] += 1
        return [], stats
    per_engine = {name: load_per_query(run_dir, entry) for name, entry in engines.items()}
    ultimate = per_engine.pop("ultimate")
    fresh: list[dict] = []
    fresh_path = run_dir / "fresh.jsonl"
    if fresh_path.exists():
        fresh = [json.loads(line) for line in fresh_path.read_text().splitlines() if line.strip()]
    by_text = {row.get("query_text"): row for row in fresh}
    records = []
    for index, ideal in enumerate(ultimate):
        stats["queries_seen"] += 1
        if not ideal.get("ndcg"):
            stats["skip_unscored"] += 1
            continue
        pool: dict[str, list[tuple[str, int, dict]]] = {}
        for engine in sorted(per_engine):
            if engine in EXCLUDED_ENGINES:
                continue
            rows = per_engine[engine]
            if index >= len(rows) or rows[index].get("query") != ideal["query"]:
                raise ValueError(f"{run_dir.name}: query order differs for {engine}")
            for rank, result in enumerate(rows[index].get("results") or [], 1):
                if not result.get("url"):
                    continue
                pool.setdefault(normalize_url(result["url"]), []).append((engine, rank, result))
        candidates = []
        unrated = False
        for key, variants in pool.items():
            engine, _, pick = max(
                variants,
                key=lambda v: (len(v[2].get("snippet") or ""), v[2].get("snippet") or "", v[0]),
            )
            rating = pick.get("rating")
            if not isinstance(rating, int) or isinstance(rating, bool) or rating not in GAIN:
                unrated = True
                break
            engine_ranks: dict[str, int] = {}
            for name, rank, _ in variants:
                engine_ranks.setdefault(name, rank)
            candidates.append({
                "doc_id": hashlib.sha256(key.encode()).hexdigest()[:16],
                "url": pick["url"],
                "title": (pick.get("title") or "").strip(),
                "published_date": pick.get("published_date") or None,
                "text": (pick.get("snippet") or "").strip(),
                "rating": rating,
                "engines": engine_ranks,
            })
        if unrated:
            stats["skip_unrated_candidate"] += 1
            continue
        if dcg5(sorted((c["rating"] for c in candidates), reverse=True)) <= 0:
            stats["skip_no_gain"] += 1
            continue
        query_id = f"{run_dir.name}#{index:02d}"
        candidates.sort(key=lambda c: hashlib.sha256(f"{query_id}|{c['doc_id']}".encode()).digest())
        meta = by_text.get(ideal["query"], {})
        records.append({
            "query_id": query_id,
            "query": ideal["query"],
            "searched_at": meta.get("hour_ts") or f"{run_dir.name[:10]}T{run_dir.name[11:13]}:00:00+00:00",
            "topical_domain": meta.get("topical_domain"),
            "judge_model": report.get("judge_model"),
            "candidates": candidates,
        })
        stats["queries_kept"] += 1
    return records, stats


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="local needle-results checkout")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--seed", default="news-reranker-finetuning-v1")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()

    runs_root = args.results / "runs"
    run_dirs = sorted(
        d for d in runs_root.iterdir()
        if (d / "ndcg.json").exists() and TRAIN_START <= d.name[:10] <= TEST_END
    )
    stats: Counter = Counter()
    december: list[dict] = []
    train_texts: set[str] = set()
    train_count = train_candidates = 0
    train_first = train_last = None
    judge_models: Counter = Counter()
    train_path = args.out / "data" / "train.jsonl"
    train_path.parent.mkdir(parents=True, exist_ok=True)
    with train_path.open("w", encoding="utf-8") as train_handle, ProcessPoolExecutor(args.workers) as pool:
        for run_dir, (records, run_stats) in zip(run_dirs, pool.map(build_run, run_dirs, chunksize=4)):
            stats.update(run_stats)
            day = run_dir.name[:10]
            if day <= TRAIN_END:
                for record in records:
                    train_handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                    train_texts.add(normalized_text(record["query"]))
                    train_count += 1
                    train_candidates += len(record["candidates"])
                    judge_models[record["judge_model"]] += 1
                    train_first = train_first or record["query_id"]
                    train_last = record["query_id"]
            elif day >= TEST_START:
                december.extend(records)

    seen: set[str] = set()
    eligible = []
    for record in december:
        key = normalized_text(record["query"])
        if key in train_texts:
            stats["test_skip_seen_in_train"] += 1
            continue
        if key in seen:
            stats["test_skip_repeat_in_december"] += 1
            continue
        seen.add(key)
        eligible.append(record)
    eligible.sort(key=lambda r: hashlib.sha256(f"{args.seed}|{r['query_id']}".encode()).digest())
    if len(eligible) < args.test_size:
        raise SystemExit(f"only {len(eligible)} eligible December queries")
    test = sorted(eligible[: args.test_size], key=lambda r: r["query_id"])

    write_jsonl(args.out / "data" / "verifier" / "test.jsonl", test)
    summary = {
        "results_runs": len(run_dirs),
        "train_queries": train_count,
        "train_candidates": train_candidates,
        "train_first": train_first,
        "train_last": train_last,
        "december_scored_queries": len(december),
        "december_eligible_queries": len(eligible),
        "test_queries": len(test),
        "test_candidates": sum(len(r["candidates"]) for r in test),
        "test_first": test[0]["query_id"],
        "test_last": test[-1]["query_id"],
        "test_rating_counts": dict(sorted(Counter(c["rating"] for r in test for c in r["candidates"]).items())),
        "train_judge_models": dict(judge_models),
        "stats": dict(sorted(stats.items())),
    }
    (args.out / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
