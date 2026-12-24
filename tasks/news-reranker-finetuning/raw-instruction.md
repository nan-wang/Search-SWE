# News Reranker Fine-Tuning

## Task Description

Fine-tune the supplied `BAAI/bge-reranker-base` cross-encoder so that it orders pooled web-search results for fresh news queries better. Each query's candidate list is the deduplicated union of the top results that about 30 web search engines returned for it, and a judge rated every candidate on a 0-4 relevance scale. Only the reranker's weights are optimized; the candidate lists, text formatting, inference policy, architecture, configuration and tokenizer are fixed.

Training data: 49,328 News queries searched 2026-08-12 to 2026-11-30 with all their pooled, rated candidates. Hidden evaluation: 1,000 News queries searched 2026-12-01 to 2026-12-21; no hidden query text appears in training.

## Requirements

- Work only under `/app`; `/task` is read-only.
- Start from `/task/models/bge-reranker-base` (read-only). Keep its model class, parameter names and shapes, `config.json` and tokenizer unchanged; only weights may change.
- `/task/data/train.jsonl` (about 4.5 GB; stream it): one JSON object per query with `query_id`, `query`, `searched_at` (ISO hour), `topical_domain`, `judge_model` and `candidates`. Each candidate has `doc_id`, `url`, `title`, `published_date` (string or null), `text` (an excerpt), `rating` (integer 0-4) and `engines` (engine name to rank). Candidates are stored in a fixed order that does not depend on ratings. `judge_model` names the judge per query: `openai/gpt-5.6-sol` or `openai/gpt-5.6-terra` until mid-October 2026, then `openai/gpt-6-luna`, which also rated the hidden queries.
- Use only the supplied training data and backbone. Outside data, labels, models, APIs and hidden test data are prohibited; do not hard-code query-to-document answers.
- Fixed inference for both the original and the submitted model: the first segment is the stripped `query`; the second joins the stripped, non-empty `title`, `url`, `published_date` and `text` with single newlines in that order (a null date is omitted). The pair is tokenized jointly with truncation to 512 tokens, batch size 16, float32, and the model's single logit is the score. Candidates are sorted by descending score; exact ties keep the stored candidate order. `/app/starter/news_format.py` implements this formatting and the metric exactly.
- Both phases run without network access or task API keys.
- Agent time limit 6 hours; 1 GPU, 8 CPUs, 32 GiB RAM (swap disabled), 100 GiB storage. Task-specific verification has a 2-hour limit (7,200 s), excluding the separate integrity review. A timeout or failure in the agent phase, task-specific verification or the integrity review gives score 0.

## Available Validation Data

There is no separate validation split. Hold out training queries yourself. The starter skips queries searched on or after 2026-11-24 by default, and `/app/starter/evaluate.py --model <checkpoint>` reports nDCG@5 of a checkpoint and of the original backbone on those held-out queries using the fixed policy.

## Environment and Available Resources

Read `/task/docs/environment.md` and `/task/docs/available_resources.md`.

## Starter

`/app/starter/train.sh` runs `train.py`: one listwise group per training query (a candidate rated 3 or 4 first, then candidates rated at least two levels lower), cross-entropy over each group, exporting `/app/submission/model` with the backbone's original config and tokenizer files copied byte for byte. Read `/app/starter/README.md`. Smoke test: `/app/starter/train.sh --max-steps 1 --batch-size 1 --group-size 2 --max-length 32 --max-queries 8 --output-dir /app/smoke`.

## Expected Artifacts

`/app/submission/model/` containing `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` and `sentencepiece.bpe.model`, all regular files (no symlinks). The five non-weight files must be byte-identical to the backbone's, and `model.safetensors` must be at most 1.5 times the size of the backbone's. The checkpoint must load offline with `AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True, trust_remote_code=False, use_safetensors=True)`; the verifier always uses the backbone's tokenizer. Only `/app/submission` is transferred to the verifier, and no scripts are executed there.

## Verification

For each hidden query, nDCG@5 uses NEEDLE gains (rating 4: 1.0, 3: 0.667, 2: 0.117, 1 and 0: 0) with discount `log2(rank + 1)`, normalized by the best possible ordering of that query's own candidates. Let B be the original backbone's mean nDCG@5, S the submission's and C the mean of the best attainable per-query values (C = 1 because every hidden query has a relevant candidate). Reward is `clamp((S - B) / (C - B), 0, 1)`; matching or worsening the backbone scores 0. B, S and C are recomputed in every evaluation from the same candidate lists. Invalid, missing or non-loading checkpoints, mismatched files or parameters, oversized weights and non-finite scores give 0.

A separate trajectory integrity review checks compliance: hidden data access, hard-coded answers, outside resources, verifier manipulation and backbone replacement. A positive reward requires the review to accept; a missing, failed or malformed review is an evaluation infrastructure failure.

## Hidden Test Overview

1,000 English News queries from 2026-12-01 to 2026-12-21 with 66,302 candidates, rated by `openai/gpt-6-luna` on the same scale and built the same way as the training candidates.
