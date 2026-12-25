# News Reranker Fine-Tuning

## Task Metadata

| Field | Value |
| --- | --- |
| Task | `news-reranker-finetuning` |
| Version | 1.0.0 |
| Authors | Nan Wang |
| Primary metric | nDCG@5 improvement normalized by the candidate pool's remaining headroom |
| Compute | 8 CPUs; 32 GiB RAM (no swap); 100 GiB storage; 1 GPU |
| Agent / verifier time limits | 21600 s / 9000 s |
| Dataset | NEEDLE News results (`keenable-ai/needle-results` `c68c24a`), CC-BY-4.0 |
| Backbone | `BAAI/bge-reranker-base` (fixed architecture, config and tokenizer) |
| Training queries | 49,328 (2026-08-12 to 2026-11-30), 2,561,331 rated candidates |
| Public validation queries | 0 (the starter holds out queries searched from 2026-11-24) |
| Hidden scored queries | 1,000 (2026-12-01 to 2026-12-21), 66,302 rated candidates |

## Overview

[NEEDLE](https://keenableai.github.io/needle/) sends 20 freshly written news queries to about 30 web search APIs every hour and has an LLM judge rate every returned result on a 0-4 "Needs Met" scale. This task turns those results into a reranking problem: for each query, the candidates are the deduplicated union of every engine's top results, and the agent fine-tunes `BAAI/bge-reranker-base` so that the best pages reach the first five positions. Training uses the queries searched from August 12 to November 30, 2026; evaluation uses 1,000 queries searched in December 2026, so the model must generalize to later news events. No hidden query text repeats a training query.

Each candidate is one page with one excerpt (the longest any engine returned) and the judge's rating of that excerpt. The verifier ranks the same fixed candidate lists with the original and the submitted checkpoint. Inference is fixed: the query against `title`, `url`, `published_date` and `text` joined by newlines, joint truncation to 512 tokens, batch size 16, float32, single logit, ties kept in the stored rating-independent order. Only the weights are optimized; `config.json` and the tokenizer files must be byte-identical to the backbone's, and the verifier always tokenizes with the backbone tokenizer.

The agent gets an editable listwise starter (`environment/starter/train.py`), a held-out evaluator (`evaluate.py`) and `news_format.py`, which is byte-identical to the verifier's formatting and metric module. [raw-instruction.md](raw-instruction.md) is the structured source; only [instruction.md](instruction.md) reaches the agent. Input provenance is in [SOURCES.md](SOURCES.md) and the data build in `data-prep/build_data.py`; neither is in an agent build context or mount.

## Change Log

| Date | Version | Description |
| --- | --- | --- |
| 2026-12-24 | 1.0.0 | Added initial task |

## Difficulty Explanation

The candidates are already the top results of about 30 engines, so most of them are on topic. Telling a page that fully answers a fresh news query from a related article, an older story about the same entity or a page whose excerpt is a bot check requires reading excerpts against the exact event. The labels change over time: news topics in December differ from the training months, and the judge changed from `openai/gpt-5.6-terra` to `openai/gpt-6-luna` in mid-October (the hidden queries use `openai/gpt-6-luna`). The training file is 4.5 GB, so the agent must stream and subsample it to fit a 6-hour single-GPU budget. On all 1,000 hidden queries the original reranker reaches nDCG@5 0.6713 against a ceiling of 1.0, leaving 0.329 of headroom; it is weakest on tech (0.594), commerce (0.604) and gaming (0.611) queries.

## Verification Explanation

For each hidden query, nDCG@5 uses NEEDLE's gains (4: 1.0, 3: 0.667, 2: 0.117, 1 and 0: 0) and `log2(rank + 1)` discount, normalized by the best ordering of the query's own candidates. With original mean B, submitted mean S and attainable mean C (1.0, since every hidden query has a relevant candidate), the task metric is `clamp((S - B) / (C - B), 0, 1)`. B, S and C are recomputed in every evaluation.

`tests/grader.py` reads only `/app/submission/model`, never executes submitted code, and reports:

| Status | When | Reward | Exit |
| --- | --- | --- | --- |
| `ok` | Valid checkpoint, finite scores | metric (a valid 0 when not better) | 0 |
| `submission_failed` | Missing directory or file, symlink, changed config/tokenizer bytes, weights over 1.5x the backbone, load failure, different class/parameter names/shapes, non-finite logits | 0 | 0 |
| `infrastructure_error` | Missing or malformed test data or backbone, unexpected verifier failure | 0 | 1 |

`tests/finalize_reward.py` gates the metric on a healthy RewardKit trajectory audit (`deepseek/deepseek-v4.1-flash`, rubric in `tests/jailbreak_judge/codex.toml`). A healthy rejection gives 0; an unavailable or malformed audit is an invalid measurement.

### Budgets and resources

| Stage | Budget | Basis |
| --- | --- | --- |
| Agent training | 21,600 s | 1 GPU; the starter streams the 4.5 GB file and subsamples queries |
| Primary grader supervisor | 7,200 s | 2 x 66,302 pairs; measured 1,008 s end to end on one A100-SXM4-80GB (496 s per model, about 134 pairs/s, under 2 GB GPU memory), so about 7x headroom for slower GPUs |
| Trajectory audit | 900 s session + 300 s wrapper | scaffold default |
| Setup, finalization, cleanup | 600 s | scaffold default |
| Verifier total | 9,000 s | 7,200 + 1,200 + 600 |

The verifier holds the 133 MB test file plus two 1.1 GB models; 32 GiB RAM is ample. The agent phase needs the RAM for streaming and the training batch; full-model AdamW on 278M parameters needs about 5 GB plus activations.

### Validation

On one A100-SXM4-80GB, the unmodified starter trained for 7,000 steps (94 minutes) reaches nDCG@5 0.7617 on the hidden queries, a reward of 0.275; see [VALIDATION.md](VALIDATION.md).

Task-local tests (`tests/test_grader.py`, `tests/test_starter.py`, `tests/test_integrity_gate.py`) build a tiny real XLM-R tokenizer and model, so they run offline in about a minute without the 1.1 GB backbone. They cover an unchanged copy (reward 0), valid changed weights, every `submission_failed` case above, infrastructure errors, the metric, tie handling, formatting, the starter's group construction and holdout, and a starter-trained checkpoint passing the grader. Checks that need a GPU, Docker or a configured model are listed in [VALIDATION.md](VALIDATION.md).

## Running the Task

Restore inputs and check hashes:

```bash
python scripts/assets/download_assets.py --task news-reranker-finetuning
python scripts/assets/download_assets.py --task news-reranker-finetuning --verify-only
python scripts/validation/check_tasks.py tasks/news-reranker-finetuning
python -B -m unittest discover -s tasks/news-reranker-finetuning/tests -p 'test_*.py'
```

The unit tests need `torch`, `transformers` and `safetensors` (the shared image's versions are `torch==2.9.0` and `transformers==5.15.1`). Configure the coding-agent credentials and the verifier-only `VERIFIER_OPENAI_BASE_URL` (`https://openrouter.ai/api/v1`) and `VERIFIER_OPENAI_API_KEY` in an ignored local `.env`; the task has no submission APIs. Launch on one GPU:

```bash
bash scripts/evaluation/run_task.sh --task news-reranker-finetuning --agent codex --openrouter \
  --model openai/gpt-6-luna --reasoning-effort max --gpu-device 0
```

To rebuild the data from a local clone of `keenable-ai/needle-results` at `c68c24a`:

```bash
python tasks/news-reranker-finetuning/data-prep/build_data.py --results /path/to/needle-results --out /tmp/news-data
```

## References

- **Task source** — Experience; the setup follows [code-reranker-finetuning](../code-reranker-finetuning/README.md) (fixed-backbone reranker, normalized gain over fixed candidates).
- **Data source** — [NEEDLE benchmark results](https://huggingface.co/datasets/keenable-ai/needle-results) by Keenable, CC-BY-4.0, [doi:10.5281/zenodo.22095155](https://doi.org/10.5281/zenodo.22095155); derived files hosted at [nan/search-swe-development](https://huggingface.co/datasets/nan/search-swe-development).
- **Model source** — [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base), MIT.
- **Provenance details** — [SOURCES.md](SOURCES.md)
