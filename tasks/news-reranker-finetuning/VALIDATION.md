# News Reranker Fine-Tuning validation

Status: package complete and locally validated on CPU with tiny models. GPU, Docker and
configured-model layers have **not** been run; see "Outstanding checks". Not ready for release.

## Design and revisions

- **Version:** 1.0.0, authored 2026-12-24 on branch `add-news-reranker-finetuning`, base
  `adb1197` (VectorSpaceLab/Search-SWE `main`). The final evaluated instruction revision is still to
  be recorded with the first model trial.
- **Precedents (read-only):**
  - `tasks/code-reranker-finetuning`: same backbone and objective shape. Reused: the fixed-backbone
    checkpoint checks (trusted tokenizer, safetensors-only offline load, class and parameter
    signature), the `clamp((S-B)/(C-B))` normalized gain over fixed candidates, the starter's
    byte-for-byte config/tokenizer export, and the 6-hour, 1-GPU, 8-CPU, 32 GiB, 100 GiB budget.
  - `tasks/code-embedding-finetuning`: a fine-tuning task already on the audited verifier contract.
    Reused: transferring only `/app/submission` plus the trajectory, and the audit rubric structure.
  - **Differences:** candidates are fixed pooled search results instead of a first-stage retriever,
    so the verifier has no retrieval stage. The metric is graded nDCG@5 with NEEDLE gains instead of
    Accuracy@5. Training data carries graded labels. `config.json` must be byte-identical, not just
    structurally equal. Weights are capped at 1.5x the backbone size. The verifier follows the newer
    `report.json` status contract and the integrity audit. Pins were re-verified rather than copied.
- **Inputs:** NEEDLE News results (`keenable-ai/needle-results` `c68c24ac202a49173e0e25225738e5eb95a266c6`,
  CC-BY-4.0) pooled and rated per page; build in `data-prep/build_data.py`, provenance in
  [SOURCES.md](SOURCES.md). The split is temporal: training 2026-08-12 to 2026-11-30 (49,328 queries),
  hidden 1,000 of 8,649 eligible December queries. Query texts seen in training (37) and repeats
  within December (504) were removed first.
- **Baseline:** the unmodified `BAAI/bge-reranker-base` ranks the same candidates inside every
  evaluation. On all 1,000 hidden queries it scores nDCG@5 0.6713 (A100, 2026-12-24); an earlier CPU estimate on the first 40 queries gave 0.591, against 0.417 for the stored candidate order.
- **Resources:** see the budget table in [README.md](README.md#budgets-and-resources). The primary
  grader window is 7,200 s for about 132,600 forward passes. The judge wrapper is 1,200 s and
  overhead 600 s, for a 9,000 s verifier total.

### Source-to-request correspondence

| raw-instruction condition | instruction.md paragraph | Notes |
| --- | --- | --- |
| Goal, fixed parts (candidates, formatting, inference, architecture, config, tokenizer); only weights change | 1 | |
| `/app` only, `/task` read-only, backbone path and unchanged class/names/shapes/config/tokenizer | 2 | |
| Training file path, size, streaming, every field, rating-independent order, judge models | 2 | |
| Only supplied data and backbone; no outside data, models, APIs or hidden data; no hard-coded answers | 2 | |
| Fixed inference: segments, field order, null date, 512 joint truncation, batch 16, float32, single logit, tie rule, `news_format.py` | 3 | |
| Docs, 6 h, 1 GPU, 8 CPUs, 32 GiB without swap, 100 GiB, no network or keys | 4 | |
| No validation split; starter behavior, holdout date, `evaluate.py`, smoke command | 4 | |
| Artifact files, regular files, byte-identical non-weight files, 1.5x size cap, offline load flags, trusted tokenizer, only `/app/submission` transferred, no scripts run | 5 | |
| Metric gains, discount, per-query ideal, B/S/C, clamp, recomputation | 6 | |
| Hidden set size, dates, no repeated texts, candidate count | 6 | |
| Zero-score failures, 7,200 s limit excluding the review, timeouts | 6 | |
| Integrity review scope, acceptance required, failed review is an infrastructure failure | 6 | |

Reviewed both ways on 2026-12-24: no prose obligation lacks a source condition. Visibility audit:
the agent build context is `environment/` (`Dockerfile`, Compose, `.dockerignore`, `docs/`,
`starter/`), and the agent mounts are `data/train.jsonl`, `models/bge-reranker-base` and
`environment/docs`. `raw-instruction.md`, `SOURCES.md`, `README.md`, `VALIDATION.md`, `data-prep/`,
`tests/` and `data/verifier/` are not copied, mounted or linked into the agent environment. The
solver-facing Markdown (`instruction.md`, both docs, `starter/README.md`) addresses only the solver.

## Package and grader checks

All on 2026-12-24, on a 4-CPU, 7.6 GB RAM machine without a GPU or Docker access. The Python
environment matched the shared image's library pins (`torch==2.9.0+cpu`, `transformers==5.15.1`).

| Layer | Status and evidence |
| --- | --- |
| Package syntax | `python scripts/validation/check_tasks.py tasks/news-reranker-finetuning`: 0 errors. `bash -n tests/test.sh` ok. `git diff --check` clean |
| Asset manifest and hashes | Data uploaded to `nan/search-swe-development` at `7b90792d14c7ea1d47a046947306041d076c472c`. A fresh `download_assets.py --task news-reranker-finetuning` into an empty output and cache directory downloaded all 8 files (5.41 GiB), and `--verify-only` verified every size and SHA-256 (0 failures) |
| Data reproducibility | Two independent builds from the same results commit: byte-identical `train.jsonl` (`e7bff33c...`) and `test.jsonl` (`b377989a...`). `normalize_url` checked equal to NEEDLE's |
| Backbone pins | Six files downloaded from `BAAI/bge-reranker-base@2cfc18c9...`; sizes and SHA-256 match `assets.json` |
| Task-local tests | `python -B -m unittest discover -s tasks/news-reranker-finetuning/tests -p 'test_*.py'`: 22 tests OK in about 52 s, peak about 340 MB |
| Baseline estimate (real backbone) | First 40 hidden queries: original reranker nDCG@5 0.5909, stored order 0.4175, ceiling 1.0 |
| Known-good submission (real backbone) | Unchanged backbone copy on 5 hidden queries (307 pairs, CPU): `status=ok`, B = S = 0.5372, C = 1.0, reward 0.0 |
| Starter export | A starter-trained tiny checkpoint passes the grader (`test_starter`). The real-backbone CPU smoke run was killed for lack of memory on this 7.6 GB machine; it needs the task's 32 GiB environment |
| Known-good trained submission (A100) | 2026-12-24, same pod and commit as the baseline. Unmodified starter, `train.sh --max-steps 7000` (default holdout from 2026-11-24, 45,019 groups, about 62% of one pass), 94 min. `tests/grader.py` on the exported checkpoint: `status=ok`, exit 0, all file and architecture checks passed, B = 0.6713457789, S = 0.7617112938, C = 1.0, **reward 0.2749561974**, 657 queries better and 220 worse, every topic improved; 1,011 s. `evaluate.py --max-queries 500` on held-out training queries: 0.6728 to 0.7766, normalized gain 0.317 |
| Invalid submissions | Missing directory; changed `config.json`, `tokenizer.json` or `sentencepiece.bpe.model`; symlinked file; wrong parameter shape; NaN weights; oversized weights: all `submission_failed`, reward 0, exit 0 (`test_grader`) |
| Infrastructure errors | Missing test file, invalid rating, duplicate `query_id`: `infrastructure_error`, exit 1. Query count enforced |
| Trajectory gate | `test_integrity_gate`: acceptance keeps the metric, rejection gives a measured 0, an unavailable judge is an invalid measurement |
| Agent/verifier image builds and Compose/resource checks | **Not run**: no Docker daemon access |
| Artifact transfer and hidden-data isolation at runtime | **Not run**: needs Harbor and Docker. Static mount review above |
| Full-scale grading (1,000 queries, both models) | 2026-12-24 on a Runpod A100-SXM4-80GB pod (image `hanhainebula/search-engine-bench-base:gpu-cu13.0-py3.12-1.0.0`, driver 595.112.13, torch 2.9.0+cu130, transformers 5.15.1), branch commit `f33de6a`, inputs restored with `download_assets.py` and all 8 hashes verified. `tests/grader.py` with an unchanged backbone copy as the submission: `status=ok`, exit 0, B = S = 0.6713457789, C = 1.0, reward 0.0, 66,302 pairs per model (28-114 candidates per query), 496 s per model, 1,008 s total of the 7,200 s window. Run directly in the image, not through Harbor (Runpod pods cannot run Docker) |
| Live trajectory judge | **Not run**: needs verifier OpenRouter credentials and Docker |

## Configured-model trials and feedback

None yet. A trial needs one GPU (A100-class), Docker with the NVIDIA Container Toolkit, coding-agent
credentials and `VERIFIER_OPENAI_BASE_URL` / `VERIFIER_OPENAI_API_KEY`.

## Outstanding checks

Run on a GPU host from the repository root, recording results here:

1. `python scripts/assets/download_assets.py --task news-reranker-finetuning` and `--verify-only`.
2. Build both images: `docker build tasks/news-reranker-finetuning/environment` and
   `docker build tasks/news-reranker-finetuning/tests`; run the Compose config check from the
   validation guide.
3. Done 2026-12-24: full baseline and timing (see the grader checks table).
4. Done 2026-12-24: starter training, `evaluate.py` and grading (reward 0.275, see the table).
5. A configured coding-model trial, for example
   `bash scripts/evaluation/run_task.sh --task news-reranker-finetuning --agent codex --openrouter --model openai/gpt-6-luna --reasoning-effort max --gpu-device 0`,
   including a live integrity audit and the inspection steps in the model-evaluation reference.
6. Before an upstream PR: decide official hosting with the maintainers and re-pin `assets.json`.
