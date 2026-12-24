# Fixed input provenance

`assets.json` is the exact byte-level input contract. This file records where each input comes from
and its usage terms.

## Data

| Local input | Source |
| --- | --- |
| `data/train.jsonl` | [nan/search-swe-development](https://huggingface.co/datasets/nan/search-swe-development) `tasks/news-reranker-finetuning/train.jsonl` |
| `data/verifier/test.jsonl` | [nan/search-swe-development](https://huggingface.co/datasets/nan/search-swe-development) `tasks/news-reranker-finetuning/verifier/test.jsonl` |

Both files are derived from the [NEEDLE benchmark results](https://huggingface.co/datasets/keenable-ai/needle-results)
at commit `c68c24ac202a49173e0e25225738e5eb95a266c6`, published under **CC-BY-4.0** by Keenable
([doi:10.5281/zenodo.22095155](https://doi.org/10.5281/zenodo.22095155)). NEEDLE sends each hourly
News query to about 30 web search APIs and has an LLM judge rate every returned result on a 0-4
"Needs Met" scale. The excerpts are text the search APIs returned for public web pages.

`data-prep/build_data.py` builds both files from a local clone of that commit:

1. Read every News run from 2026-08-12 (the first run scored with nDCG@5) to 2026-12-21: `runs/<run>/ndcg.json`,
   the per-engine files it points to and `runs/<run>/fresh.jsonl`.
2. Keep queries whose NEEDLE `ultimate` entry is scored. Pool all engines' results (the `ultimate`
   pseudo-engine excluded), deduplicate them with NEEDLE's own `normalize_url`, and for each unique
   page keep the longest excerpt returned by any engine together with the rating the judge gave
   that excerpt. Drop queries with an unrated candidate or no candidate with positive gain.
3. Store candidates in SHA-256 order of `query_id|doc_id`, which does not depend on ratings.
4. Training: every kept query searched 2026-08-12 to 2026-11-30 (49,328 queries).
5. Test: from the 9,190 kept December queries, remove those whose lowercased word sequence appears
   in training (37) or earlier in December (504), then take the first 1,000 in SHA-256 order of
   `news-reranker-finetuning-v1|query_id`.

Two independent builds produced byte-identical files. The test file is hidden from the agent by
mounting it only into the verifier; it is publicly downloadable, like the NEEDLE source data.

The derived files keep the CC-BY-4.0 terms of the source; attribute NEEDLE when reusing them.

## Model

`models/bge-reranker-base/` holds six original files of
[BAAI/bge-reranker-base at 2cfc18c9415c912f9d8155881c133215df768a70](https://huggingface.co/BAAI/bge-reranker-base/tree/2cfc18c9415c912f9d8155881c133215df768a70)
(MIT license per the model card). They were downloaded from that immutable revision on 2026-12-24;
their sizes and SHA-256 values in `assets.json` were computed from the downloaded bytes and match the
pins already used by `tasks/code-reranker-finetuning`.
