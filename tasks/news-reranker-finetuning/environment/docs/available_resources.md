# Available Resources

Use the supplied training data, the starting reranker and the installed runtime described in `/task/docs/environment.md`.

## Local resources

- `/task/data/train.jsonl`: 49,328 rated News queries searched 2026-08-12 to 2026-11-30 (about 4.5 GB, one JSON object per query). Fields: `query_id`, `query`, `searched_at`, `topical_domain`, `judge_model`, and `candidates` with `doc_id`, `url`, `title`, `published_date`, `text`, `rating` (0-4) and `engines` (engine name to rank). Candidates are in a fixed, rating-independent order. You may hold out any part of it for your own evaluation.
- `/task/models/bge-reranker-base`: the starting `BAAI/bge-reranker-base` checkpoint (read-only). It is the only model you may start from; keep its class, parameter names and shapes, `config.json` and tokenizer files unchanged.
- `/app/starter/`: editable training starter, held-out evaluation script and the fixed formatting/metric module; see `/app/starter/README.md`.

## Rating scale

Ratings are an LLM judge's 0-4 "Needs Met" relevance grades: 4 fully meets the query, 3 highly meets, 2 slightly meets, and 1 and 0 fail to meet it (0 is the lowest). nDCG@5 gains are 1.0, 0.667, 0.117, 0 and 0 respectively. `judge_model` names the judge for each query; `openai/gpt-6-luna` rated the most recent training queries and the evaluation queries.

## Network and resource restrictions

Both the training phase and evaluation run without network access or task API keys. Use only the supplied data, the supplied backbone, the installed Python packages and system tools. Outside datasets, labels, pretrained checkpoints, retrieval or reranking services and evaluation data are not permitted.
