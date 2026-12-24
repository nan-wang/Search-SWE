# News reranker fine-tuning starter

`train.sh` fine-tunes `/task/models/bge-reranker-base` on `/task/data/train.jsonl` and saves `/app/submission/model`. It makes no network calls.

How it works:

- The training file is streamed; only the selected texts stay in memory.
- For each query it picks one candidate rated 3 or 4 as the positive and up to `--group-size - 1` candidates rated at least two levels lower as negatives (sampled with replacement when there are too few). Queries without such a pair are skipped.
- Each group is scored jointly and trained with cross-entropy, positive first. Defaults: one group per query, 4 groups per step, group size 8, one epoch, AdamW at 1e-5, max length 512, FP32 with gradient checkpointing.
- Queries searched on or after `--holdout-since` (default `2026-11-24`) are left out so you can evaluate on them. Pass `--holdout-since ""` to train on everything.
- Export copies `config.json` and the four tokenizer files byte for byte from the backbone and saves new weights as `model.safetensors`.

Text formatting and nDCG@5 come from `news_format.py`, the same module the evaluation uses.

Held-out check after training:

```bash
/opt/conda/bin/python /app/starter/evaluate.py --model /app/submission/model
```

It scores the first 200 queries searched on or after 2026-11-24 by default (`--since`, `--until`, `--max-queries` change this) and prints the checkpoint's and the original model's nDCG@5 and the normalized gain.

Smoke test in a fresh directory:

```bash
/app/starter/train.sh --max-steps 1 --batch-size 1 --group-size 2 --max-length 32 \
  --max-queries 8 --output-dir /app/smoke
```

`--device cpu` works for small smoke tests. A nonempty output directory is refused rather than overwritten.
