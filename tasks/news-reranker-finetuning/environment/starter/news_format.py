"""Fixed text formatting and nDCG@5 used to rank News search candidates.

The verifier uses exactly these functions for the original and submitted
rerankers. Ratings follow NEEDLE's 0-4 "Needs Met" scale.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

GAIN = {4: 1.0, 3: 0.667, 2: 0.117, 1: 0.0, 0: 0.0}


def _clean(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def query_text(record: dict[str, Any]) -> str:
    """The reranker's first segment: the query string, stripped."""
    return _clean(record.get("query"))


def document_text(candidate: dict[str, Any]) -> str:
    """The reranker's second segment: title, URL, published date and text.

    Each present, non-empty field is stripped and the fields are joined with
    single newlines in that order; a missing date is omitted.
    """
    parts = (candidate.get("title"), candidate.get("url"), candidate.get("published_date"), candidate.get("text"))
    return "\n".join(text for text in map(_clean, parts) if text)


def dcg_at_5(ratings: Iterable[int]) -> float:
    return sum(GAIN[rating] / math.log2(rank + 2) for rank, rating in enumerate(list(ratings)[:5]))


def ndcg_at_5(ranked_ratings: list[int]) -> float:
    """nDCG@5 of one ranked candidate list, normalized by its own best order."""
    ideal = dcg_at_5(sorted(ranked_ratings, reverse=True))
    return dcg_at_5(ranked_ratings) / ideal if ideal > 0 else 0.0
