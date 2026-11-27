"""Hybrid search: embeddings and BM25 fused by reciprocal rank fusion.

Chunks outside the `allowed` mask (locks, dismissals, filters) are
removed before ranking, so they cannot appear in any ranking at all.
"""

import numpy as np

from ..static import MAX_ARTICLES_PER_SEARCH, RRF_K
from .embeddings import embed_query
from .text import query_tokens

__all__ = ["rrf", "rank_chunks", "search"]


def rrf(rankings, size, k=RRF_K):
    """Reciprocal rank fusion: each ranking (chunk indices, best first)
    adds 1 / (k + rank) to its chunks' scores."""
    scores = np.zeros(size)
    for ranking in rankings:
        scores[ranking] += 1.0 / (k + np.arange(1, len(ranking) + 1))
    return scores


def _ranking(scores, keep):
    """Indices of the kept chunks, highest score first."""
    candidates = np.flatnonzero(keep)
    return candidates[np.argsort(-scores[candidates], kind="stable")]


def rank_chunks(index, embedder, query, allowed):
    """Allowed chunk indices, best first."""
    dense = index.embeddings @ embed_query(embedder, query)
    sparse = index.bm25.get_scores(query_tokens(query))
    ### BM25 ranks only chunks sharing a word with the query
    fused = rrf([_ranking(dense, allowed), _ranking(sparse, allowed & (sparse > 0))],
                len(index.chunks))
    return _ranking(fused, allowed)


def search(index, embedder, query, allowed, max_articles=MAX_ARTICLES_PER_SEARCH, variants=()):
    """Articles ranked by their best chunk, as [(doc_id, [chunk indices,
    best first])]; all of an article's chunks are listed, the caller
    decides how many to show. Other wordings of the query (`variants`)
    are ranked too, and all rankings fused."""
    rankings = [rank_chunks(index, embedder, q, allowed) for q in (query, *variants)]
    order = ( rankings[0] if len(rankings) == 1
              else _ranking(rrf(rankings, len(index.chunks)), allowed) )
    found = {}
    for i in order:
        doc_id = index.doc_ids[i]
        if doc_id in found or len(found) < max_articles:
            found.setdefault(doc_id, []).append(int(i))
    return list(found.items())
