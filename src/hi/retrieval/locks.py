"""Document locks: which chunks a search may rank."""

import numpy as np

__all__ = ["allowed_mask"]


def allowed_mask(doc_ids, requires, retrieved, dismissed=()):
    """Boolean mask over chunks, applied before ranking.

    doc_ids[i] is the document of chunk i and requires[i] the set of
    documents that must have been retrieved before it unlocks. A chunk
    is allowed when all of those were retrieved and its document is not
    dismissed.
    """
    retrieved, dismissed = set(retrieved), set(dismissed)
    return np.array([ req <= retrieved and doc not in dismissed
                      for doc, req in zip(doc_ids, requires) ], dtype=bool)
