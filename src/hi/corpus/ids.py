"""Document IDs: hashes of where a document came from, not of its wording,
so they survive re-cleaning and rewrites."""

import hashlib

from ..static import DOC_ID_HEX_LENGTH

__all__ = ["real_id", "planted_id"]


def _short_hash(*parts):
    ### NUL separators, so ('ab', 'c') and ('a', 'bc') hash differently
    data = "\0".join(str(p) for p in parts).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:DOC_ID_HEX_LENGTH]


def real_id(archive, page_key, raw, span_start):
    """ID of a real article: its page as pulled from the archive and where
    the article starts on it (a page can hold several articles)."""
    return _short_hash(archive, page_key, raw, span_start)


def planted_id(name):
    """ID of a planted document from its internal name, e.g. 'P1'."""
    return _short_hash("planted", name)
