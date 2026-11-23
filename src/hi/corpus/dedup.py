"""Detecting copies of syndicated stories printed in several papers."""

from rapidfuzz import fuzz

from ..retrieval.text import words
from ..static import DEDUP_OPENING_WORDS, DEDUP_THRESHOLD

__all__ = ["is_copy", "find_copy"]


def _opening(text):
    """The first normalised words. Not the first paragraph, which may
    be just a dateline like 'PARIS, Aug. 22.' shared by many stories."""
    return " ".join(words(text)[:DEDUP_OPENING_WORDS])


def is_copy(text, other):
    """True if the two articles are the same story: identical after
    normalisation, or with nearly the same opening paragraph (papers
    often cut the end of a wire story)."""
    if words(text) == words(other):
        return True
    return fuzz.ratio(_opening(text), _opening(other)) >= DEDUP_THRESHOLD


def find_copy(text, articles):
    """ID of the first article in {id: text} that the text copies, or None."""
    return next((doc_id for doc_id, other in articles.items()
                 if is_copy(text, other)), None)
