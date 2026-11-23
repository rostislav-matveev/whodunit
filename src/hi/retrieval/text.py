"""Normaliser and tokeniser shared by BM25 and query gating,
so both agree on what counts as a match."""

import re
import unicodedata

import Stemmer

__all__ = ["LANGS", "normalise", "words", "tokens", "query_tokens"]

_STEMMERS = {"en": Stemmer.Stemmer("english"), "fr": Stemmer.Stemmer("french")}
LANGS = tuple(_STEMMERS)


def normalise(text):
    """Lowercase and strip accents: 'Société' -> 'societe'."""
    ### NFKD splits 'é' into 'e' + a combining accent, which is then dropped
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def words(text):
    """Normalised words of the text, punctuation dropped."""
    return re.findall(r"\w+", normalise(text))


def tokens(text, lang):
    """BM25 tokens of an article: normalised words stemmed for its language."""
    return _STEMMERS[lang].stemWords(words(text))


def query_tokens(text):
    """BM25 tokens of a query, stemmed for every corpus language,
    since one query is matched against articles in all of them."""
    return sorted({t for lang in LANGS for t in tokens(text, lang)})
