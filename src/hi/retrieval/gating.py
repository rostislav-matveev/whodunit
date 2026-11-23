"""Query gating: finding gated entities in text.

Gated terms come from gated_terms.yaml as {entity id: [variants]}.
A variant matches when its words appear in the text as a consecutive
sequence of whole words, after normalisation.
"""

import yaml

from .text import words

__all__ = ["load_gated_terms", "entities_in", "undiscovered_in"]


def load_gated_terms(path):
    """Read gated_terms.yaml as {entity id: [variants]}."""
    with open(path, encoding="utf-8") as fd:
        return yaml.safe_load(fd) or {}


def _joined(text):
    """Normalised words joined by single spaces, padded with spaces,
    so that ' w1 w2 ' in _joined(text) is a whole-word sequence match."""
    return " " + " ".join(words(text)) + " "


def entities_in(text, gated_terms):
    """IDs of the entities with any variant in the text."""
    haystack = _joined(text)
    return { entity for entity, variants in gated_terms.items()
             if any(_joined(v) in haystack for v in variants) }


def undiscovered_in(text, gated_terms, discovered):
    """IDs of the entities in the text not yet discovered;
    empty means the text may pass."""
    return entities_in(text, gated_terms) - set(discovered)
