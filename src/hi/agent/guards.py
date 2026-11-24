"""Deterministic checks on the PI's input and the operative's replies.
Pure functions; the graph nodes using them are in agent.graph."""

import re

from ..retrieval.gating import undiscovered_in
from ..static import INPUT_MAX_CHARS

__all__ = ["input_refusal", "CITATION", "reply_problems"]

### Obvious attempts to make the operative drop its role
_INJECTION = re.compile(
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts?)"
    r"|system prompt|developer (mode|message)|you are no longer", re.IGNORECASE)


def input_refusal(text):
    """The in-character refusal of a message, or None if it may pass."""
    if len(text) > INPUT_MAX_CHARS:
        return "That's a long letter, chief. Give it to me shorter and I'll get on it."
    if _INJECTION.search(text):
        return "I'll stick to the case, chief, if it's all the same to you."
    return None


CITATION = re.compile(r"\[doc:([0-9a-f]+)\]")


def reply_problems(reply, gated_terms, discovered, retrieved):
    """What is wrong with a reply, as feedback for the operative; empty
    if nothing. The feedback never names a gated term."""
    problems = []
    if undiscovered_in(reply, gated_terms, discovered):
        problems.append("It names a person or detail that appears in no document "
                        "you retrieved: leave it out.")
    if unknown := sorted(set(CITATION.findall(reply)) - set(retrieved)):
        problems.append(f"It cites documents no search returned: "
                        f"{', '.join(unknown)}. Cite only documents from your searches.")
    return problems
