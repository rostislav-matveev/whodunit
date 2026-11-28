"""The graph state, its reducers, and the run context shared by the
outer graph, the operative, its tools and middleware.

The casebook is plain dicts, so it is easy to checkpoint and to show:
    {"conjectures": {id: entry}, "suspects": {id: entry}}
A tool returns only what changed: a new entry in full, or for an
existing entry the changed fields, with list fields (evidence, history,
links) holding only the items to append. Several tool calls in one step
can then update the same entry without losing each other's changes.
"""

from dataclasses import dataclass
from typing import Annotated, Any, NotRequired

from langchain.agents import AgentState

from ..llm import merge_costs

__all__ = ["CaseState", "Context", "merge_by_id", "union"]


def union(old, new):
    """Reducer for sets that only grow."""
    return (old or set()) | set(new)


def _merge_entry(entry, delta):
    """Apply a delta to one casebook entry: lists are appended to
    (without repeats), other fields replaced."""
    merged = dict(entry)
    for key, value in delta.items():
        if isinstance(value, list):
            old = merged.get(key, [])
            merged[key] = old + [v for v in value if v not in old]
        else:
            merged[key] = value
    return merged


def merge_by_id(old, new):
    """Reducer for the casebook: merges entries by ID, never removes."""
    merged = {section: dict(entries) for section, entries in (old or {}).items()}
    for section, entries in new.items():
        target = merged.setdefault(section, {})
        for entry_id, delta in entries.items():
            target[entry_id] = _merge_entry(target.get(entry_id, {}), delta)
    return merged


class CaseState(AgentState):
    active_conjecture: NotRequired[str | None]
    casebook: NotRequired[Annotated[dict, merge_by_id]]
    discovered: NotRequired[Annotated[set[str], union]]          # discovered entity IDs
    retrieved_doc_ids: NotRequired[Annotated[set[str], union]]
    guard_attempts: NotRequired[int]
    guard_feedback: NotRequired[str | None]
    costs: NotRequired[Annotated[dict, merge_costs]]           # AI message ID -> Cost
    request: NotRequired[str | None]      # "verdict" or "hint" with the input; reset at once
    verdict: NotRequired[dict]            # the graded casebook, once the PI asked for it
    hints_given: NotRequired[list[str]]


@dataclass
class Context:
    """What a run needs besides the state: loaded once, never
    checkpointed. The gated terms live here, not in the state, so they
    never reach a prompt."""
    index: Any            # retrieval.index.Index
    embedder: Any         # see retrieval.embeddings
    gated_terms: dict     # {entity id: [variants]}
    in_world_date: str
    rewriter: Any = None  # chat model for query translation; None: no other wordings
    judge: Any = None     # chat model grading the casebook for the verdict
    guard: Any = None     # chat model checking messages and replies; None: no model checks
