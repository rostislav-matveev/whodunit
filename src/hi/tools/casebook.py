"""Casebook tools: conjectures, suspects, evidence, statuses and focus.

The casebook is append-only: entries are added, then only change status,
each change recorded in the entry's history. A tool returns the change
as a delta for the merge_by_id reducer (see agent.state). A refused call
returns a plain message and changes nothing.

Conjecture IDs start with C, suspect IDs with S.
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### Quote check
from rapidfuzz import fuzz

from ..retrieval.text import words
from ..static import QUOTE_FUZZY_THRESHOLD


def quote_found(quote, text):
    """True if the quote is in the text: exactly after normalisation,
    or nearly (OCR fixes, a dropped word)."""
    quote, text = " ".join(words(quote)), " ".join(words(text))
    return bool(quote) and (quote in text or fuzz.partial_ratio(quote, text) >= QUOTE_FUZZY_THRESHOLD)


__all__ += ["quote_found"]

################################################################################
### Helpers
import hashlib

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.types import Command

_SECTIONS = {"C": "conjectures", "S": "suspects"}
_STATUSES = { "conjectures": ("open", "supported", "rejected", "withdrawn"),
              "suspects": ("person of interest", "suspect", "cleared", "accused") }


def _new_id(prefix, runtime):
    """A short ID from the tool call ID, unique even when the model adds
    two entries in parallel calls."""
    return prefix + hashlib.sha1(runtime.tool_call_id.encode()).hexdigest()[:4]


def _turn(runtime):
    """Number of the current turn: the PI's messages so far."""
    return sum(isinstance(m, HumanMessage) for m in runtime.state["messages"])


def _entry(runtime, entry_id):
    """(section, entry) of an ID in the casebook, or (None, None)."""
    section = _SECTIONS.get(entry_id[:1])
    entry = runtime.state.get("casebook", {}).get(section, {}).get(entry_id)
    return (section, entry) if entry else (None, None)


def _missing(runtime, ids):
    return [i for i in ids if _entry(runtime, i)[1] is None]


def _update(runtime, text, casebook=None, **state):
    """The tool's answer to the model plus its changes to the state."""
    update = {"messages": [ToolMessage(text, tool_call_id=runtime.tool_call_id)], **state}
    if casebook:
        update["casebook"] = casebook
    return Command(update=update)


################################################################################
### Tools
from typing import Literal

from langchain.tools import ToolRuntime, tool

from ..agent.state import Context


@tool
def add_conjecture(text: str, runtime: ToolRuntime[Context], suspect_ids: list[str] | None = None) -> Command | str:
    """Add a conjecture (a hypothesis about the case) to the casebook,
    optionally linked to suspects by ID."""
    suspect_ids = suspect_ids or []
    if missing := _missing(runtime, suspect_ids):
        return f"Unknown suspect IDs: {', '.join(missing)}."
    cid = _new_id("C", runtime)
    entry = { "id": cid, "text": text, "status": "open", "evidence": [],
              "suspects": suspect_ids,
              "history": [{"turn": _turn(runtime), "change": "added", "reason": ""}] }
    return _update(runtime, f"Added conjecture {cid}.", {
        "conjectures": {cid: entry},
        "suspects": {sid: {"conjectures": [cid]} for sid in suspect_ids} })


@tool
def add_suspect(name: str, description: str, runtime: ToolRuntime[Context],
                conjecture_ids: list[str] | None = None) -> Command | str:
    """Add a person of interest to the casebook, with the name as written
    in the documents, optionally linked to conjectures by ID."""
    conjecture_ids = conjecture_ids or []
    if missing := _missing(runtime, conjecture_ids):
        return f"Unknown conjecture IDs: {', '.join(missing)}."
    sid = _new_id("S", runtime)
    entry = { "id": sid, "name": name, "description": description,
              "status": "person of interest", "evidence": [], "conjectures": conjecture_ids,
              "history": [{"turn": _turn(runtime), "change": "added", "reason": ""}] }
    return _update(runtime, f"Added suspect {sid}.", {
        "suspects": {sid: entry},
        "conjectures": {cid: {"suspects": [sid]} for cid in conjecture_ids} })


@tool
def add_evidence(entry_id: str, doc_id: str, quote: str, stance: Literal["for", "against"],
                 runtime: ToolRuntime[Context], note: str = "") -> Command | str:
    """Attach evidence for or against a conjecture or suspect: a quote
    copied exactly from a document returned by a search."""
    section, _ = _entry(runtime, entry_id)
    if section is None:
        return f"Unknown conjecture or suspect: {entry_id}."
    if doc_id not in runtime.state.get("retrieved_doc_ids", set()):
        return f"Document {doc_id} was not returned by any search in this investigation."
    if not quote_found(quote, runtime.context.index.articles[doc_id]["text"]):
        return f"The quote is not in document {doc_id}: copy it exactly."
    evidence = {"doc_id": doc_id, "quote": quote, "stance": stance, "note": note}
    return _update(runtime, f"Evidence added to {entry_id}.",
                   {section: {entry_id: {"evidence": [evidence]}}})


@tool
def set_status(entry_id: str, status: Literal["open", "supported", "rejected", "withdrawn",
                                              "person of interest", "suspect", "cleared", "accused"],
               reason: str, runtime: ToolRuntime[Context]) -> Command | str:
    """Change the status of a conjecture (open, supported, rejected,
    withdrawn) or a suspect (person of interest, suspect, cleared,
    accused), with the reason."""
    section, entry = _entry(runtime, entry_id)
    if section is None:
        return f"Unknown conjecture or suspect: {entry_id}."
    if status not in _STATUSES[section]:
        return f"{entry_id} can only be: {', '.join(_STATUSES[section])}."
    change = {"turn": _turn(runtime), "change": f"{entry['status']} → {status}", "reason": reason}
    ### a conjecture that is no longer open loses the focus
    state = ( {"active_conjecture": None}
              if runtime.state.get("active_conjecture") == entry_id and status != "open" else {} )
    return _update(runtime, f"{entry_id} is now {status}.",
                   {section: {entry_id: {"status": status, "history": [change]}}}, **state)


@tool
def focus_conjecture(conjecture_id: str, runtime: ToolRuntime[Context]) -> Command | str:
    """Pursue one open conjecture: gather evidence for and against it."""
    section, entry = _entry(runtime, conjecture_id)
    if section != "conjectures" or entry["status"] != "open":
        return f"{conjecture_id} is not an open conjecture."
    return _update(runtime, f"Pursuing {conjecture_id}.", active_conjecture=conjecture_id)


@tool
def unfocus(runtime: ToolRuntime[Context]) -> Command:
    """Stop pursuing the active conjecture and go back to exploring."""
    return _update(runtime, "Exploring again.", active_conjecture=None)


CASEBOOK_TOOLS = [add_conjecture, add_suspect, add_evidence, set_status, focus_conjecture, unfocus]

__all__ += ["CASEBOOK_TOOLS"] + [t.name for t in CASEBOOK_TOOLS]
