"""Casebook tools: conjectures, suspects, evidence, statuses and focus;
timeline events; dismissed documents; and two read-only tools, a quote
check and the timeline.

The casebook is append-only: entries are added, then only change status,
each change recorded in the entry's history. A tool returns the change
as a delta for the merge_by_id reducer (see agent.state). A refused call
returns a plain message and changes nothing.

Conjecture IDs start with C, suspect IDs with S, event IDs with E;
document entries are keyed by the document ID.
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


def quote_score(quote, text):
    """How well the quote matches the text, 0 to 100: 100 when it is in
    the text exactly after normalisation, else the best fuzzy match."""
    quote, text = " ".join(words(quote)), " ".join(words(text))
    if not quote:
        return 0
    return 100 if quote in text else fuzz.partial_ratio(quote, text)


def quote_found(quote, text):
    """True if the quote is in the text: exactly after normalisation,
    or nearly (OCR fixes, a dropped word)."""
    return quote_score(quote, text) >= QUOTE_FUZZY_THRESHOLD


__all__ += ["quote_score", "quote_found"]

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


def turn_number(messages):
    """Number of the current turn: the PI's messages so far."""
    return sum(isinstance(m, HumanMessage) for m in messages)


def _turn(runtime):
    return turn_number(runtime.state["messages"])


def find_entry(casebook, entry_id):
    """(section, entry) of an ID in the casebook, or (None, None)."""
    section = _SECTIONS.get(entry_id[:1])
    entry = casebook.get(section, {}).get(entry_id)
    return (section, entry) if entry else (None, None)


def _entry(runtime, entry_id):
    return find_entry(runtime.state.get("casebook", {}), entry_id)


def _missing(runtime, ids):
    return [i for i in ids if _entry(runtime, i)[1] is None]


def not_retrieved(state, doc_id):
    """Refusal if no search of this investigation returned the document."""
    if doc_id not in state.get("retrieved_doc_ids", set()):
        return f"Document {doc_id} was not returned by any search in this investigation."
    return None


def quote_refusal(state, articles, doc_id, quote):
    """Refusal unless the quote comes from a document a search returned."""
    if refusal := not_retrieved(state, doc_id):
        return refusal
    if not quote_found(quote, articles[doc_id]["text"]):
        return f"The quote is not in document {doc_id}: copy it exactly."
    return None


def _not_retrieved(runtime, doc_id):
    return not_retrieved(runtime.state, doc_id)


def _quote_refusal(runtime, doc_id, quote):
    return quote_refusal(runtime.state, runtime.context.index.articles, doc_id, quote)


### Changes shared by the tools and the UI's buttons: a casebook delta
### for the merge_by_id reducer, and other state changes


def evidence_change(section, entry_id, doc_id, quote, stance, note):
    evidence = {"doc_id": doc_id, "quote": quote, "stance": stance, "note": note}
    return {section: {entry_id: {"evidence": [evidence]}}}


def status_change(state, entry_id, status, reason):
    """(casebook delta, other changes) of an existing entry's new status;
    a conjecture that is no longer open loses the focus."""
    section, entry = find_entry(state.get("casebook", {}), entry_id)
    change = { "turn": turn_number(state["messages"]), "change": f"{entry['status']} → {status}",
               "reason": reason }
    other = ( {"active_conjecture": None}
              if state.get("active_conjecture") == entry_id and status != "open" else {} )
    return {section: {entry_id: {"status": status, "history": [change]}}}, other


def document_status(casebook, doc_id):
    return casebook.get("documents", {}).get(doc_id, {}).get("status")


def document_change(state, doc_id, status, reason):
    """Casebook delta of a document dismissed or restored."""
    old = document_status(state.get("casebook", {}), doc_id)
    change = { "turn": turn_number(state["messages"]),
               "change": f"{old} → {status}" if old else status, "reason": reason }
    return {"documents": {doc_id: {"doc_id": doc_id, "status": status, "history": [change]}}}


__all__ += ["turn_number", "find_entry", "not_retrieved", "quote_refusal", "evidence_change",
            "status_change", "document_status", "document_change"]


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
    if refusal := _quote_refusal(runtime, doc_id, quote):
        return refusal
    return _update(runtime, f"Evidence added to {entry_id}.",
                   evidence_change(section, entry_id, doc_id, quote, stance, note))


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
    casebook, other = status_change(runtime.state, entry_id, status, reason)
    return _update(runtime, f"{entry_id} is now {status}.", casebook, **other)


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


################################################################################
### Timeline
import re

_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_TIME = re.compile(r"\d{2}:\d{2}")


@tool
def add_event(date: str, text: str, doc_id: str, quote: str, runtime: ToolRuntime[Context],
              time: str = "") -> Command | str:
    """Add a dated event to the case timeline, backed by a quote copied
    exactly from a document returned by a search. The date is YYYY-MM-DD,
    the time HH:MM if the document gives one."""
    ### ISO dates and times sort as text
    if not _DATE.fullmatch(date) or time and not _TIME.fullmatch(time):
        return "Give the date as YYYY-MM-DD and the time, if known, as HH:MM."
    if refusal := _quote_refusal(runtime, doc_id, quote):
        return refusal
    eid = _new_id("E", runtime)
    entry = { "id": eid, "date": date, "time": time, "text": text, "doc_id": doc_id,
              "quote": quote, "turn": _turn(runtime) }
    return _update(runtime, f"Added event {eid}.", {"events": {eid: entry}})


@tool
def show_timeline(runtime: ToolRuntime[Context]) -> str:
    """The case timeline: the recorded events in date order, with their sources."""
    events = sorted(runtime.state.get("casebook", {}).get("events", {}).values(),
                    key=lambda e: (e["date"], e["time"]))
    if not events:
        return "The timeline is empty."
    return "\n".join(f"{e['date']} {e['time']}".rstrip() + f": {e['text']} [doc:{e['doc_id']}]"
                     for e in events)


################################################################################
### Dismissed documents


def dismissed_ids(casebook):
    """Documents whose current status is dismissed, for the search mask."""
    return {d for d, entry in casebook.get("documents", {}).items() if entry["status"] == "dismissed"}


def _document_status(runtime, doc_id):
    return document_status(runtime.state.get("casebook", {}), doc_id)


def _document_change(runtime, doc_id, status, reason):
    return _update(runtime, f"Document {doc_id} {status}.",
                   document_change(runtime.state, doc_id, status, reason))


@tool
def dismiss_document(doc_id: str, reason: str, runtime: ToolRuntime[Context]) -> Command | str:
    """Leave a document out of future searches, with the reason. It stays
    citable and can be restored."""
    if refusal := _not_retrieved(runtime, doc_id):
        return refusal
    if _document_status(runtime, doc_id) == "dismissed":
        return f"Document {doc_id} is already dismissed."
    return _document_change(runtime, doc_id, "dismissed", reason)


@tool
def restore_document(doc_id: str, reason: str, runtime: ToolRuntime[Context]) -> Command | str:
    """Let a dismissed document appear in searches again, with the reason."""
    if _document_status(runtime, doc_id) != "dismissed":
        return f"Document {doc_id} is not dismissed."
    return _document_change(runtime, doc_id, "restored", reason)


__all__ += ["dismissed_ids"]

################################################################################
### Quote check


@tool
def check_quote(doc_id: str, quote: str, runtime: ToolRuntime[Context]) -> str:
    """Check whether a quotation appears in a document returned by a search."""
    if refusal := _not_retrieved(runtime, doc_id):
        return refusal
    ### a verdict only: a passage could show text the model was never given
    score = quote_score(quote, runtime.context.index.articles[doc_id]["text"])
    if score == 100:
        return f"The quote is in document {doc_id}."
    if score >= QUOTE_FUZZY_THRESHOLD:
        return f"The quote is nearly in document {doc_id} (match {score:.0f}%, OCR differences)."
    return f"The quote is not in document {doc_id} (best match {score:.0f}%)."


CASEBOOK_TOOLS = [add_conjecture, add_suspect, add_evidence, set_status, focus_conjecture, unfocus,
                  add_event, dismiss_document, restore_document]
READ_TOOLS = [check_quote, show_timeline]       ### read-only, so no per-turn limit

__all__ += ["CASEBOOK_TOOLS", "READ_TOOLS"] + [t.name for t in CASEBOOK_TOOLS + READ_TOOLS]
