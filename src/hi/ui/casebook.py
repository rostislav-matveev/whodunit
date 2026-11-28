"""The Casebook page, and the PI's own changes to the casebook: pursue a
conjecture, reopen a rejected one or a cleared suspect, add evidence,
dismiss and restore documents; and the Translate button of documents.

The PI's changes are written with graph.update_state, so the checkpoint
stays the single source of truth; they are built and checked by the
same functions as the operative's casebook tools.
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### Changes by the PI
import streamlit as st

from ..tools.casebook import (document_change, document_status, evidence_change, find_entry,
                              quote_refusal, status_change)
from .documents import document_url, english_url
from .translation import cached_translation, translate


def _apply(graph, config, update):
    """Write the PI's change, as from input_guard like a saved
    investigation, and draw the page again."""
    graph.update_state(config, update, as_node="input_guard")
    st.rerun()


def _standing(casebook):
    """{entry id: label} of the conjectures and suspects evidence can go to."""
    conjectures = { cid: f"{cid}: {c['text'][:70]}" for cid, c in casebook.get("conjectures", {}).items()
                    if c["status"] not in ("rejected", "withdrawn") }
    suspects = { sid: f"{sid}: {s['name']}" for sid, s in casebook.get("suspects", {}).items()
                 if s["status"] not in ("cleared", "withdrawn") }
    return conjectures | suspects


def _add_evidence(graph, state, config, articles, doc_id):
    entries = _standing(state.get("casebook", {}))
    if not entries:
        st.caption("Add a conjecture or a suspect first: ask the operative.")
        return
    entry_id = st.selectbox("For", entries, format_func=entries.get, key=f"entry-{doc_id}")
    quote = st.text_area("Quote, copied from the document", key=f"quote-{doc_id}")
    stance = st.radio("Stance", ["for", "against"], horizontal=True, key=f"stance-{doc_id}")
    note = st.text_input("Note", key=f"note-{doc_id}")
    if st.button("Add", key=f"add-{doc_id}", disabled=not quote.strip()):
        if refusal := quote_refusal(state, articles, doc_id, quote):
            st.error(refusal)
            return
        section, _ = find_entry(state.get("casebook", {}), entry_id)
        _apply(graph, config, {"casebook": evidence_change(section, entry_id, doc_id, quote,
                                                           stance, note)})


def translation_control(translator, article, where):
    """For a French document: its English page if translated, else a
    Translate button (a model call, then cached for good; on failure a
    notice, and the button stays to try again)."""
    if article["lang"] != "fr":
        return
    if cached_translation(article):
        where.markdown(f"[English ↗]({english_url(article)})")
    elif where.button("Translate", key=f"translate-{article['id']}", use_container_width=True):
        with st.spinner("Translating..."):
            try:
                translate(translator, article)
            except Exception as e:
                _msg.warning(f"translation of {article['id']} failed: {e!r:.300}")
                where.error("Translation failed, try again.")
                return
        st.rerun()


def document_actions(graph, state, config, context, translator, doc_id):
    """Dismiss, + Evidence and Translate under a document found by a search."""
    dismiss, evidence, english = st.columns(3)
    translation_control(translator, context.index.articles[doc_id], english)
    with dismiss.popover("Dismiss", use_container_width=True):
        reason = st.text_input("Why?", key=f"reason-{doc_id}")
        if st.button("Leave it out of searches", key=f"dismiss-{doc_id}", disabled=not reason.strip()):
            _apply(graph, config, {"casebook": document_change(state, doc_id, "dismissed", reason)})
    with evidence.popover("+ Evidence", use_container_width=True):
        _add_evidence(graph, state, config, context.index.articles, doc_id)


__all__ += ["translation_control", "document_actions"]

################################################################################
### The page


def _source(article):
    badge = " · *reconstructed*" if article["synthetic"] else ""
    return f"[{article['label']}, {article['date']}]({document_url(article)}){badge}"


def _evidence(items, articles):
    for e in items:
        mark = "for" if e["stance"] == "for" else "**against**"
        note = f" — {e['note']}" if e["note"] else ""
        st.markdown(f"- {mark}: “{e['quote']}” — {_source(articles[e['doc_id']])}{note}")


def _history(entry):
    with st.expander("History"):
        for h in entry["history"]:
            reason = f": {h['reason']}" if h["reason"] else ""
            st.markdown(f"- turn {h['turn']}, {h['change']}{reason}")


def _conjecture(graph, state, config, articles, c):
    casebook, active = state.get("casebook", {}), state.get("active_conjecture")
    grey = c["status"] == "rejected"
    pursued = " · **pursuing**" if c["id"] == active else ""
    text = f":gray[{c['text']}]" if grey else c["text"]
    st.markdown(f"**{c['id']}** · *{c['status']}*{pursued}  \n{text}")
    if c["suspects"]:
        names = [casebook["suspects"][s]["name"] for s in c["suspects"]]
        st.caption("Suspects: " + ", ".join(names))
    _evidence(c["evidence"], articles)
    if c["id"] == active:
        if st.button("Stop pursuing", key=f"unfocus-{c['id']}"):
            _apply(graph, config, {"active_conjecture": None})
    elif c["status"] == "open":
        if st.button("Pursue this", key=f"focus-{c['id']}"):
            _apply(graph, config, {"active_conjecture": c["id"]})
    elif grey and st.button("Reopen", key=f"reopen-{c['id']}"):
        delta, other = status_change(state, c["id"], "open", "reopened by the PI")
        _apply(graph, config, {"casebook": delta, **other})
    _history(c)


def _suspect(graph, state, config, articles, s):
    grey = s["status"] == "cleared"
    name = f":gray[{s['name']}]" if grey else s["name"]
    st.markdown(f"**{name}** · *{s['status']}*  \n{s['description']}")
    _evidence(s["evidence"], articles)
    if grey and st.button("Reopen", key=f"reopen-{s['id']}"):
        delta, other = status_change(state, s["id"], "person of interest", "reopened by the PI")
        _apply(graph, config, {"casebook": delta, **other})
    _history(s)


def _timeline(casebook, articles):
    events = sorted(casebook.get("events", {}).values(), key=lambda e: (e["date"], e["time"]))
    if not events:
        st.caption("No events yet: ask the operative to put dated events on the timeline.")
    for e in events:
        when = f"{e['date']} {e['time']}".rstrip()
        st.markdown(f"**{when}** — {e['text']}  \n“{e['quote']}” — {_source(articles[e['doc_id']])}")


def _dismissed(graph, state, config, articles):
    casebook = state.get("casebook", {})
    dismissed = [d for d in casebook.get("documents", {}) if document_status(casebook, d) == "dismissed"]
    if not dismissed:
        st.caption("No dismissed documents.")
    for doc_id in dismissed:
        article = articles[doc_id]
        reason = casebook["documents"][doc_id]["history"][-1]["reason"]
        st.markdown(f"{_source(article)} — {article['title']}  \n*{reason}*")
        if st.button("Restore", key=f"restore-{doc_id}"):
            _apply(graph, config, {"casebook": document_change(state, doc_id, "restored",
                                                               "restored by the PI")})


def casebook_page(graph, state, config, context):
    st.title("The casebook")
    casebook, articles = state.get("casebook", {}), context.index.articles
    conjectures, suspects, timeline, dismissed = st.tabs(
        ["Conjectures", "Suspects", "Timeline", "Dismissed documents"])
    with conjectures:
        entries = [c for c in casebook.get("conjectures", {}).values() if c["status"] != "withdrawn"]
        if not entries:
            st.caption("No conjectures yet: ask the operative to note one.")
        for c in entries:
            with st.container(border=True):
                _conjecture(graph, state, config, articles, c)
    with suspects:
        entries = [s for s in casebook.get("suspects", {}).values() if s["status"] != "withdrawn"]
        if not entries:
            st.caption("No suspects yet.")
        for s in entries:
            with st.container(border=True):
                _suspect(graph, state, config, articles, s)
    with timeline:
        _timeline(casebook, articles)
    with dismissed:
        _dismissed(graph, state, config, articles)


__all__ += ["casebook_page"]
