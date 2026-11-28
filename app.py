"""Whodunit: uv run streamlit run app.py

Pages (st.navigation): the investigation, a chat with the operative and
the documents its searches found, with Dismiss and + Evidence; the
casebook, with the evidence board, the timeline and dismissed documents;
the case file, the briefing and all documents found; behind the scenes,
the graph, tool calls and cost per turn. Export gives the
investigation as a Markdown report. In the
sidebar: new, saved and continued investigations, the Hint and Verdict
buttons, the model and the running cost. The graph's checkpointer, a
SQLite database, holds the conversations and casebooks; session_state
only the current thread ID, also kept in the URL, and UI state.
"""

import json
import re
import uuid
from datetime import date
from functools import partial

import yaml

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from hi.agent.console import load_context, tool_calls
from hi.agent.graph import build_graph, checkpointer
from hi.agent.guards import CITATION
from hi.llm import total_cost
from hi.models import Models
from hi.static import CASE_DIR, INVESTIGATIONS_DB, OPERATIVE_MODEL, TRANSLATION_MODEL
from hi.ui.documents import document_url, reading_url
from hi.tools.casebook import dismissed_ids
from hi.ui.behind import behind_page
from hi.ui.case_file import case_file_page
from hi.ui.casebook import casebook_page, document_actions
from hi.ui.export import report
from hi.ui.investigations import resume, save, saved_names
from hi.ui.look import APP_CSS

st.set_page_config(page_title="Whodunit", layout="wide")
st.html(f"<style>{APP_CSS}</style>")

################################################################################
### Loaded once per server


@st.cache_resource(show_spinner="Loading the case file and the embedding model...")
def _context():
    return load_context()


@st.cache_resource
def _translator():
    """The model that translates French documents for reading."""
    from hi.llm import chat_model
    return chat_model(TRANSLATION_MODEL, temperature=0, reasoning_effort="none")


@st.cache_resource
def _briefing():
    return yaml.safe_load((CASE_DIR / "case.yaml").read_text(encoding="utf-8"))["briefing"]


@st.cache_resource
def _checkpointer():
    """One for all models, so an investigation survives a model change."""
    return checkpointer(INVESTIGATIONS_DB)


@st.cache_resource
def _graph(model_name):
    from hi.llm import chat_model
    return build_graph(chat_model(model_name), checkpointer=_checkpointer())


def _tool_models():
    """Short names of the models that can call tools."""
    return [name for name, model in Models.items() if "tools" in model.supported_parameters]


################################################################################
### What the PI sees


def _transcript(messages):
    """(role, text, tool calls) of the PI's messages and the operative's
    replies; a reply carries the tool calls made since the PI spoke."""
    calls = []
    for m in messages:
        if isinstance(m, HumanMessage):
            calls = []
            yield "user", m.text, []
        elif isinstance(m, AIMessage):
            calls += m.tool_calls
            if m.text and not m.tool_calls:
                yield "assistant", m.text, calls


def _with_links(text, articles, retrieved):
    """Citation tags as links to the documents; a tag of a document no
    search returned stays as it is."""
    def link(match):
        if match.group(1) not in retrieved:
            return match.group(0)
        article = articles[match.group(1)]
        return f"[{article['label']}, {article['date']}]({document_url(article)})"
    return CITATION.sub(link, text)


LATEST = 10     ### documents listed beside the chat; all are in the Case file


def _found(messages, retrieved):
    """IDs of the documents returned by searches, the latest first."""
    ids = [i for m in messages if isinstance(m, ToolMessage) for i in CITATION.findall(m.text)]
    return [i for i in dict.fromkeys(reversed(ids)) if i in retrieved]


def _show_calls(calls):
    if calls:
        with st.expander(f"{len(calls)} tool calls"):
            for call in calls:
                st.text(f"{call['name']}: {json.dumps(call['args'], ensure_ascii=False)}")


def _document_line(article):
    page = f", p. {article['page']}" if article["page"] else ""
    badge = " · *reconstructed*" if article["synthetic"] else ""
    url = reading_url(article, _translator(), st.session_state.get("always_translate", False))
    return f"▸ {article['label']}, {article['date']}{page}{badge} — {article['title']} [open ↗]({url})"


################################################################################
### The page


def sidebar():
    """The model, and a place for the investigation controls above it,
    filled once the graph for the model exists."""
    with st.sidebar:
        st.title("Whodunit")
        controls = st.container()
        names = _tool_models()
        return st.selectbox("Model", names, index=names.index(OPERATIVE_MODEL)), controls


def _thread_id():
    """The investigation's thread: kept in the URL too, so a reload or a
    link to a page keeps it. Only an ID as the app makes them is taken
    from the URL, never a saved snapshot's thread."""
    if "thread_id" not in st.session_state:
        from_url = st.query_params.get("thread", "")
        st.session_state.thread_id = ( from_url if re.fullmatch(r"[0-9a-f]{32}", from_url)
                                       else uuid.uuid4().hex )
    st.query_params["thread"] = st.session_state.thread_id
    return st.session_state.thread_id


def _switch(thread_id):
    st.session_state.thread_id = thread_id
    st.query_params["thread"] = thread_id
    st.rerun()


def investigation_controls(graph, state):
    """New investigation, continue a saved one, save this one."""
    if st.button("New investigation"):
        _switch(uuid.uuid4().hex)
    name = st.selectbox("Saved investigations", saved_names(graph), index=None,
                        placeholder="Choose one")
    if st.button("Continue", disabled=name is None):
        _switch(resume(graph, name))
    new_name = st.text_input("Save this investigation as").strip()
    if st.button("Save", disabled=not (new_name and state.get("messages"))):
        save(graph, st.session_state.thread_id, new_name)
        st.toast(f"Saved as {new_name!r}")
        st.rerun()   # the new name in the list


def request_buttons(state):
    """Hint and Verdict; the Verdict reveals the solution, so it asks
    first. A request is run by the investigation page."""
    hint, verdict = st.columns(2)
    if hint.button("Hint", use_container_width=True):
        st.session_state.request = "hint"
    with verdict.popover("Verdict", use_container_width=True, disabled="verdict" in state):
        st.markdown("Your casebook will be graded and the solution revealed. "
                    "The case is closed after that.")
        if st.button("Ask for the verdict"):
            st.session_state.request = "verdict"


def run_turn(graph, text, config, context, request=None):
    """Run the PI's message, or a Hint or Verdict request, through the
    graph, showing tool calls live."""
    with st.chat_message("user"):
        st.markdown(text)
    with st.status("The operative is on it...") as status:
        for namespace, update in graph.stream({"messages": [HumanMessage(text)], "request": request},
                                              config, context=context, stream_mode="updates",
                                              subgraphs=True):
            for call in tool_calls(namespace, update):
                status.write(f"{call['name']}: {json.dumps(call['args'], ensure_ascii=False)}")
    st.rerun()   # draw everything again from the new state


def investigation_page(graph, state, config, context):
    st.title("The investigation")
    messages, retrieved = state.get("messages", []), state.get("retrieved_doc_ids", set())
    articles = context.index.articles
    chat, documents = st.columns([2, 1])
    with documents:
        st.subheader("Documents found")
        dismissed = dismissed_ids(state.get("casebook", {}))
        found = _found(messages, retrieved)
        if len(found) > LATEST:
            st.caption(f"The latest {LATEST} of {len(found)}: all are in the Case file.")
        with st.spinner("Translating..."):
            for doc_id in found[:LATEST]:
                st.markdown(_document_line(articles[doc_id]) + (" · *dismissed*" if doc_id in dismissed else ""))
                if doc_id not in dismissed:
                    document_actions(graph, state, config, context, _translator(), doc_id)
    with chat:
        box = st.container(height=600)
        with box:
            for role, text, calls in _transcript(messages):
                with st.chat_message(role):
                    if role == "assistant":
                        _show_calls(calls)
                        text = _with_links(text, articles, retrieved)
                    st.markdown(text)
    if request := st.session_state.pop("request", None):
        with box:
            run_turn(graph, request.capitalize(), config, context, request)
    if text := st.chat_input("Your instructions, chief?"):
        with box:
            run_turn(graph, text, config, context)


def main():
    config = {"configurable": {"thread_id": _thread_id()}}
    context = _context()
    model, controls = sidebar()
    graph = _graph(model)
    state = graph.get_state(config).values
    with controls:
        investigation_controls(graph, state)
        request_buttons(state)
        st.download_button("Export", report(state, context.index.articles, _briefing(), date.today()),
                           file_name="whodunit.md", mime="text/markdown", use_container_width=True,
                           disabled=not state.get("messages"))
    st.sidebar.toggle("Always translate", key="always_translate",
                      help="Open French documents in English (machine translation, made once and kept)")
    st.sidebar.caption(f"Cost so far: {total_cost(state.get('costs', {}))}")
    investigation = st.Page(partial(investigation_page, graph, state, config, context),
                            title="Investigation", url_path="investigation", default=True)
    casebook = st.Page(partial(casebook_page, graph, state, config, context),
                       title="Casebook", url_path="casebook")
    case_file = st.Page(partial(case_file_page, state, context, _briefing(), _translator()),
                        title="Case file", url_path="case-file")
    behind = st.Page(partial(behind_page, graph, state), title="Behind the scenes", url_path="behind")
    page = st.navigation([investigation, casebook, case_file, behind])
    ### a Hint or Verdict is answered in the chat
    if "request" in st.session_state and page.title != investigation.title:
        st.switch_page(investigation)
    page.run()


main()
