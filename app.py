"""Whodunit: uv run streamlit run app.py

The investigation: chat with the operative, the documents its searches
found, and in the sidebar new, saved and continued investigations, the
model and the running cost. The graph's checkpointer, a SQLite database,
holds the conversations and casebooks; session_state only the current
thread ID.
"""

import json
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from hi.agent.console import load_context, tool_calls
from hi.agent.graph import build_graph, checkpointer
from hi.agent.guards import CITATION
from hi.llm import total_cost
from hi.models import Models
from hi.static import INVESTIGATIONS_DB, OPERATIVE_MODEL
from hi.ui.documents import document_url
from hi.ui.investigations import resume, save, saved_names

st.set_page_config(page_title="Whodunit", layout="wide")

################################################################################
### Loaded once per server


@st.cache_resource(show_spinner="Loading the case file and the embedding model...")
def _context():
    return load_context()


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
    return (f"▸ {article['label']}, {article['date']}{page}{badge} — {article['title']} "
            f"[open ↗]({document_url(article)})")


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


def _switch(thread_id):
    st.session_state.thread_id = thread_id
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


def run_turn(graph, text, config, context):
    """Run the PI's message through the graph, showing tool calls live."""
    with st.chat_message("user"):
        st.markdown(text)
    with st.status("The operative is on it...") as status:
        for namespace, update in graph.stream({"messages": [HumanMessage(text)]}, config, context=context,
                                              stream_mode="updates", subgraphs=True):
            for call in tool_calls(namespace, update):
                status.write(f"{call['name']}: {json.dumps(call['args'], ensure_ascii=False)}")
    st.rerun()   # draw everything again from the new state


def main():
    st.session_state.setdefault("thread_id", uuid.uuid4().hex)
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    context = _context()
    model, controls = sidebar()
    graph = _graph(model)
    state = graph.get_state(config).values
    with controls:
        investigation_controls(graph, state)
    st.sidebar.caption(f"Cost so far: {total_cost(state.get('costs', {}))}")
    messages, retrieved = state.get("messages", []), state.get("retrieved_doc_ids", set())
    articles = context.index.articles

    chat, documents = st.columns([2, 1])
    with documents:
        st.subheader("Documents found")
        for doc_id in _found(messages, retrieved):
            st.markdown(_document_line(articles[doc_id]))
    with chat:
        box = st.container(height=600)
        with box:
            for role, text, calls in _transcript(messages):
                with st.chat_message(role):
                    if role == "assistant":
                        _show_calls(calls)
                        text = _with_links(text, articles, retrieved)
                    st.markdown(text)
    if text := st.chat_input("Your instructions, chief?"):
        with box:
            run_turn(graph, text, config, context)


main()
