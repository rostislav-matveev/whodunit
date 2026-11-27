"""A console chat with the graph, until the Streamlit UI: uv run hi

Commands: /casebook, /cost, /hint, /verdict, /quit.
"""

import json

import yaml
from langchain_core.messages import AIMessage, HumanMessage

from ..static import (CASE_DIR, GATED_TERMS_FILE, INDEX_DIR, JUDGE_MODEL, OPERATIVE_MODEL,
                      TRANSLATION_MODEL)
from .graph import build_graph, checkpointer
from .state import Context

__all__ = ["load_context", "tool_calls", "main"]


def load_context():
    from ..retrieval.embeddings import load_embedder   # slow imports
    from ..retrieval.gating import load_gated_terms
    from ..retrieval.index import load_index
    from ..llm import chat_model
    case = yaml.safe_load((CASE_DIR / "case.yaml").read_text(encoding="utf-8"))
    return Context(index=load_index(INDEX_DIR), embedder=load_embedder(),
                   gated_terms=load_gated_terms(GATED_TERMS_FILE),
                   in_world_date=case["in_world_date"],
                   ### a rewording needs no reasoning: it would cost ten times more
                   rewriter=chat_model(TRANSLATION_MODEL, temperature=0, reasoning_effort="none"),
                   judge=chat_model(JUDGE_MODEL, temperature=0),
                   guard=chat_model(JUDGE_MODEL, temperature=0, reasoning_effort="none"))


def tool_calls(namespace, update):
    """Tool calls in a streamed update, as the operative makes them; the
    outer graph's updates (empty namespace) repeat the whole turn, so
    they are skipped."""
    if not namespace:
        return
    for node_update in update.values():
        for message in (node_update or {}).get("messages", []):
            yield from getattr(message, "tool_calls", [])


def _show_progress(namespace, update):
    for call in tool_calls(namespace, update):
        print(f"  {call['name']}: {json.dumps(call['args'], ensure_ascii=False)}")


def main():
    from ..llm import chat_model, total_cost   # needs the API key
    print("Loading the index and the embedding model...")
    context = load_context()
    graph = build_graph(chat_model(OPERATIVE_MODEL), checkpointer=checkpointer())
    config = {"configurable": {"thread_id": "console"}}
    print(f"{len(context.index.articles)} documents. Commands: /casebook, /cost, /hint, /verdict, /quit.\n")
    while (text := input("PI> ").strip()) != "/quit":
        state = graph.get_state(config).values
        if text == "/casebook":
            print(yaml.safe_dump(state.get("casebook", {}), allow_unicode=True, sort_keys=False))
        elif text == "/cost":
            print(total_cost(state.get("costs", {})))
        elif text:
            request = {"/verdict": "verdict", "/hint": "hint"}.get(text)
            message = HumanMessage(request.capitalize() if request else text)
            ### subgraphs=True also shows the operative's own steps
            for namespace, update in graph.stream({"messages": [message], "request": request}, config,
                                                  context=context, stream_mode="updates", subgraphs=True):
                _show_progress(namespace, update)
            reply = graph.get_state(config).values["messages"][-1]
            print(f"\n{reply.text if isinstance(reply, AIMessage) else reply}\n")
