"""The outer graph: deterministic steps around the operative.

    START → input_guard ──refused──→ END
                 │
                 ▼
             operative ←──fails, attempts < MAX_GUARD_ATTEMPTS──┐
                 │                                              │
                 ▼                                              │
            output_guard ───────────────────────────────────────┘
                 │      ──fails, attempts ≥ MAX_GUARD_ATTEMPTS──→ safe_fallback → END
                 ▼
                END

The router and the verdict judge come later.
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### Nodes
from typing import Literal

from langchain_core.messages import AIMessage, RemoveMessage
from langgraph.graph import END
from langgraph.types import Command

from ..retrieval.gating import undiscovered_in
from ..static import MAX_GUARD_ATTEMPTS
from .guards import input_refusal, reply_problems
from .operative import this_turn

FALLBACK = ("The operative had a bit too much to drink last night and is mumbling "
            "incoherently. Try putting the question another way.")


def input_guard(state) -> Command[Literal["operative", "__end__"]]:
    """Refuse obvious misuse in character; otherwise start the turn
    with fresh guard counters."""
    if refusal := input_refusal(state["messages"][-1].text):
        _msg.info("input refused")
        return Command(update={"messages": [AIMessage(refusal)]}, goto=END)
    return Command(update={"guard_attempts": 0, "guard_feedback": None}, goto="operative")


def _blank_leaks(turn, runtime, state):
    """Text the model wrote between tool calls that names an undiscovered
    gated term, blanked in place (same message ID); the tool calls stay."""
    gated, discovered = runtime.context.gated_terms, state.get("discovered", set())
    return [ AIMessage("", id=m.id, tool_calls=m.tool_calls)
             for m in turn[:-1] if isinstance(m, AIMessage)
             and undiscovered_in(m.text, gated, discovered) ]


def output_guard(state, runtime) -> Command[Literal["operative", "safe_fallback", "__end__"]]:
    """Check the reply. A failed reply is removed, so it never stays in
    the history, and the operative rewrites it with the reason in its
    prompt; after MAX_GUARD_ATTEMPTS failures, the fallback replies."""
    turn = this_turn(state["messages"])
    reply = turn[-1]
    problems = reply_problems(reply.text, runtime.context.gated_terms,
                              state.get("discovered", set()), state.get("retrieved_doc_ids", set()))
    if not problems:
        return Command(goto=END)
    attempts = state.get("guard_attempts", 0) + 1
    _msg.info(f"reply rejected ({attempts}): {problems}")
    update = { "messages": [RemoveMessage(id=reply.id), *_blank_leaks(turn, runtime, state)],
               "guard_attempts": attempts, "guard_feedback": " ".join(problems) }
    return Command(update=update, goto="operative" if attempts < MAX_GUARD_ATTEMPTS else "safe_fallback")


def safe_fallback(state):
    _msg.warning("output guard failed twice, fallback reply")
    return {"messages": [AIMessage(FALLBACK)]}


__all__ += ["FALLBACK"]

################################################################################
### The graph
from langgraph.graph import START, StateGraph

from .operative import build_operative
from .state import CaseState, Context


def checkpointer(path=None):
    """A checkpointer that may restore the state's Cost: in memory, or
    in the SQLite database at path."""
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    serde = JsonPlusSerializer(allowed_msgpack_modules=[("hi.llm", "Cost")])
    if path is None:
        from langgraph.checkpoint.memory import InMemorySaver
        return InMemorySaver(serde=serde)
    import sqlite3
    from langgraph.checkpoint.sqlite import SqliteSaver
    path.parent.mkdir(parents=True, exist_ok=True)
    ### Streamlit runs each rerun in its own thread; the saver locks the connection
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False), serde=serde)


def build_graph(model, checkpointer=None):
    """The compiled outer graph; run it with context=Context(...) and a
    thread_id in the config when there is a checkpointer."""
    graph = StateGraph(CaseState, context_schema=Context)
    graph.add_node("input_guard", input_guard)
    graph.add_node("operative", build_operative(model))
    graph.add_node("output_guard", output_guard)
    graph.add_node("safe_fallback", safe_fallback)
    graph.add_edge(START, "input_guard")
    graph.add_edge("operative", "output_guard")
    graph.add_edge("safe_fallback", END)
    return graph.compile(checkpointer=checkpointer)


__all__ += ["checkpointer", "build_graph"]
