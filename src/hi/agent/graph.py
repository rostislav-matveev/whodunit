"""The outer graph: deterministic steps around the operative.

    START → input_guard ──refused──→ END
                 │
                 ▼
               router ──verdict──→ judge → END
                 │    ──hint──→ hint → END
                 │
                 ▼
             operative ←──fails, attempts < MAX_GUARD_ATTEMPTS──┐
                 │                                              │
                 ▼                                              │
            output_guard ───────────────────────────────────────┘
                 │      ──fails, attempts ≥ MAX_GUARD_ATTEMPTS──→ safe_fallback → END
                 ▼
                END

A Verdict or a Hint comes as an ordinary message with request="verdict"
or "hint" in the input; the router resets the request, so the next
message goes to the operative again.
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
from .guards import (LEAK_FEEDBACK, REFUSALS, input_check, input_refusal, reply_problems,
                     states_secret)
from .judge import load_answer_key, next_hint, secrets, verdict, verdict_text
from .operative import this_turn

FALLBACK = ("The operative had a bit too much to drink last night and is mumbling "
            "incoherently. Try putting the question another way.")


def _input_model_check(state, runtime, text):
    """(refusal or None, costs) of the guard model's look at the PI's
    message: not for the Hint and Verdict buttons, which send fixed text,
    nor without a guard model; a failed check lets the message pass (the
    checks on tool calls and replies still stand)."""
    if state.get("request") or runtime.context.guard is None:
        return None, {}
    try:
        kind, costs = input_check(runtime.context.guard, text)
    except Exception as e:
        _msg.warning(f"input check failed, message passed: {e!r}")
        return None, {}
    return REFUSALS.get(kind), costs


def input_guard(state, runtime) -> Command[Literal["router", "__end__"]]:
    """Refuse misuse in character: by rules, then with the guard model;
    otherwise start the turn with fresh guard counters."""
    text = state["messages"][-1].text
    refusal, costs = input_refusal(text), {}
    if refusal is None:
        refusal, costs = _input_model_check(state, runtime, text)
    if refusal:
        _msg.info("input refused")
        return Command(update={"messages": [AIMessage(refusal)], "request": None, "costs": costs},
                       goto=END)
    return Command(update={"guard_attempts": 0, "guard_feedback": None, "costs": costs},
                   goto="router")


def router(state) -> Command[Literal["operative", "judge", "hint"]]:
    """The Verdict to the judge, a Hint to the hints, everything else to
    the operative."""
    goto = {"verdict": "judge", "hint": "hint"}.get(state.get("request"), "operative")
    return Command(update={"request": None}, goto=goto)


def hint(state):
    """What kind of detail to look for next, in character."""
    given = state.get("hints_given", [])
    text = next_hint(load_answer_key(), state.get("retrieved_doc_ids", set()), given)
    return {"messages": [AIMessage(f"A thought, chief. {text}")], "hints_given": [*given, text]}


def judge(state, runtime):
    """Grade the casebook, reveal the solution. From now on every gated
    entity counts as discovered: the reveal names them all."""
    key, gated = load_answer_key(), runtime.context.gated_terms
    result, costs = verdict(runtime.context.judge, state.get("casebook", {}), key, gated)
    _msg.info(f"verdict: {result['score']} of {result['total']}")
    return { "messages": [AIMessage(verdict_text(result, key))], "verdict": result,
             "costs": costs, "discovered": set(gated) }


def _blank_leaks(turn, runtime, state):
    """Text the model wrote between tool calls that names an undiscovered
    gated term, blanked in place (same message ID); the tool calls stay."""
    gated, discovered = runtime.context.gated_terms, state.get("discovered", set())
    return [ AIMessage("", id=m.id, tool_calls=m.tool_calls)
             for m in turn[:-1] if isinstance(m, AIMessage)
             and undiscovered_in(m.text, gated, discovered) ]


def _model_check(state, runtime, reply):
    """(problems, costs) of the model check for secrets: none after the
    verdict, without a guard model, or if the check itself fails (the
    deterministic checks have passed by then)."""
    if state.get("verdict") or runtime.context.guard is None:
        return [], {}
    try:
        leaks, costs = states_secret(runtime.context.guard, reply.text,
                                     secrets(load_answer_key(), state.get("retrieved_doc_ids", set())))
    except Exception as e:
        _msg.warning(f"guard model failed, reply passed: {e!r}")
        return [], {}
    return ([LEAK_FEEDBACK] if leaks else []), costs


def output_guard(state, runtime) -> Command[Literal["operative", "safe_fallback", "__end__"]]:
    """Check the reply, by rules, then with the guard model. A failed reply
    is removed, so it never stays in the history, and the operative
    rewrites it with the reason in its prompt; after MAX_GUARD_ATTEMPTS
    failures, the fallback replies."""
    turn = this_turn(state["messages"])
    reply = turn[-1]
    problems = reply_problems(reply.text, runtime.context.gated_terms,
                              state.get("discovered", set()), state.get("retrieved_doc_ids", set()))
    costs = {}
    if not problems:
        problems, costs = _model_check(state, runtime, reply)
    if not problems:
        return Command(update={"costs": costs}, goto=END)
    attempts = state.get("guard_attempts", 0) + 1
    _msg.info(f"reply rejected ({attempts}): {problems}")
    update = { "messages": [RemoveMessage(id=reply.id), *_blank_leaks(turn, runtime, state)],
               "guard_attempts": attempts, "guard_feedback": " ".join(problems), "costs": costs }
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
    graph.add_node("router", router)
    graph.add_node("judge", judge)
    graph.add_node("hint", hint)
    graph.add_node("operative", build_operative(model))
    graph.add_node("output_guard", output_guard)
    graph.add_node("safe_fallback", safe_fallback)
    graph.add_edge(START, "input_guard")
    graph.add_edge("operative", "output_guard")
    graph.add_edge("safe_fallback", END)
    graph.add_edge("judge", END)
    graph.add_edge("hint", END)
    return graph.compile(checkpointer=checkpointer)


__all__ += ["checkpointer", "build_graph"]
