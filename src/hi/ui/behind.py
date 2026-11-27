"""Behind the scenes, mainly for the reviewer: a picture of the graph,
the tool calls of each turn, and tokens and cost per turn.

The picture is DOT text made from graph.get_graph(xray=True), drawn in
the browser by st.graphviz_chart, so it needs no dependency and no
network call. Run as a script, it saves the same picture for the README
(needs Graphviz's dot):

    uv run python -m hi.ui.behind
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### The graph as DOT
_OPERATIVE = "operative:"


def _label(node):
    """Short label: no 'Middleware', the hook on its own line."""
    name = {"__start__": "start", "__end__": "end"}.get(node.name, node.name)
    return name.replace("Middleware", "").replace(".before_model", "\n(before model)") \
               .replace(".after_model", "\n(after model)")


def _node(node_id, node):
    shape = "oval" if node.name in ("__start__", "__end__") else "box"
    return f'  "{node_id}" [label="{_label(node)}", shape={shape}];'


def graph_dot(graph):
    """DOT text of the compiled graph, the operative's own nodes in a
    cluster, conditional edges dashed."""
    drawable = graph.get_graph(xray=True)
    outer = [_node(i, n) for i, n in drawable.nodes.items() if not i.startswith(_OPERATIVE)]
    inner = [_node(i, n) for i, n in drawable.nodes.items() if i.startswith(_OPERATIVE)]
    edges = [ f'  "{e.source}" -> "{e.target}"' + (" [style=dashed];" if e.conditional else ";")
              for e in drawable.edges ]
    return "\n".join([ "digraph whodunit {",
                       '  graph [fontname="Helvetica"]; node [fontname="Helvetica", fontsize=11];',
                       '  edge [color="#555555"];',
                       *outer,
                       '  subgraph cluster_operative { label="operative (create_agent)"; style=rounded;',
                       *inner, "  }", *edges, "}" ])


__all__ += ["graph_dot"]

################################################################################
### The page
import json

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from ..llm import Cost, total_cost


def _turns(messages):
    """[(the PI's message, [messages of the turn])]."""
    turns = []
    for m in messages:
        if isinstance(m, HumanMessage):
            turns.append((m, []))
        elif turns:
            turns[-1][1].append(m)
    return turns


def _tool_calls(turn):
    results = {m.tool_call_id: m.text for m in turn if isinstance(m, ToolMessage)}
    for m in turn:
        for call in getattr(m, "tool_calls", []):
            st.markdown(f"`{call['name']}` {json.dumps(call['args'], ensure_ascii=False)}")
            st.text((results.get(call["id"], "") or "")[:600])


def _cost_table(turns, costs):
    """Cost of the operative's own model calls per turn; the other calls
    (query translation, output guard, judge) together."""
    rows, counted = [], set()
    for n, (question, turn) in enumerate(turns, 1):
        ids = [m.id for m in turn if isinstance(m, AIMessage) and m.id in costs]
        counted |= set(ids)
        cost = sum((costs[i] for i in ids), Cost())
        rows.append({ "turn": n, "PI": question.text[:50], "calls": cost.calls,
                      "input tokens": cost.input_tokens, "output tokens": cost.output_tokens,
                      "USD": round(cost.usd, 4) })
    other = sum((c for i, c in costs.items() if i not in counted), Cost())
    return rows, other


def behind_page(graph, state):
    st.title("Behind the scenes")
    st.subheader("The graph")
    st.graphviz_chart(graph_dot(graph))
    st.caption("Dashed: conditional edges. The middleware that wraps calls (term gating, "
               "the per-turn tool limits, the dynamic prompt) runs inside the model and "
               "tools nodes, so it has no node of its own.")
    turns, costs = _turns(state.get("messages", [])), state.get("costs", {})
    st.subheader("Cost per turn")
    rows, other = _cost_table(turns, costs)
    if rows:
        st.dataframe(rows, hide_index=True)
    st.caption(f"Other calls (query translation, output guard, judge): {other}. "
               f"Total: {total_cost(costs)}.")
    if state.get("guard_attempts"):
        st.caption(f"The last reply was rewritten {state['guard_attempts']} time(s) by the output guard.")
    st.subheader("Tool calls")
    for n, (question, turn) in enumerate(turns, 1):
        with st.expander(f"Turn {n}: {question.text[:80]}"):
            _tool_calls(turn)


__all__ += ["behind_page"]

################################################################################
### The README picture
import subprocess

from ..static import PROJECT_DIR

PICTURE = PROJECT_DIR / "docs" / "graph.png"


def main():
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from ..agent.graph import build_graph

    class _NoModel(GenericFakeChatModel):
        """Building the graph needs a model; drawing it calls none."""
        def bind_tools(self, tools, **kwargs):
            return self

    dot = graph_dot(build_graph(_NoModel(messages=iter([]))))
    PICTURE.parent.mkdir(exist_ok=True)
    subprocess.run(["dot", "-Tpng", "-Gdpi=150", "-o", str(PICTURE)], input=dot.encode(), check=True)
    print(f"Saved {PICTURE}")


if __name__ == "__main__":
    main()
