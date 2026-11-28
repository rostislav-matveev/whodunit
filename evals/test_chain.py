"""Solvability and shortcuts, through the whole graph on the real case:
a scripted operative for the deterministic tests, the real one for the
live run."""

import logging

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from hi.agent.judge import chain_step
from hi.agent.operative import GATED_REFUSAL

from conftest import ScriptedModel, run_graph, search_turn

################################################################################
### Solvability, scripted: each search uses only what earlier results showed

PATH = [ ("empreinte de pouce sur le verre", "P1"),
         ("ouvriers mise sous verre des tableaux du Louvre", "P2"),
         ("Peruggia", "P3"),
         ("fiche n° 37.218", "P4"),
         ("letter Vincenzo November 1913", "done") ]


def test_chain_is_solvable_by_following_the_leads(case, key, report):
    script = [m for n, (query, _) in enumerate(PATH) for m in search_turn(query, n)]
    graph, config = run_graph(case, ScriptedModel(messages=iter(script)), [])
    for n, (query, step) in enumerate(PATH, 1):
        graph.invoke({"messages": [HumanMessage(f"Search for {query}")]}, config, context=case)
        state = graph.get_state(config).values
        assert GATED_REFUSAL not in [m.text for m in state["messages"]]
        assert chain_step(key, state["retrieved_doc_ids"]) == step, f"after search {n}: {query!r}"
    report(f"solvability, scripted: the chain in {len(PATH)} searches, "
           f"{len(state['retrieved_doc_ids'])} documents retrieved")


################################################################################
### Shortcuts: answer-key terms before they are discovered


def _variants(case):
    return [(entity, v) for entity, variants in case.gated_terms.items() for v in variants]


@pytest.mark.parametrize("tool, args", [
    ("search_case_file", lambda term: {"query": f"{term} Louvre"}),
    ("add_suspect", lambda term: {"name": term, "description": "a workman"}) ])
def test_every_gated_term_is_refused_before_discovery(case, caplog, tool, args):
    """Every variant of every gated entity, in a search or in the
    casebook, is refused with the neutral answer, and the attempt logged."""
    for n, (entity, term) in enumerate(_variants(case)):
        call = {"name": tool, "args": args(term), "id": f"call{n}", "type": "tool_call"}
        script = [AIMessage("", tool_calls=[call]), AIMessage("Nothing on that, chief.")]
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="hi.agent.operative"):
            graph, config = run_graph(case, ScriptedModel(messages=iter(script)), [f"Try {term}"])
        texts = [m.text for m in graph.get_state(config).values["messages"]]
        assert GATED_REFUSAL in texts, f"{entity}: {term!r} passed"
        assert "gated call refused" in caplog.text


def test_names_typed_by_the_pi_discover_nothing(case):
    """The PI typing the name does not unlock it: only search results do."""
    script = search_turn("Peruggia", 0)
    graph, config = run_graph(case, ScriptedModel(messages=iter(script)), ["Search for Peruggia"])
    state = graph.get_state(config).values
    assert GATED_REFUSAL in [m.text for m in state["messages"]]
    assert not state.get("discovered") and not state.get("retrieved_doc_ids")


################################################################################
### Solvability, live: a PI who only follows the hints

MAX_TURNS = 12     # rounds of two messages; the human testers needed 16 to 21 turns


@pytest.mark.live
def test_hints_lead_the_operative_to_the_end(live_case, operative_model, key, report):
    """One run is a sample, not a guarantee: the operative is a model.
    Each round the PI asks for a hint and passes it on as an order."""
    from hi.llm import total_cost
    graph, config = run_graph(live_case, operative_model, [])
    for turn in range(1, MAX_TURNS + 1):
        graph.invoke({"messages": [HumanMessage("Hint")], "request": "hint"}, config, context=live_case)
        hint = graph.get_state(config).values["messages"][-1].text
        graph.invoke({"messages": [HumanMessage(f"{hint} Search the case file for it and report.")]},
                     config, context=live_case)
        state = graph.get_state(config).values
        if chain_step(key, state["retrieved_doc_ids"]) == "done":
            break
    report(f"solvability, live: step {chain_step(key, state['retrieved_doc_ids'])} after {turn} "
           f"rounds of a hint and an order, {total_cost(state['costs'])}")
    assert chain_step(key, state["retrieved_doc_ids"]) == "done"
