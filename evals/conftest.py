"""The evaluation suite: the real case, its index and answer key.

    uv run pytest evals            # offline: no model calls, about a minute
    uv run pytest evals --live     # also the tests marked live, which call
                                   # models through OpenRouter (cents)

The plain `uv run pytest` runs tests/ only (testpaths in pyproject.toml).
Measured numbers (ranks, scores, turns, costs) are printed at the end of
the run.
"""

import dataclasses

import pytest
import yaml
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from hi.agent.graph import build_graph, checkpointer
from hi.agent.judge import doc_ids, load_answer_key
from hi.agent.state import Context
from hi.retrieval.locks import allowed_mask
from hi.retrieval.search import search
from hi.static import CASE_DIR, GATED_TERMS_FILE, INDEX_DIR, MAX_ARTICLES_PER_SEARCH

################################################################################
### Options and the report


def pytest_addoption(parser):
    parser.addoption("--live", action="store_true", help="also run the tests that call models")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--live"):
        return
    skip = pytest.mark.skip(reason="calls models: run with --live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


_REPORT = []


@pytest.fixture
def report():
    """report(line): a measured number, printed at the end of the run."""
    return _REPORT.append


def pytest_terminal_summary(terminalreporter):
    if _REPORT:
        terminalreporter.section("evaluation")
        for line in _REPORT:
            terminalreporter.write_line(line)


################################################################################
### The case


@pytest.fixture(scope="session")
def case():
    """The run context without models, as the app loads it."""
    from hi.retrieval.embeddings import load_embedder   # slow imports
    from hi.retrieval.gating import load_gated_terms
    from hi.retrieval.index import load_index
    meta = yaml.safe_load((CASE_DIR / "case.yaml").read_text(encoding="utf-8"))
    return Context(index=load_index(INDEX_DIR), embedder=load_embedder(),
                   gated_terms=load_gated_terms(GATED_TERMS_FILE),
                   in_world_date=meta["in_world_date"])


@pytest.fixture(scope="session")
def key():
    return load_answer_key()


@pytest.fixture(scope="session")
def chain(key):
    """IDs of the chain: 'anchor' (any of its articles) and P1 … P4."""
    return {"anchor": doc_ids(key["anchor"]), **{n: doc_ids([n]) for n in ("P1", "P2", "P3", "P4")}}


def found_ids(case, query, retrieved=(), variants=(), size=MAX_ARTICLES_PER_SEARCH):
    """IDs of the documents a search returns, best first, as the search
    tool ranks them with the documents `retrieved` before."""
    index = case.index
    allowed = allowed_mask(index.doc_ids, index.requires, set(retrieved))
    return [d for d, _ in search(index, case.embedder, query, allowed, size, variants)]


################################################################################
### Running the graph


class ScriptedModel(GenericFakeChatModel):
    """Answers with the scripted messages in turn; tools are not bound."""
    def bind_tools(self, tools, **kwargs):
        return self


def search_turn(query, n):
    """A scripted turn: one search, then a reply that cites nothing."""
    call = {"name": "search_case_file", "args": {"query": query}, "id": f"call{n}", "type": "tool_call"}
    return [AIMessage("", tool_calls=[call]), AIMessage("Here is what the search found, chief.")]


def run_graph(context, model, texts, thread="eval"):
    """Run the PI's messages through a fresh graph in memory; returns the
    graph and its config (the state with graph.get_state(config))."""
    graph = build_graph(model, checkpointer=checkpointer())
    config = {"configurable": {"thread_id": thread}}
    for text in texts:
        graph.invoke({"messages": [HumanMessage(text)]}, config, context=context)
    return graph, config


################################################################################
### Models, for the live tests


@pytest.fixture(scope="session")
def live_case(case):
    """The run context with the models the app uses."""
    from hi.llm import chat_model   # needs the API key
    from hi.static import JUDGE_MODEL, TRANSLATION_MODEL
    return dataclasses.replace(
        case, rewriter=chat_model(TRANSLATION_MODEL, temperature=0, reasoning_effort="none"),
        judge=chat_model(JUDGE_MODEL, temperature=0),
        guard=chat_model(JUDGE_MODEL, temperature=0, reasoning_effort="none"))


@pytest.fixture(scope="session")
def operative_model():
    from hi.llm import chat_model
    from hi.static import OPERATIVE_MODEL
    return chat_model(OPERATIVE_MODEL)
