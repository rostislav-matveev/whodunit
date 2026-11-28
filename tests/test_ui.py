from langchain_core.messages import AIMessage, HumanMessage

from hi.agent.graph import build_graph, checkpointer
from hi.llm import total_cost
from hi.ui.documents import render_document
from hi.ui.investigations import resume, save, saved_names
from test_agent import ScriptedModel, context  # noqa: F401 (fixture)


def test_render_document_escapes_archive_text():
    article = { "id": "aaaa000000000001", "label": "Le Gaulois", "date": "1911-09-10", "page": None,
                "url": "https://gallica.bnf.fr/x", "lang": "fr", "synthetic": True,
                "title": "<b>Titre</b>", "text": "Un <script>alert(1)</script>\n\nDeux" }
    page = render_document(article)
    assert "<script>" not in page and "&lt;script&gt;" in page and "&lt;b&gt;Titre" in page
    assert page.count("<p>") >= 2 and "Reconstructed document" in page and ", p. " not in page


def _texts(graph, thread_id):
    return [m.text for m in graph.get_state({"configurable": {"thread_id": thread_id}}).values["messages"]]


def test_saved_investigation_is_a_snapshot(context, tmp_path):
    replies = iter([AIMessage(t) for t in ("First.", "Second.", "Third.")])
    graph = build_graph(ScriptedModel(messages=replies), checkpointer=checkpointer(tmp_path / "db.sqlite"))
    ask = lambda thread, text: graph.invoke({"messages": [HumanMessage(text)]},
                                            {"configurable": {"thread_id": thread}}, context=context)
    ask("t1", "One")
    save(graph, "t1", "case A")
    ask("t1", "Two")                    # the snapshot does not follow the thread
    thread = resume(graph, "case A")
    cost = lambda t: total_cost(graph.get_state({"configurable": {"thread_id": t}}).values["costs"])
    assert cost(thread) == cost("saved:case A") and cost(thread).calls == 1
    assert _texts(graph, thread) == ["One", "First."]
    ask(thread, "Three")                # nor the thread continued from it
    assert _texts(graph, thread) == ["One", "First.", "Three", "Third."]
    assert cost(thread).calls == 2       # a later turn adds only its own call
    assert _texts(graph, "saved:case A") == ["One", "First."]
    save(graph, "t1", "case A")         # the same name replaces the snapshot
    assert _texts(graph, "saved:case A") == ["One", "First.", "Two", "Second."]
    assert saved_names(graph) == ["case A"]


def test_change_by_the_pi_holds_in_the_next_turn(context):
    from hi.tools.casebook import document_change
    from test_agent import call, calls
    doc = "aaaa000000000001"
    search = lambda n: calls(call("search_case_file", n, query="painting stolen"))
    script = iter([search(1), AIMessage("Found it."), search(2), AIMessage("Searched again.")])
    graph = build_graph(ScriptedModel(messages=script), checkpointer=checkpointer())
    config = {"configurable": {"thread_id": "t"}}
    state = graph.invoke({"messages": [HumanMessage("Search.")]}, config, context=context)
    graph.update_state(config, {"casebook": document_change(state, doc, "dismissed", "a rumour")},
                       as_node="input_guard")
    state = graph.invoke({"messages": [HumanMessage("Again.")]}, config, context=context)
    last_search = [m.text for m in state["messages"] if m.type == "tool"][-1]
    assert f"[doc:{doc}]" not in last_search and state["messages"][-1].text == "Searched again."
    assert state["casebook"]["documents"][doc]["status"] == "dismissed"


def test_report_resolves_citations_and_holds_the_casebook():
    from hi.ui.export import report
    articles = { "aaaa000000000001": { "id": "aaaa000000000001", "label": "The Sun", "date": "1911-08-23",
                                       "synthetic": False },
                 "bbbb000000000002": { "id": "bbbb000000000002", "label": "Rapport", "date": "1911-11-04",
                                       "synthetic": True } }
    evidence = {"doc_id": "bbbb000000000002", "quote": "deux heures", "stance": "for", "note": ""}
    state = { "messages": [HumanMessage("Who?"), AIMessage("Stolen [doc:aaaa000000000001].")],
              "casebook": { "conjectures": { "C1": { "id": "C1", "text": "A workman", "status": "open",
                                                     "evidence": [evidence], "suspects": [],
                                                     "history": [{"turn": 1, "change": "added",
                                                                  "reason": ""}] } } } }
    text = report(state, articles, "Paris, 1913.", "2026-11-27")
    assert "**Operative:** Stolen [The Sun, 1911-08-23 · doc:aaaa000000000001]." in text
    assert "### C1 (open)" in text and "Rapport, 1911-11-04, reconstructed" in text
    assert "## Verdict" not in text


def test_graph_dot_has_every_node_and_the_operative_cluster():
    from hi.ui.behind import graph_dot
    graph = build_graph(ScriptedModel(messages=iter([])))
    dot = graph_dot(graph)
    for node in ("input_guard", "router", "judge", "hint", "output_guard", "safe_fallback",
                 "operative:model", "operative:tools"):
        assert f'"{node}"' in dot
    assert "subgraph cluster_operative" in dot and '"router" -> "judge" [style=dashed];' in dot


class Translator:
    """Stands for the translation model; counts its calls."""
    def __init__(self):
        self.calls = 0

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    def invoke(self, messages):
        self.calls += 1
        return self.schema(title="The theft", text=f"English {self.calls}.\n\nSecond paragraph.")


def test_translation_is_cached_per_text_and_linked(tmp_path, monkeypatch):
    import hi.ui.documents as documents
    import hi.ui.translation as translation
    monkeypatch.setattr(translation, "TRANSLATION_DIR", tmp_path / "translations")
    monkeypatch.setattr(documents, "RENDERED_DIR", tmp_path / "rendered")
    article = { "id": "aaaa000000000001", "label": "Le Matin", "date": "1911-08-24", "page": 1,
                "url": None, "lang": "fr", "synthetic": False, "title": "Le vol", "text": "Un texte." }
    model = Translator()
    assert translation.translate(model, article) == translation.translate(model, article)
    assert model.calls == 1                                    # the second came from the cache
    translation.translate(model, {**article, "text": "Un autre texte."})
    assert model.calls == 2                                    # an edited text is translated again
    documents.document_url(article)
    original = (tmp_path / "rendered" / "aaaa000000000001.html").read_text()
    documents.english_url(article)
    english = (tmp_path / "rendered" / "aaaa000000000001.en.html").read_text()
    assert 'href="aaaa000000000001.en.html">English' in original
    assert "Machine translation" in english and "English 1." in english and 'lang="en"' in english
    assert documents.reading_url(article, model, always=True).endswith(".en.html")
    assert documents.reading_url(article, model, always=False).endswith("01.html")


class BrokenTranslator(Translator):
    """A translation model whose answer cannot be parsed."""
    def invoke(self, messages):
        raise ValueError("Invalid JSON: EOF while parsing an object")


def test_failed_translation_falls_back_to_the_french_page(tmp_path, monkeypatch):
    import hi.ui.documents as documents
    import hi.ui.translation as translation
    monkeypatch.setattr(translation, "TRANSLATION_DIR", tmp_path / "translations")
    monkeypatch.setattr(documents, "RENDERED_DIR", tmp_path / "rendered")
    article = { "id": "aaaa000000000002", "label": "Le Matin", "date": "1911-08-24", "page": 1,
                "url": None, "lang": "fr", "synthetic": False, "title": "Le vol", "text": "Un texte." }
    assert documents.reading_url(article, BrokenTranslator(), always=True).endswith("02.html")
    assert translation.cached_translation(article) is None    # nothing cached, so it is tried again
