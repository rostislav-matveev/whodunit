from langchain_core.messages import AIMessage

from hi.agent.judge import (candidates, chain_step, doc_ids, load_answer_key, next_hint, secrets,
                            verdict, verdict_text)
from hi.corpus.ids import planted_id
from hi.retrieval.gating import entities_in, load_gated_terms
from hi.static import GATED_TERMS_FILE

GATED = {"thief": ["Perugia", "Vincent Perugia"], "firm": ["Gobier"]}
KEY = { "culprit_weight": 5,
        "solution": { "culprit": "V. Perugia", "method": "m", "motive": "mo", "painting": "p",
                      "why_missed": "w" },
        "facts": [ { "id": "print", "statement": "A left thumb print.", "established_by": ["d1"],
                     "weight": 1 },
                   { "id": "workman", "statement": "He glazed the paintings.", "established_by": ["P1"],
                     "weight": 2 } ] }


class Judge:
    """Stands for the judge model: confirms the facts it is given."""
    def __init__(self, established):
        self.established, self.calls = established, 0

    def with_structured_output(self, schema, include_raw=False):
        self.schema = schema
        return self

    def invoke(self, messages):
        self.calls += 1
        matches = [{"fact_id": f, "established": True, "explanation": "Stated."} for f in self.established]
        return {"parsed": self.schema(matches=matches), "raw": AIMessage("", id="judge1")}


def evidence(doc_id, quote):
    return {"doc_id": doc_id, "quote": quote, "stance": "for", "note": ""}


def casebook(accused="Vincent Perugia"):
    return { "conjectures": {
                 "C1": { "id": "C1", "text": "The thief left a print", "status": "open",
                         "evidence": [evidence("d1", "a thumb print")] },
                 "C2": { "id": "C2", "text": "A glazier did it", "status": "rejected",
                         "evidence": [evidence(planted_id("P1"), "list")] } },
             "suspects": {
                 "S1": { "id": "S1", "name": accused, "description": "a workman",
                         "status": "accused", "evidence": [evidence(planted_id("P1"), "workmen")] } } }


def test_doc_ids_resolve_planted_names():
    assert doc_ids(["P1", "abc123"]) == {planted_id("P1"), "abc123"}


def test_candidates_skip_rejected_entries():
    found = candidates(casebook(), KEY["facts"])
    assert [e[0] for e in found["print"]] == ["C1"]
    assert [e[0] for e in found["workman"]] == ["S1"]   # C2 is rejected


def test_verdict_scores_facts_and_culprit():
    result, costs = verdict(Judge(["print"]), casebook(), KEY, GATED)
    assert (result["score"], result["total"]) == (1 + 5, 8) and "judge1" in costs
    assert [f["established"] for f in result["facts"]] == [True, False]
    wrong, _ = verdict(Judge([]), casebook(accused="A guard"), KEY, GATED)
    assert wrong["score"] == 0 and not wrong["culprit_found"]
    assert "You accused A guard: not the thief." in verdict_text(wrong, KEY)


def test_empty_casebook_needs_no_judge_call():
    judge = Judge([])
    result, costs = verdict(judge, {}, KEY, GATED)
    assert judge.calls == 0 and costs == {} and result["score"] == 0


def test_answer_key_is_complete():
    key = load_answer_key()
    assert key["culprit_weight"] > 0 and {"culprit", "method", "motive"} <= key["solution"].keys()
    assert all(doc_ids(f["established_by"]) for f in key["facts"])


def test_hints_follow_the_chain():
    key = load_answer_key()
    anchor, p1 = key["anchor"][0], planted_id("P1")
    assert chain_step(key, set()) == "anchor"
    assert chain_step(key, {anchor}) == "P1"
    assert chain_step(key, {anchor, p1}) == "P2"
    assert chain_step(key, {anchor, *doc_ids(["P1", "P2", "P3", "P4"])}) == "done"
    first, second = key["hints"]["P1"]
    assert next_hint(key, {anchor}, []) == first
    assert next_hint(key, {anchor}, [first]) == second
    assert next_hint(key, {anchor}, [first, second]) == second


def test_hints_name_no_gated_term():
    gated = load_gated_terms(GATED_TERMS_FILE)
    assert not [h for hints in load_answer_key()["hints"].values() for h in hints
                if entities_in(h, gated)]


def test_secrets_are_unretrieved_planted_facts_and_hidden_details():
    key = load_answer_key()
    statement = {f["id"]: f["statement"].strip() for f in key["facts"]}
    before = secrets(key, set())
    assert statement["glazing_workman"] in before and statement["left_thumbprint"] not in before
    assert set(key["never_shown"]) <= set(before)
    assert statement["glazing_workman"] not in secrets(key, {planted_id("P1")})
