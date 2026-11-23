import numpy as np

from hi.retrieval.gating import entities_in, undiscovered_in
from hi.retrieval.locks import allowed_mask
from hi.retrieval.text import normalise, query_tokens, tokens, words

### Invented terms, never the real case terms
TERMS = {"glazier": ["Jean Valcourt", "Valcourt"], "firm": ["Maison Brûlé"]}


# --- normaliser ---


def test_normalise_strips_case_and_accents():
    assert normalise("Société GÉNÉRALE") == "societe generale"


def test_words_drop_punctuation():
    assert words("Valcourt, l'ouvrier!") == ["valcourt", "l", "ouvrier"]


def test_tokens_use_language_stemmer():
    assert tokens("stolen paintings", "en") == ["stolen", "paint"]
    assert tokens("tableaux volés", "fr") == ["tableau", "vol"]


def test_query_tokens_stem_for_all_languages():
    ### English stems 'paintings' -> 'paint', French leaves 'paintings'
    assert {"paint", "painting"} <= set(query_tokens("paintings"))


# --- gating ---


def test_whole_word_match_after_normalising():
    assert entities_in("Le sieur VALCOURT, vitrier.", TERMS) == {"glazier"}
    assert entities_in("maison brule", TERMS) == {"firm"}


def test_no_match_inside_longer_word():
    assert entities_in("the Valcourtian school", TERMS) == set()


def test_multiword_variant_needs_consecutive_words():
    assert entities_in("Maison of Brûlé", TERMS) == set()


def test_undiscovered_excludes_discovered():
    text = "Valcourt worked for Maison Brule"
    assert undiscovered_in(text, TERMS, {"glazier"}) == {"firm"}
    assert undiscovered_in(text, TERMS, {"glazier", "firm"}) == set()


# --- locks ---


def test_allowed_mask():
    doc_ids = ["a", "p1", "p2", "b"]
    requires = [set(), set(), {"p1"}, set()]
    assert allowed_mask(doc_ids, requires, retrieved=set()).tolist() == [True, True, False, True]
    assert allowed_mask(doc_ids, requires, {"p1"}, dismissed={"b"}).tolist() == [True, True, True, False]
    assert allowed_mask([], [], set()).dtype == np.bool_
