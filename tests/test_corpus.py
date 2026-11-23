from types import SimpleNamespace

from hi.corpus.articles import accept_article, read_document, write_document
from hi.corpus.dedup import find_copy, is_copy
from hi.corpus.extract import align, extract_articles, hit_windows
from hi.corpus.ids import planted_id, real_id

STORY = ("PARIS, Aug. 22. The famous painting disappeared from the museum "
         "yesterday and the police are questioning the guards.\n\n"
         "No trace of the thief has been found.")
RAW = ("ADVERTISEMENTS soap and shoes\n" + "PARIS, Aug. 22. The fa-\nmous painting "
       "disappeared from the mu-\nseum yesterday and the police are question-\ning "
       "the guards.\nNo trace of the thief has been found.\nOTHER NEWS: weather fair")


def make_hit(**kw):
    hit = { "archive": "loc", "page_key": "loc-sn1-1911-08-23-p1", "newspaper": "The Sun",
            "date": "1911-08-23", "page": 1, "url": "https://example.org/p1", "lang": "en",
            "keyword": "painting museum" }
    return hit | kw


# --- IDs ---


def test_ids_are_short_stable_and_distinct():
    a = real_id("loc", "k", "raw text", 10)
    assert len(a) == 16 and a == real_id("loc", "k", "raw text", 10)
    assert a != real_id("loc", "k", "raw text", 11)
    assert planted_id("P1") != planted_id("P2")


# --- deduplication ---


def test_copy_with_cut_ending():
    opening = STORY + "\n\n" + "The prefect visited the museum again. " * 5
    assert is_copy(opening + "\n\nThe end, as one paper printed it.",
                   opening + "\n\nA much longer ending, as another paper printed it. " * 3)
    assert not is_copy("The weather in Paris was fair.", STORY)
    assert find_copy(STORY.upper(), {"x": "other", "y": STORY}) == "y"


def test_shared_dateline_is_not_a_copy():
    one = "PARIS, Aug. 22.\n\nThe painting disappeared from the museum yesterday."
    other = "PARIS, Aug. 22.\n\nThe Chamber of Deputies debated the budget until midnight."
    assert not is_copy(one, other)


# --- files ---


def test_document_roundtrip(tmp_path):
    path = tmp_path / "a.md"
    write_document(path, {"id": "abc", "span": [1, 2]}, "Text.\n\nMore.")
    assert read_document(path) == ({"id": "abc", "span": [1, 2]}, "Text.\n\nMore.")


def test_accept_merges_copies_earliest_canonical(tmp_path):
    later = accept_article(tmp_path, make_hit(date="1911-08-24", page_key="k2"),
                           RAW, "Painting Gone", STORY, (30, 200))
    earlier = accept_article(tmp_path, make_hit(date="1911-08-23", page_key="k1"),
                             RAW, "Painting Gone", STORY, (30, 200))
    assert not later.exists()
    meta, text = read_document(earlier)
    assert meta["date"] == "1911-08-23" and text == STORY
    assert [p["date"] for p in meta["printings"]] == ["1911-08-24"]
    assert (tmp_path / "raw" / "k1.txt").read_text() == RAW

    third = accept_article(tmp_path, make_hit(date="1911-08-25", page_key="k3"),
                           RAW, "Painting Gone", STORY, (30, 200))
    assert third == earlier
    assert not (tmp_path / "raw" / "k3.txt").exists()   # only the canonical page is kept
    assert len(read_document(earlier)[0]["printings"]) == 2


# --- windows and alignment ---


def test_hit_windows_merge_and_fallback():
    raw = " " * 100 + "Louvre" + " " * 10 + "louvre" + " " * 100
    assert hit_windows(raw, "Louvre", chars=20) == [(80, 136)]
    assert hit_windows(raw + "Louvre", "Louvre", chars=20) == [(80, 136), (202, 228)]
    assert hit_windows("nothing here", "Louvre", chars=20) == [(0, 12)]


def test_align_finds_cleaned_article_in_ocr():
    span, score = align(STORY, RAW, (0, len(RAW)))
    assert score >= 85
    found = RAW[span[0]:span[1]]
    assert "painting" in found and found.endswith("found.") and "soap" not in found


def test_align_low_score_for_invented_text():
    _, score = align("The thief was a tall man with a red beard.", RAW, (0, len(RAW)))
    assert score < 85


# --- extraction with a scripted model ---


class FakeModel:
    """Answers every call with the schema filled from `reply`."""
    def __init__(self, **reply):
        self.reply = reply

    def with_structured_output(self, schema):
        return SimpleNamespace(invoke=lambda messages: schema(**self.reply))


def test_extract_articles_scores_each_article():
    invented = "The thief was a tall man with a red beard."
    model = FakeModel(articles=[{"title": "Painting Gone", "text": STORY},
                       {"title": "", "text": invented}, {"title": "", "text": " "}])
    candidates = extract_articles(model, make_hit(), RAW)
    assert [c["title"] for c in candidates] == ["Painting Gone", ""]
    assert candidates[0]["score"] >= 85 > candidates[1]["score"]


def test_clean_only_for_articles_already_cut_out():
    hit = make_hit(archive="american_stories", title="PAINTING GONE")
    raw = RAW[RAW.index("PARIS"):RAW.index("OTHER")]
    candidates = extract_articles(FakeModel(title="Painting Gone", text=STORY), hit, raw)
    assert len(candidates) == 1 and candidates[0]["window"] == (0, len(raw))
    assert candidates[0]["score"] >= 85
    assert extract_articles(FakeModel(title="", text=""), hit, raw) == []   # off topic
