import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hi.corpus import fetch, pleias
from hi.corpus.american_stories import keyword_terms

TERMS = keyword_terms(["Joconde", "Louvre vol"])


def _issues(rows):
    """A kept-issues table from (file_id, title, date, text) rows."""
    return pa.table({ name: [row[i] for row in rows]
                      for i, name in enumerate(["file_id", "title", "date", "complete_text"]) })


def test_keep_years():
    table = _issues([ ("a", "t", "1911-08-23", ""), ("b", "t", "1912-05", ""), ("c", "t", "1913", ""),
                      ("d", "t", "1910-12-31", ""), ("e", "t", "1914-01-01", ""), ("f", "t", None, "") ])
    assert pleias.keep_years(table, ["1911", "1912", "1913"])["file_id"].to_pylist() == ["a", "b", "c"]


def test_matches_and_issue_text(tmp_path, monkeypatch):
    monkeypatch.setattr(pleias, "_ISSUES", tmp_path)
    pq.write_table(_issues([
        ("bpt1", "Le Matin : derniers télégrammes", "1911-08-23", "Le vol de la Joconde au Louvre."),
        ("bpt2", "Le Temps", "1911-08-24", "Rien."),
        ("bpt3", "Revue", "1913-12", "La Joconde."),             # month only: may be past the cut-off
        ("bpt4", "Le Temps", "1913-12-20", "La Joconde."),       # past the cut-off
    ]), tmp_path / "gallica_presse_1.parquet")
    hits = list(pleias.file_matches(tmp_path / "gallica_presse_1.parquet", TERMS, "1911-08-21", "1913-12-10"))
    assert len(hits) == 1
    hit = hits[0]
    assert hit["page_key"] == "pleias-bpt1" and hit["newspaper"] == "Le Matin" and hit["page"] is None
    assert hit["keywords"] == ["Joconde", "Louvre vol"] and hit["url"].endswith("/ark:/12148/bpt1")
    assert fetch.page_text(hit) == "Le vol de la Joconde au Louvre."


def test_french_search_reads_the_matches(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "PLEIAS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        fetch.search_keyword("theft", "fr", "Joconde", "1911-08-21", "1913-12-10")
    (tmp_path / "matches.jsonl").write_text('{"date": "1911-08-23", "keywords": ["Joconde"]}\n')
    assert fetch.search_keyword("theft", "fr", "Joconde", "1911-08-21", "1913-12-10")[0]["group"] == "theft"
