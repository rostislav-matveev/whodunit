import io
import json
import tarfile

import pytest

from hi.corpus import fetch
from hi.corpus.american_stories import filter_archive, keyword_terms, matching_keywords

TERMS = keyword_terms(['"Mona Lisa"', "Louvre stolen", "Lépine"])


def test_matching_keywords():
    assert matching_keywords("The Mona Lisa was stolen from the Louvre.", TERMS) == [
        '"Mona Lisa"', "Louvre stolen"]
    assert matching_keywords("Lisa Mona; the Louvre is open.", TERMS) == []
    assert matching_keywords("Prefect LEPINE spoke.", TERMS) == ["Lépine"]   # accents, case
    assert matching_keywords("The Mona Li-\nsa is gone.", TERMS) == ['"Mona Lisa"']
    assert matching_keywords("The Louvres were stolen.", TERMS) == []        # whole words


def _scan(title, *articles):
    return { "lccn": {"title": title},
             "full articles": [ {"full_article_id": n, "headline": "", "article": text}
                                for n, text in enumerate(articles) ] }


def _archive(path, scans):
    with tarfile.open(path, "w:gz") as tar:
        for name, scan in scans.items():
            data = json.dumps(scan).encode()
            info = tarfile.TarInfo(f"faro_1911/{name}.json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_filter_archive(tmp_path):
    archive = _archive(tmp_path / "faro_1911.tar.gz", {
        "1911-08-01_p1_sn1_reel_1911080101_0001": _scan("Early. [volume]", "Mona Lisa"),
        "1911-08-23_p3_sn2_reel_1911082302_0002": _scan(
            "The Sun. [volume] (New York, N.Y.) 1833-1916", "Weather fair.", "The Mona Lisa is gone."),
        "1911-08-24_pNone_sn3_reel_1911082401_0003": {"no": "lccn"},
        "1911-08-25_pNone_sn4_reel_1911082501_0004": _scan("Odd", "Mona Lisa again"),
    })
    hits = list(filter_archive(archive, TERMS, "1911-08-21", "1913-12-10"))
    assert [h["page_key"] for h in hits] == [
        "as-1911-08-23_p3_sn2_reel_1911082302_0002-a1",
        "as-1911-08-25_pNone_sn4_reel_1911082501_0004-a0"]
    first = hits[0]
    assert first["newspaper"] == "The Sun" and first["page"] == 3
    assert first["url"] == "https://www.loc.gov/resource/sn2/1911-08-23/ed-2/?sp=3"
    assert first["keywords"] == ['"Mona Lisa"'] and first["text"] == "The Mona Lisa is gone."
    assert hits[1]["page"] is None and hits[1]["url"].endswith("/ed-1/")


def test_search_spreads_hits_over_dates(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "AMERICAN_STORIES_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        fetch.search_keyword("theft", "en", "Gioconda", "1911-08-21", "1913-12-10")
    lines = [ json.dumps({"archive": "american_stories", "page_key": f"k{d}", "date": f"1911-09-{d:02}",
                          "title": "", "text": f"t{d}" if d != 7 else "Vincenzo Peruggia, the thief",
                          "keywords": ["Gioconda"] if d != 5 else ["Picasso"]})
              for d in range(1, 13) ]
    (tmp_path / "1911.jsonl").write_text("\n".join(lines) + "\n")
    hits = fetch.search_keyword("theft", "en", "Gioconda", "1911-09-02", "1913-12-10", count=3)
    ### the page that names the thief is a misdated report: left out
    assert [h["date"] for h in hits] == ["1911-09-02", "1911-09-11"]
    assert hits[0]["group"] == "theft" and fetch.page_text(hits[0]) == "t2"
    assert [h["keyword"] for h in fetch.included_hits([{"page_key": "k3", "group": "g", "keyword": "kw"}])] \
        == ["kw"]


def test_raw_text_has_the_headline_first():
    hit = {"archive": "american_stories", "title": "STOLEN", "text": "The painting."}
    assert fetch.page_text(hit) == "STOLEN\n\nThe painting."
