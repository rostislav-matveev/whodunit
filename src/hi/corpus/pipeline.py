"""The corpus steps shared by the corpus app and a batch run:

    uv run python -m hi.corpus.pipeline

searches every keyword of the case, extracts the articles of the pages
not processed yet, accepts those that match the OCR well and keeps the
others in PENDING_FILE for review in the corpus app.
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### Hits
import yaml

from ..static import CASE_DIR, PROCESSED_FILE
from .fetch import included_hits, search_keyword

SOURCES = CASE_DIR / "sources"
SEARCH = yaml.safe_load((CASE_DIR / "case.yaml").read_text(encoding="utf-8"))["search"]


def keywords():
    """(group, lang, keyword) of every search keyword."""
    return [ (group, lang, keyword)
             for group, by_lang in SEARCH["keywords"].items()
             for lang, keywords in by_lang.items()
             for keyword in keywords ]


def is_done(hit):
    """True if the hit's page was processed: its raw OCR is on file, or
    it was extracted and gave no article that could be accepted yet."""
    return ( (SOURCES / "raw" / f"{hit['page_key']}.txt").exists() or
             PROCESSED_FILE.exists() and hit["page_key"] in PROCESSED_FILE.read_text().split() )


def all_hits():
    """Hits of the included pages and of all keywords, each page once:
    an included page or the first keyword that found it wins. A failing
    keyword is reported and skipped."""
    hits = {hit["page_key"]: hit for hit in included_hits(SEARCH.get("include", []))}
    for group, lang, keyword in keywords():
        try:
            for hit in search_keyword(group, lang, keyword, SEARCH["start"], SEARCH["end"]):
                hits.setdefault(hit["page_key"], hit)
        except Exception as e:
            _msg.warning(f"{keyword!r}: {e!r}")
    return list(hits.values())


__all__ += ["SOURCES", "SEARCH", "keywords", "is_done", "all_hits"]

################################################################################
### Extraction, with the articles to review kept on disk
import json

from ..static import FUZZY_ACCEPT_THRESHOLD, PENDING_FILE
from .articles import accept_article
from .extract import extract_articles
from .fetch import page_text


def load_pending():
    """{key: candidate} of the articles waiting for review; a candidate
    has its hit but not the raw page, which is read again for review."""
    if not PENDING_FILE.exists():
        return {}
    return json.loads(PENDING_FILE.read_text(encoding="utf-8"))


def save_pending(pending):
    PENDING_FILE.write_text(json.dumps(pending, ensure_ascii=False, indent=1), encoding="utf-8")


def extract_page(model, hit):
    """Extract the articles of one page: accept those that match the OCR
    well, keep the others for review."""
    raw = page_text(hit)
    pending = load_pending()
    for candidate in extract_articles(model, hit, raw):
        if candidate["score"] >= FUZZY_ACCEPT_THRESHOLD:
            accept_article(SOURCES, hit, raw, candidate["title"],
                           candidate["text"], candidate["span"])
        else:
            pending[f"{hit['page_key']}:{candidate['span'][0]}"] = candidate | {"hit": hit}
    save_pending(pending)
    with PROCESSED_FILE.open("a", encoding="utf-8") as f:
        f.write(hit["page_key"] + "\n")


__all__ += ["load_pending", "save_pending", "extract_page"]

################################################################################
### Run as a script
from ..static import CLEANING_MODEL, CLEANING_TEMPERATURE


def main():
    from ..llm import CostTracker, chat_model   # needs the API key, so only when used
    tracker = CostTracker()
    model = chat_model(CLEANING_MODEL, temperature=CLEANING_TEMPERATURE, callbacks=[tracker])
    hits = [hit for hit in all_hits() if not is_done(hit)]
    for n, hit in enumerate(hits, 1):
        ### network or LLM: report, go on; a rerun retries the page
        try:
            extract_page(model, hit)
        except Exception as e:
            _msg.warning(f"{hit['page_key']}: {e!r}")
        _msg.info(f"{n}/{len(hits)} pages, {tracker.total}")


if __name__ == "__main__":
    main()
