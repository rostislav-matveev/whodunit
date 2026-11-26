"""Search hits for the corpus, read from local keyword matches:
English articles from American Stories (see american_stories), French
issues from PleIAs, Gallica's OCR (see pleias). Both archives block
scripted searches, so their matches are prepared once by those modules.

A hit is a dict: archive, page_key, newspaper, date, page, url, lang,
keywords, group, keyword; American Stories hits also have title and
text, PleIAs hits file_id and source.
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### Local matches
import json

from ..static import AMERICAN_STORIES_DIR, PLEIAS_DIR
from .pleias import issue_text


def _spread_matches(paths, keyword, start, end, count):
    """Matches of the keyword in the jsonl files, `count` of them spread
    evenly over the dates, so that the first weeks do not crowd out the rest."""
    hits = [ json.loads(line) for path in paths
             for line in path.read_text(encoding="utf-8").splitlines() ]
    ### A French issue dated from its text may be from after the cut-off
    hits = sorted( (h for h in hits if keyword in h["keywords"] and start <= h["date"] <= end
                    and not h.get("dated_from_text")),
                   key=lambda h: h["date"] )
    return hits[::max(1, -(-len(hits) // count))]   # ceiling: at most count


def _american_stories_search(keyword, start, end, count):
    paths = sorted(AMERICAN_STORIES_DIR.glob("*.jsonl"))
    if not paths:
        raise FileNotFoundError("no American Stories matches: run "
                                "uv run python -m hi.corpus.american_stories")
    return _spread_matches(paths, keyword, start, end, count)


def _american_stories_text(hit):
    """The article's own OCR, headline first: it is already cut out of
    the page, but the dataset keeps the headline apart."""
    return f"{hit['title']}\n\n{hit['text']}" if hit["title"].strip() else hit["text"]


def _pleias_search(keyword, start, end, count):
    path = PLEIAS_DIR / "matches.jsonl"
    if not path.exists():
        raise FileNotFoundError("no PleIAs matches: run uv run python -m hi.corpus.pleias")
    return _spread_matches([path], keyword, start, end, count)


################################################################################
### Both archives
from ..retrieval.gating import entities_in, load_gated_terms
from ..static import GATED_TERMS_FILE, HITS_PER_KEYWORD

_SEARCH = {"en": _american_stories_search, "fr": _pleias_search}
_PAGE_TEXT = {"american_stories": _american_stories_text, "pleias": issue_text}


def page_text(hit):
    """Raw OCR of a hit, exactly as the archive has it: the article for
    American Stories, the whole issue for PleIAs."""
    return _PAGE_TEXT[hit["archive"]](hit)


_THIEF = {"thief": load_gated_terms(GATED_TERMS_FILE)["thief"]}


def _names_thief(hit):
    """True if the page names the thief: a misdated report of the arrest."""
    return bool(entities_in(page_text(hit), _THIEF))


def search_keyword(group, lang, keyword, start, end, count=HITS_PER_KEYWORD):
    """Page hits of one keyword in the archive for its language, without
    the pages that name the thief."""
    hits = [h for h in _SEARCH[lang](keyword, start, end, count) if not _names_thief(h)]
    _msg.info(f"{keyword!r}: {len(hits)} pages")
    return [hit | {"group": group, "keyword": keyword} for hit in hits]


def included_hits(entries):
    """Hits of the pages the case always includes, whatever the sampling
    (search.include in case.yaml: page_key, group, keyword)."""
    wanted = {e["page_key"]: e for e in entries}
    paths = sorted(AMERICAN_STORIES_DIR.glob("*.jsonl")) + [PLEIAS_DIR / "matches.jsonl"]
    hits = ( json.loads(line) for path in paths
             for line in path.read_text(encoding="utf-8").splitlines() )
    return [ hit | {"group": wanted[hit["page_key"]]["group"],
                    "keyword": wanted[hit["page_key"]]["keyword"]}
             for hit in hits if hit["page_key"] in wanted ]


__all__ += ["search_keyword", "page_text", "included_hits"]
