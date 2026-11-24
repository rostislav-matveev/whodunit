"""Search hits for the corpus: English articles from the American
Stories matches (see american_stories), French pages from Gallica.

NOT TESTED for Gallica: it answered scripted requests from the
development machine with a Cloudflare block, so the response fields
below follow its documentation and were never seen. Check the
functions marked 'unverified' on the first run.

A hit is a dict: archive, page_key, newspaper, date, page, url, lang,
group, keyword; American Stories hits also have title, text and the
keywords they match.
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### HTTP
import time
import urllib.parse
import urllib.request

_USER_AGENT = "Whodunit corpus tool (student project)"


def _get(url, params=None):
    """Body of a GET request as text; waits a second first, to be polite."""
    if params:
        url += "?" + urllib.parse.urlencode(params)
    time.sleep(1)
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8", errors="replace")


################################################################################
### Chronicling America, through the American Stories matches
import json

from ..static import AMERICAN_STORIES_DIR


def _american_stories_search(keyword, start, end, count):
    """Matched articles of the keyword, `count` of them spread evenly
    over the dates, so that the first weeks do not crowd out the rest."""
    paths = sorted(AMERICAN_STORIES_DIR.glob("*.jsonl"))
    if not paths:
        raise FileNotFoundError("no American Stories matches: run "
                                "uv run python -m hi.corpus.american_stories")
    hits = [ json.loads(line) for path in paths
             for line in path.read_text(encoding="utf-8").splitlines() ]
    hits = sorted( (h for h in hits if keyword in h["keywords"] and start <= h["date"] <= end),
                   key=lambda h: h["date"] )
    return hits[::max(1, -(-len(hits) // count))]   # ceiling: at most count


def _american_stories_text(hit):
    """The article's own OCR, headline first: it is already cut out of
    the page, but the dataset keeps the headline apart."""
    return f"{hit['title']}\n\n{hit['text']}" if hit["title"].strip() else hit["text"]


################################################################################
### Gallica: SRU search for issues, ContentSearch for pages in an issue
import html
import re
import xml.etree.ElementTree as ET

_GALLICA = "https://gallica.bnf.fr"
_DC = "{http://purl.org/dc/elements/1.1/}"


def _gallica_issues(keyword, start, end, count):
    """(ark, newspaper, date) of the issues matching the keyword (unverified)."""
    query = ( f'gallica all "{keyword}" and dc.type all "fascicule" '
              f'and gallicapublication_date>="{start.replace("-", "/")}" '
              f'and gallicapublication_date<="{end.replace("-", "/")}"' )
    root = ET.fromstring(_get(f"{_GALLICA}/SRU", { "operation": "searchRetrieve", "version": "1.2",
                                                    "query": query, "maximumRecords": count }))
    issues = []
    for record in root.iter(f"{_DC}dc"):
        ark = record.findtext(f"{_DC}identifier").split("ark:/12148/")[1]
        ### titles read like "Le Petit Parisien : journal quotidien du soir"
        newspaper = record.findtext(f"{_DC}title").split(" : ")[0]
        issues.append((ark, newspaper, record.findtext(f"{_DC}date")))
    return issues


def _gallica_pages(ark, keyword):
    """Numbers of the pages of an issue that match the keyword (unverified)."""
    root = ET.fromstring(_get(f"{_GALLICA}/services/ContentSearch", {"ark": ark, "query": keyword}))
    ### page ids read like 'PAG_3'
    return sorted({ int(p.text.split("_")[1]) for p in root.iter("p_id") })


def _gallica_search(keyword, start, end, count):
    hits = []
    for ark, newspaper, date in _gallica_issues(keyword, start, end, count):
        for page in _gallica_pages(ark, keyword):
            hits.append({ "archive": "gallica", "page_key": f"gallica-{ark}-f{page}",
                          "newspaper": newspaper, "date": date, "page": page,
                          "url": f"{_GALLICA}/ark:/12148/{ark}/f{page}", "lang": "fr" })
    return hits[:count]


def _gallica_page_text(hit):
    """Page OCR from Gallica's plain-text view, an HTML page (unverified)."""
    body = _get(hit["url"] + ".texteBrut")
    body = re.sub(r"<br\s*/?>|</p>", "\n", body)
    return html.unescape(re.sub(r"<[^>]+>", "", body)).strip()


################################################################################
### Both archives
from ..static import HITS_PER_KEYWORD

_SEARCH = {"en": _american_stories_search, "fr": _gallica_search}
_PAGE_TEXT = {"american_stories": _american_stories_text, "gallica": _gallica_page_text}


def search_keyword(group, lang, keyword, start, end, count=HITS_PER_KEYWORD):
    """Page hits of one keyword in the archive for its language."""
    hits = _SEARCH[lang](keyword, start, end, count)
    _msg.info(f"{keyword!r}: {len(hits)} pages")
    return [hit | {"group": group, "keyword": keyword} for hit in hits]


def page_text(hit):
    """Raw OCR of a hit, exactly as the archive returns it: the page, or
    the article for American Stories."""
    return _PAGE_TEXT[hit["archive"]](hit)


__all__ += ["search_keyword", "page_text"]
