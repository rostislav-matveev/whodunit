"""English articles from American Stories (Dell et al., a Hugging Face
dataset): Chronicling America pages already split into articles, one
archive of about 7 GB per year.

loc.gov blocks scripted requests, so instead of searching it we
download the year archives and keep the articles that match an English
search keyword of the case:

    uv run python -m hi.corpus.american_stories

Matches go to data/american_stories/<year>.jsonl, which fetch reads.
Archives are kept, so changed keywords only need a rerun.
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### Keyword matching
import re
import shlex

from ..retrieval.text import normalise, words
from ..static import KEYWORD_NEAR_CHARS


def _terms(keyword):
    """Terms of a keyword, each a list of normalised words; quotes make
    a phrase: '"Mona Lisa" stolen' -> [['mona', 'lisa'], ['stolen']]."""
    return [words(term) for term in shlex.split(keyword)]


def keyword_terms(keywords):
    """{keyword: terms}, computed once for matching many articles."""
    return {keyword: _terms(keyword) for keyword in keywords}


def matching_keywords(text, terms):
    """Keywords of {keyword: terms} whose terms all occur in the text as
    whole words. Words hyphenated across lines are joined first."""
    joined = " " + " ".join(words(re.sub(r"-\s*\n\s*", "", text))) + " "
    return [ keyword for keyword, keyword_term_list in terms.items()
             if all(f" {' '.join(term)} " in joined for term in keyword_term_list) ]


def _term_starts(text, term):
    """Offsets in the text where the term, a list of normalised words,
    starts. Matches whole words, ignoring case and accents."""
    found = [(normalise(m[0]), m.start()) for m in re.finditer(r"\w+", text)]
    n = len(term)
    return [ found[i][1] for i in range(len(found) - n + 1)
             if [w for w, _ in found[i:i + n]] == term ]


def keyword_positions(text, keyword_term_list, near=KEYWORD_NEAR_CHARS):
    """Offsets of the keyword's first term where all its other terms
    occur within `near` characters. In a whole newspaper issue, 'Louvre
    vol' must mean one story, not a store ad and a burglary far apart."""
    first, *others = [_term_starts(text, term) for term in keyword_term_list]
    return [ p for p in first
             if all(any(abs(q - p) <= near for q in starts) for starts in others) ]


__all__ += ["keyword_terms", "matching_keywords", "keyword_positions"]

################################################################################
### Reading a year archive
import json
import tarfile


def _newspaper(title):
    """'Albuquerque morning journal. [volume] (Albuquerque, N.M.) 1903-1922'
    -> 'Albuquerque morning journal'"""
    return re.split(r" \[| \(", title)[0].rstrip(". ")


def _scan_fields(name, scan):
    """Hit fields shared by the articles of one scan. File names read
    <date>_p<page>_<lccn>_<reel>_<date><edition>_<frame>.json;
    the page is 'pNone' when unknown."""
    stem = name.rsplit("/", 1)[-1].removesuffix(".json")
    date, page, lccn, _, issue, _ = stem.split("_")
    page = int(page[1:]) if page[1:].isdigit() else None
    url = f"https://www.loc.gov/resource/{lccn}/{date}/ed-{int(issue[8:])}/"
    return { "archive": "american_stories", "stem": stem,
             "newspaper": _newspaper(scan["lccn"]["title"]),
             "date": date, "page": page,
             "url": url + (f"?sp={page}" if page else ""),
             "lang": "en" }


def _scan_matches(name, scan, terms):
    """Hits of the articles of one scan that match a keyword."""
    shared = _scan_fields(name, scan)
    stem = shared.pop("stem")
    for article in scan["full articles"]:
        found = matching_keywords(article["article"], terms)
        if found:
            yield shared | { "page_key": f"as-{stem}-a{article['full_article_id']}",
                             "title": article["headline"], "text": article["article"],
                             "keywords": found }


def filter_archive(path, terms, start, end):
    """Hits of the articles in a year archive, dated start to end, that
    match a keyword of {keyword: terms}."""
    with tarfile.open(path, "r|gz") as tar:   # streamed: the archive is large
        for n, member in enumerate(tar, 1):
            if n % 20000 == 0:
                _msg.info(f"{path.name}: {n} files read")
            date = member.name.rsplit("/", 1)[-1][:10]
            if not member.isfile() or not start <= date <= end:
                continue
            ### a malformed scan is skipped rather than ending a long run
            try:
                scan = json.load(tar.extractfile(member))
                ### the dataset's own loader skips scans without lccn
                hits = list(_scan_matches(member.name, scan, terms)) if "lccn" in scan else []
            except (ValueError, KeyError, TypeError) as e:
                _msg.warning(f"skipped {member.name}: {e!r}")
                continue
            yield from hits


__all__ += ["filter_archive"]

################################################################################
### Download and filter, run as a script
from pathlib import Path

import yaml

from ..static import AMERICAN_STORIES_DIR, AMERICAN_STORIES_REPO, CASE_DIR


def _download_year(year):
    """Local path of a year archive; downloads resume if interrupted."""
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(AMERICAN_STORIES_REPO, f"faro_{year}.tar.gz",
                                repo_type="dataset", local_dir=AMERICAN_STORIES_DIR))


def _filter_year(year, terms, start, end):
    """Write the matches of one year to <year>.jsonl, through a .part
    file so that an interrupted run leaves no partial result."""
    archive = _download_year(year)
    path = AMERICAN_STORIES_DIR / f"{year}.jsonl"
    part = path.with_suffix(".part")
    count = 0
    with part.open("w", encoding="utf-8") as f:
        for hit in filter_archive(archive, terms, start, end):
            f.write(json.dumps(hit, ensure_ascii=False) + "\n")
            count += 1
    part.rename(path)
    _msg.info(f"{year}: {count} articles")


def main():
    search = yaml.safe_load((CASE_DIR / "case.yaml").read_text(encoding="utf-8"))["search"]
    keywords = [ k for by_lang in search["keywords"].values() for k in by_lang.get("en", []) ]
    terms = keyword_terms(keywords)
    start, end = search["start"], search["end"]
    for year in range(int(start[:4]), int(end[:4]) + 1):
        _filter_year(year, terms, start, end)


if __name__ == "__main__":
    main()
