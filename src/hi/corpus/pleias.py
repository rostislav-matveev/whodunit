"""French issues from PleIAs French-PD-Newspapers (a Hugging Face
dataset): Gallica's OCR of whole newspaper issues, without page breaks,
spread at random over 320 parquet files of about 900 MB.

Gallica blocks scripted requests, so instead of searching it we read
every file once, keep the issues of the case's years, and match those
against the French search keywords of the case:

    uv run python -m hi.corpus.pleias

Kept issues go to data/pleias/issues/<file>.parquet; a file already
there is not read again, so an interrupted run resumes, and changed
keywords, or dates within the kept years, only need a rerun, which
downloads nothing (other years need the issues/ folder deleted). Matches
go to data/pleias/matches.jsonl, which fetch reads.
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### Keeping the issues of the case's years
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..static import PLEIAS_DIR, PLEIAS_REPO

_COLUMNS = ["file_id", "title", "date", "complete_text"]
_ISSUES = PLEIAS_DIR / "issues"


_HEAD_CHARS = 3000   # the start of an issue, where the masthead gives its date


def keep_years(table, years):
    """Rows of the years, given as strings: by their date (YYYY, YYYY-MM
    or YYYY-MM-DD), or, in the files without metadata (only ID and text),
    by one of the years in the start of the text; those are dated from
    the text when matching."""
    ### a column without any value has the type null in those files
    table = table.cast(pa.schema([(name, pa.string()) for name in table.column_names]))
    if table["date"].null_count < table.num_rows:
        year = pc.utf8_slice_codeunits(table["date"], 0, 4)
        return table.filter(pc.is_in(year, value_set=pa.array(years)))
    head = pc.utf8_slice_codeunits(table["complete_text"], 0, _HEAD_CHARS)
    return table.filter(pc.match_substring_regex(head, rf"\b({'|'.join(years)})\b"))


def _scan_file(fs, name, years):
    """Keep the issues of the years from one dataset file, written
    through a .part file so that an interrupted run leaves none half done."""
    path = _ISSUES / name
    with fs.open(f"datasets/{PLEIAS_REPO}/{name}") as f:
        table = keep_years(pq.read_table(f, columns=_COLUMNS), years)
    part = path.with_suffix(".part")
    pq.write_table(table, part, compression="zstd")
    part.rename(path)
    return table.num_rows


def scan(years):
    """Read the dataset files not yet kept; returns the names of those
    that failed, to be retried by a rerun."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    names = sorted(p.rsplit("/", 1)[-1] for p in fs.glob(f"datasets/{PLEIAS_REPO}/*.parquet"))
    _ISSUES.mkdir(parents=True, exist_ok=True)
    failed = []
    for n, name in enumerate(names, 1):
        if (_ISSUES / name).exists():
            continue
        ### a network error should not end a run of several hours
        try:
            _msg.info(f"{name} ({n}/{len(names)}): {_scan_file(fs, name, years)} issues kept")
        except Exception as e:
            _msg.warning(f"{name} ({n}/{len(names)}) failed: {e!r}")
            failed.append(name)
    return failed


__all__ += ["keep_years", "scan"]

################################################################################
### Matching the kept issues
import json

import re

from ..retrieval.text import words
from .american_stories import keyword_positions, keyword_terms, matching_keywords

_MONTHS = { "janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
            "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12 }
### '22 août 1911', '1er décembre 1913', in normalised words
_DATE = re.compile(rf"\b(\d{{1,2}})(?:er)? ({'|'.join(_MONTHS)}) (\d{{4}})\b")
UNKNOWN_NEWSPAPER = "Unknown newspaper"


def text_date(text):
    """ISO date of the first French date in the start of an issue, or
    None. For the issues without metadata: the masthead comes first."""
    if m := _DATE.search(" ".join(words(text[:_HEAD_CHARS]))):
        day, month, year = int(m[1]), _MONTHS[m[2]], m[3]
        return f"{year}-{month:02}-{day:02}" if 1 <= day <= 31 else None
    return None


def _hit(row, source, keywords):
    """A fetch hit for a whole issue; it has no page number."""
    ### titles read like "Le Petit Parisien : journal quotidien du soir"
    newspaper = (row["title"] or "").split(" : ")[0] or UNKNOWN_NEWSPAPER
    return { "archive": "pleias", "page_key": f"pleias-{row['file_id']}",
             "newspaper": newspaper, "date": row["date"], "page": None,
             "url": f"https://gallica.bnf.fr/ark:/12148/{row['file_id']}", "lang": "fr",
             "file_id": row["file_id"], "source": source, "keywords": keywords }


def _issue_keywords(text, terms):
    """Keywords of {keyword: terms} in a whole issue; the terms of a
    multi-word keyword must occur close together. The quick whole-text
    match goes first, as most issues match no keyword."""
    return [ keyword for keyword in matching_keywords(text, terms)
             if len(terms[keyword]) == 1 or keyword_positions(text, terms[keyword]) ]


def file_matches(path, terms, start, end):
    """Hits of the issues in a kept file, dated start to end, that match
    a keyword of {keyword: terms}. Only full dates: a monthly issue
    dated '1913-12' may be later than the cut-off. Issues without
    metadata are dated from their text, and their hits say so."""
    table = pq.read_table(path)
    for row in table.to_pylist():
        dated_from_text = row["date"] is None
        if dated_from_text:
            row["date"] = text_date(row["complete_text"]) or ""
        if len(row["date"]) != 10 or not start <= row["date"] <= end:
            continue
        if found := _issue_keywords(row["complete_text"] or "", terms):
            yield _hit(row, path.name, found) | ({"dated_from_text": True} if dated_from_text else {})


def match(terms, start, end):
    """Write the hits of all kept files to matches.jsonl."""
    path = PLEIAS_DIR / "matches.jsonl"
    part = path.with_suffix(".part")
    count = 0
    with part.open("w", encoding="utf-8") as f:
        for source in sorted(_ISSUES.glob("*.parquet")):
            for hit in file_matches(source, terms, start, end):
                f.write(json.dumps(hit, ensure_ascii=False) + "\n")
                count += 1
    part.rename(path)
    _msg.info(f"{count} matching issues")


def issue_text(hit):
    """OCR of the hit's whole issue, from its kept file."""
    table = pq.read_table(_ISSUES / hit["source"], columns=["file_id", "complete_text"],
                          filters=[("file_id", "==", hit["file_id"])])
    return table["complete_text"][0].as_py()


__all__ += ["UNKNOWN_NEWSPAPER", "text_date", "file_matches", "match", "issue_text"]

################################################################################
### Run as a script
import yaml

from ..static import CASE_DIR


def main():
    search = yaml.safe_load((CASE_DIR / "case.yaml").read_text(encoding="utf-8"))["search"]
    start, end = search["start"], search["end"]
    if failed := scan([str(y) for y in range(int(start[:4]), int(end[:4]) + 1)]):
        _msg.warning(f"{len(failed)} files failed, rerun to retry: {', '.join(failed)}")
    keywords = [ k for by_lang in search["keywords"].values() for k in by_lang.get("fr", []) ]
    match(keyword_terms(keywords), start, end)


if __name__ == "__main__":
    main()
