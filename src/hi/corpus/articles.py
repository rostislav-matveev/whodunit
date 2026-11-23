"""Article files: front matter plus text, and accepting new articles.

Layout under a case's sources directory:
    raw/<page_key>.txt   page OCR exactly as pulled, write-once
    real/<id>.md         cleaned article with front matter
    planted/<name>.md    planted documents
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### Front matter files
import yaml


def read_document(path):
    """Return (front matter dict, text) of a document file."""
    ### the file is '---\n<yaml>---\n\n<text>'
    _, front, text = path.read_text(encoding="utf-8").split("---\n", 2)
    return yaml.safe_load(front), text.strip()


def write_document(path, meta, text):
    front = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False)
    path.write_text(f"---\n{front}---\n\n{text.strip()}\n", encoding="utf-8")


__all__ += ["read_document", "write_document"]

################################################################################
### Accepting an article
from .dedup import find_copy
from .ids import real_id


def _raw_file(hit):
    """Path of the hit's raw page, relative to the sources directory."""
    return f"raw/{hit['page_key']}.txt"


def _printing(meta):
    """Where one printing of a story appeared."""
    return {k: meta[k] for k in ("newspaper", "date", "page", "url")}


def _real_texts(sources):
    """{path: text} of the accepted real articles."""
    return { p: read_document(p)[1]
             for p in sorted((sources / "real").glob("*.md")) }


def _article_meta(hit, raw, title, span):
    """Front matter of a new article cut from the hit's page."""
    return { "id": real_id(hit["archive"], hit["page_key"], raw, span[0]),
             "source": hit["archive"],
             "newspaper": hit["newspaper"],
             "title": title,
             "date": hit["date"],
             "page": hit["page"],
             "url": hit["url"],
             "lang": hit["lang"],
             "raw": _raw_file(hit),
             "span": list(span),
             "printings": [] }


def _write_canonical(sources, meta, text, raw):
    """Write the article file and its raw page (write-once)."""
    raw_path = sources / meta["raw"]
    raw_path.parent.mkdir(exist_ok=True)
    if not raw_path.exists():
        raw_path.write_text(raw, encoding="utf-8")
    path = sources / "real" / f"{meta['id']}.md"
    path.parent.mkdir(exist_ok=True)
    write_document(path, meta, text)
    return path


def _merge_copy(sources, meta, text, raw, copy_path):
    """Merge a new article with the copy already on file; the earlier
    printing is canonical. Returns the canonical path."""
    old_meta, old_text = read_document(copy_path)
    if str(old_meta["date"]) <= str(meta["date"]):
        old_meta["printings"].append(_printing(meta))
        write_document(copy_path, old_meta, old_text)
        return copy_path
    ### The new one is earlier and replaces the old file. The old raw
    ### page stays, as raw pages are write-once.
    meta["printings"] = [_printing(old_meta)] + old_meta["printings"]
    copy_path.unlink()
    return _write_canonical(sources, meta, text, raw)


def accept_article(sources, hit, raw, title, text, span):
    """Store an accepted article cut from the hit's raw page at span.
    Returns the path of the canonical article file, which is an earlier
    copy if the story was already on file."""
    meta = _article_meta(hit, raw, title, span)
    copy_path = find_copy(text, _real_texts(sources))
    if copy_path is None:
        return _write_canonical(sources, meta, text, raw)
    _msg.info(f"{hit['page_key']} is a copy of {copy_path.name}")
    return _merge_copy(sources, meta, text, raw, copy_path)


__all__ += ["accept_article"]
