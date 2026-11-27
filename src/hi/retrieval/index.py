"""The search index: built from a case's documents, saved and loaded.

Files in the index directory:
    articles.jsonl   one record per document, with its full text
    chunks.jsonl     one record per chunk: doc_id, lang, date, synthetic,
                     requires and text
    embeddings.npy   unit vectors of the chunks, one row each
    meta.json        embedding model, dimension, build date

BM25 is not saved: rebuilding it at load takes milliseconds.
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### Documents
from ..corpus.articles import read_document
from ..corpus.ids import planted_id


def _real_record(meta, text):
    return { "id": meta["id"], "title": meta["title"], "label": meta["newspaper"],
             "date": str(meta["date"]), "page": meta["page"], "url": meta["url"],
             "lang": meta["lang"], "synthetic": False, "requires": [], "text": text }


def _planted_record(meta, text):
    ### Front matter names documents ('P1'); the index only knows hashes
    return { "id": planted_id(meta["name"]), "title": meta.get("title", ""),
             "label": meta["source_label"], "date": str(meta["date"]),
             "page": None, "url": None, "lang": meta["lang"], "synthetic": True,
             "requires": [planted_id(n) for n in meta.get("requires", [])],
             "text": text }


def load_documents(sources):
    """Index records of all real and planted documents of a case."""
    records = ( [_real_record(*read_document(p)) for p in sorted((sources / "real").glob("*.md"))] +
                [_planted_record(*read_document(p)) for p in sorted((sources / "planted").glob("*.md"))] )
    ids = [r["id"] for r in records]
    ### catches bugs such as a document imported twice
    assert len(ids) == len(set(ids)), "duplicate document IDs"
    return records


__all__ += ["load_documents"]

################################################################################
### The index
from dataclasses import dataclass, field

import bm25s
import numpy as np

from .text import tokens


def indexed_text(article, chunk_text):
    """What is embedded and BM25-indexed for a chunk: a header with
    source, date and headline, then the chunk."""
    return f"{article['label']}, {article['date']}. {article['title']}\n\n{chunk_text}"


def _bm25(articles, chunks):
    bm25 = bm25s.BM25()
    bm25.index([ tokens(indexed_text(articles[c["doc_id"]], c["text"]), c["lang"])
                 for c in chunks ], show_progress=False)
    return bm25


@dataclass
class Index:
    articles: dict          # doc_id -> article record
    chunks: list            # chunk records, row i of embeddings is chunk i
    embeddings: np.ndarray
    doc_ids: list = field(init=False)     # per chunk, for locks and grouping
    requires: list = field(init=False)    # per chunk, frozensets of doc_ids
    bm25: bm25s.BM25 = field(init=False)

    def __post_init__(self):
        self.doc_ids = [c["doc_id"] for c in self.chunks]
        self.requires = [frozenset(c["requires"]) for c in self.chunks]
        self.bm25 = _bm25(self.articles, self.chunks)


__all__ += ["indexed_text", "Index"]

################################################################################
### Building
from .chunking import chunk_text
from .embeddings import embed_documents


def _chunk_records(article, chunk):
    """Chunk records of one article; lock and filter fields are copied
    onto every chunk, so a planted chunk can never lose its badge."""
    return [ { "doc_id": article["id"], "lang": article["lang"], "date": article["date"],
               "synthetic": article["synthetic"], "requires": article["requires"],
               "text": text }
             for text in chunk(article["text"]) ]


def _stored_vectors(index):
    """{embedded text: vector} of a previous index, for reuse."""
    if index is None:
        return {}
    return { indexed_text(index.articles[c["doc_id"]], c["text"]): vector
             for c, vector in zip(index.chunks, index.embeddings) }


def build_index(documents, embedder, chunk=chunk_text, previous=None):
    """Index of the documents; `chunk` splits a text into chunk texts.
    A chunk whose embedded text is the same as in the `previous` index
    keeps its vector, so only new and edited chunks are embedded."""
    articles = {d["id"]: d for d in documents}
    chunks = [c for d in documents for c in _chunk_records(d, chunk)]
    texts = [indexed_text(articles[c["doc_id"]], c["text"]) for c in chunks]
    vectors = _stored_vectors(previous)
    new = [t for t in dict.fromkeys(texts) if t not in vectors]
    _msg.info(f"Embedding {len(new)} of {len(chunks)} chunks of {len(articles)} documents")
    if new:
        vectors |= dict(zip(new, embed_documents(embedder, new)))
    return Index(articles, chunks, np.stack([vectors[t] for t in texts]))


__all__ += ["build_index"]

################################################################################
### Saving and loading
import json
from datetime import date

from ..static import EMBEDDING_MODEL


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                    encoding="utf-8")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def save_index(index, directory):
    directory.mkdir(parents=True, exist_ok=True)
    _write_jsonl(directory / "articles.jsonl", index.articles.values())
    _write_jsonl(directory / "chunks.jsonl", index.chunks)
    np.save(directory / "embeddings.npy", index.embeddings)
    meta = { "embedding_model": EMBEDDING_MODEL,
             "dimension": int(index.embeddings.shape[1]),
             "build_date": date.today().isoformat() }
    (directory / "meta.json").write_text(json.dumps(meta, indent=4) + "\n", encoding="utf-8")


def load_index(directory):
    """Load a saved index; fails if it was built with another embedding
    model, whose vectors would not be comparable with the queries'."""
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    if meta["embedding_model"] != EMBEDDING_MODEL:
        raise ValueError(f"Index built with {meta['embedding_model']}, "
                         f"but the embedding model is {EMBEDDING_MODEL}: rebuild it")
    articles = {a["id"]: a for a in _read_jsonl(directory / "articles.jsonl")}
    return Index(articles, _read_jsonl(directory / "chunks.jsonl"),
                 np.load(directory / "embeddings.npy"))


__all__ += ["save_index", "load_index"]
