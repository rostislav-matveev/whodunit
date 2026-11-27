import json
import zlib

import numpy as np
import pytest

from hi.corpus.articles import write_document
from hi.corpus.ids import planted_id
from hi.retrieval.index import build_index, load_documents, load_index, save_index
from hi.retrieval.locks import allowed_mask
from hi.retrieval.search import rrf, search
from hi.retrieval.text import words


class FakeEmbedder:
    """Bag of hashed words: texts sharing words get similar vectors."""

    def encode(self, texts, prompt="", normalize_embeddings=True):
        vectors = np.zeros((len(texts), 64))
        for row, text in zip(vectors, texts):
            for w in words(text):
                row[zlib.crc32(w.encode()) % 64] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


def paragraphs(text):
    return text.split("\n\n")


def real(doc_id, title, text, lang="en"):
    return ({"id": doc_id, "title": title, "newspaper": "The Sun", "date": "1911-08-23",
             "page": 1, "url": "u", "lang": lang}, text)


@pytest.fixture
def sources(tmp_path):
    for d in ("real", "planted"):
        (tmp_path / d).mkdir()
    docs = [ real("aaa", "Painting Stolen", "The painting was stolen from the museum.\n\n"
                                            "Guards were questioned all night."),
             real("bbb", "Weather", "Fair weather in Paris, light winds."),
             real("ccc", "Vol au musée", "Le tableau a été volé au musée.", lang="fr") ]
    for meta, text in docs:
        write_document(tmp_path / "real" / f"{meta['id']}.md", meta, text)
    write_document(tmp_path / "planted" / "P1.md",
                   {"name": "P1", "synthetic": True, "date": "1911-12-02", "lang": "fr",
                    "source_label": "Reconstructed document"},
                   "Liste des ouvriers vitriers, chantier du musée.")
    write_document(tmp_path / "planted" / "P2.md",
                   {"name": "P2", "synthetic": True, "requires": ["P1"], "date": "1911-12-14",
                    "lang": "fr", "source_label": "Reconstructed document"},
                   "Rapport: le locataire vitrier, une grande malle.")
    return tmp_path


@pytest.fixture
def index(sources):
    return build_index(load_documents(sources), FakeEmbedder(), chunk=paragraphs)


def everything(index, retrieved=()):
    return allowed_mask(index.doc_ids, index.requires, retrieved)


# --- documents and building ---


def test_planted_documents_get_hashes_and_badges(index):
    p1, p2 = planted_id("P1"), planted_id("P2")
    assert index.articles[p2]["requires"] == [p1]
    assert all(c["synthetic"] for c in index.chunks if c["doc_id"] in (p1, p2))
    assert len(index.chunks) == 6 and index.embeddings.shape == (6, 64)


class CountingEmbedder(FakeEmbedder):
    """Remembers the texts it was asked to embed."""

    def __init__(self):
        self.texts = []

    def encode(self, texts, **kwargs):
        self.texts += texts
        return super().encode(texts, **kwargs)


def test_rebuild_embeds_only_new_and_edited_chunks(sources, index):
    write_document(sources / "real" / "bbb.md", *real("bbb", "Weather", "Rain in Paris."))
    write_document(sources / "real" / "ddd.md", *real("ddd", "News", "A new article."))
    embedder = CountingEmbedder()
    rebuilt = build_index(load_documents(sources), embedder, chunk=paragraphs, previous=index)
    assert [t.split("\n\n")[1] for t in embedder.texts] == ["Rain in Paris.", "A new article."]
    full = build_index(load_documents(sources), FakeEmbedder(), chunk=paragraphs)
    assert rebuilt.chunks == full.chunks
    assert np.allclose(rebuilt.embeddings, full.embeddings)


def test_duplicate_ids_fail(sources):
    write_document(sources / "real" / "copy.md", *real("aaa", "Again", "Text."))
    with pytest.raises(AssertionError, match="duplicate"):
        load_documents(sources)


# --- fusion and search ---


def test_rrf():
    scores = rrf([np.array([2, 0]), np.array([0])], size=3, k=1)
    assert scores.tolist() == [1 / 3 + 1 / 2, 0, 1 / 2]


def test_search_ranks_matching_article_first(index):
    results = search(index, FakeEmbedder(), "stolen painting", everything(index))
    assert results[0][0] == "aaa" and len(results) == 3
    assert len(results[0][1]) == 2   # all chunks of the article, best first


def test_french_article_found_by_stem(index):
    results = search(index, FakeEmbedder(), "tableaux volés", everything(index), max_articles=1)
    assert results[0][0] == "ccc"


def test_rewordings_are_fused_with_the_query(index):
    alone = search(index, FakeEmbedder(), "fair winds", everything(index), max_articles=1)
    fused = search(index, FakeEmbedder(), "fair winds", everything(index), max_articles=1,
                   variants=["tableau volé au musée", "le tableau a été volé"])
    assert alone[0][0] == "bbb" and fused[0][0] == "ccc"


def test_locked_document_unlocks_after_requirement(index):
    query = "locataire vitrier malle"
    p2 = planted_id("P2")
    locked = search(index, FakeEmbedder(), query, everything(index), max_articles=10)
    assert p2 not in dict(locked)
    unlocked = search(index, FakeEmbedder(), query, everything(index, {planted_id("P1")}))
    assert unlocked[0][0] == p2


# --- saving ---


def test_save_and_load(index, tmp_path):
    save_index(index, tmp_path / "idx")
    loaded = load_index(tmp_path / "idx")
    assert loaded.chunks == index.chunks and loaded.articles == index.articles
    assert np.array_equal(loaded.embeddings, index.embeddings)


def test_load_fails_on_other_embedding_model(index, tmp_path):
    save_index(index, tmp_path / "idx")
    meta_path = tmp_path / "idx" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps(meta | {"embedding_model": "other/model"}))
    with pytest.raises(ValueError, match="rebuild"):
        load_index(tmp_path / "idx")
