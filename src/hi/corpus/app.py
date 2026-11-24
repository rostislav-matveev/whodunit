"""Corpus side tool: uv run streamlit run src/hi/corpus/app.py

1. Fetch: search the archives, tick the pages to keep.
2. Extract and clean: cut articles out of the pages with an LLM; review them.
3. Build index: chunk, embed and save the index.

Parameters are in hi.static and the case's case.yaml.
"""

import pandas as pd
import streamlit as st
import yaml

from hi.corpus.articles import accept_article
from hi.corpus.extract import align, extract_articles
from hi.corpus.fetch import page_text, search_keyword
from hi.static import (CASE_DIR, CLEANING_MODEL, CLEANING_TEMPERATURE,
                       FUZZY_ACCEPT_THRESHOLD, INDEX_DIR)

SOURCES = CASE_DIR / "sources"
SEARCH = yaml.safe_load((CASE_DIR / "case.yaml").read_text(encoding="utf-8"))["search"]

################################################################################
### 1. Fetch


def _keywords():
    """(group, lang, keyword) of every search keyword."""
    return [ (group, lang, keyword)
             for group, by_lang in SEARCH["keywords"].items()
             for lang, keywords in by_lang.items()
             for keyword in keywords ]


def _search_archives():
    """Hits of all keywords, each page once: the first keyword that
    found it wins. A failing keyword is reported and skipped."""
    hits = {}
    keywords = _keywords()
    progress = st.progress(0.0)
    for n, (group, lang, keyword) in enumerate(keywords, 1):
        try:
            for hit in search_keyword(group, lang, keyword, SEARCH["start"], SEARCH["end"]):
                hits.setdefault(hit["page_key"], hit)
        except Exception as e:   # the fetch code is untested: report, go on
            st.warning(f"{keyword!r}: {e!r}")
        progress.progress(n / len(keywords), text=keyword)
    return list(hits.values())


def fetch_step():
    st.header("1. Fetch")
    if st.button("Search archives"):
        st.session_state.hits = _search_archives()
    hits = st.session_state.get("hits", [])
    if not hits:
        return
    ### American Stories hits carry their article text, too long to show
    table = pd.DataFrame(hits).drop(columns=["text", "keywords"], errors="ignore")
    ### pages whose raw OCR is on file were already processed
    table.insert(0, "keep", [not (SOURCES / "raw" / f"{h['page_key']}.txt").exists()
                             for h in hits])
    edited = st.data_editor(table, disabled=list(table.columns[1:]), hide_index=True)
    st.session_state.kept = [h for h, keep in zip(hits, edited["keep"]) if keep]


################################################################################
### 2. Extract and clean


def _auto_accept(hit, candidate):
    """Articles outside the manual-review groups that match the OCR well
    are accepted without review."""
    return ( hit["group"] not in SEARCH["manual_review"] and
             candidate["score"] >= FUZZY_ACCEPT_THRESHOLD )


def _extract_page(model, hit, pending):
    """Extract the articles of one page: accept or queue for review."""
    raw = page_text(hit)
    for candidate in extract_articles(model, hit, raw):
        if _auto_accept(hit, candidate):
            accept_article(SOURCES, hit, raw, candidate["title"],
                           candidate["text"], candidate["span"])
        else:
            pending[f"{hit['page_key']}:{candidate['span'][0]}"] = candidate | {"hit": hit, "raw": raw}


def _extract(hits):
    from hi.llm import CostTracker, chat_model   # needs the API key, so only when used
    tracker = st.session_state.setdefault("cost", CostTracker())
    model = chat_model(CLEANING_MODEL, temperature=CLEANING_TEMPERATURE, callbacks=[tracker])
    pending = st.session_state.setdefault("pending", {})
    progress = st.progress(0.0)
    for n, hit in enumerate(hits, 1):
        try:
            _extract_page(model, hit, pending)
        except Exception as e:   # network, archive or LLM: report, go on
            st.warning(f"{hit['page_key']}: {e!r}")
        progress.progress(n / len(hits), text=hit["page_key"])


def _review(key, item):
    """Raw window beside the cleaned article, with Accept and Reject."""
    hit, raw = item["hit"], item["raw"]
    start, end = item["window"]
    with st.container(border=True):
        st.caption(f"{hit['newspaper']}, {hit['date']}, p. {hit['page']} · "
                   f"{hit['group']}: {hit['keyword']} · match {item['score']:.0f}")
        left, right = st.columns(2)
        left.text_area("Raw OCR", raw[start:end], height=400, disabled=True, key=f"raw-{key}")
        title = right.text_input("Headline", item["title"], key=f"title-{key}")
        text = right.text_area("Cleaned article", item["text"], height=320, key=f"text-{key}")
        accept, reject = right.columns(2)
        if accept.button("Accept", key=f"accept-{key}"):
            ### the text may have been edited, so align it again
            span, _ = align(text, raw, item["window"])
            accept_article(SOURCES, hit, raw, title, text, span)
        elif not reject.button("Reject", key=f"reject-{key}"):
            return
    del st.session_state.pending[key]
    st.rerun()


def extract_step():
    st.header("2. Extract and clean")
    kept = st.session_state.get("kept", [])
    if st.button(f"Extract articles from {len(kept)} pages", disabled=not kept):
        _extract(kept)
    if "cost" in st.session_state:
        st.caption(f"Extraction so far: {st.session_state.cost.total}")
    for key, item in list(st.session_state.get("pending", {}).items()):
        _review(key, item)


################################################################################
### 3. Build index


def build_step():
    st.header("3. Build index")
    if st.button("Build index"):
        from hi.retrieval.embeddings import load_embedder
        from hi.retrieval.index import build_index, load_documents, save_index
        documents = load_documents(SOURCES)
        if not documents:
            st.warning("No documents yet: accept some articles first.")
            return
        with st.spinner("Chunking and embedding"):
            index = build_index(documents, load_embedder())
            save_index(index, INDEX_DIR)
        st.success(f"{len(index.articles)} documents, {len(index.chunks)} chunks "
                   f"saved to {INDEX_DIR}")


################################################################################
st.set_page_config(page_title="Whodunit corpus", layout="wide")
st.title("Whodunit corpus")
fetch_step()
extract_step()
build_step()
