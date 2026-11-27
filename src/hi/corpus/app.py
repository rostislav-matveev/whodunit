"""Corpus side tool: uv run streamlit run src/hi/corpus/app.py

1. Fetch: search the archives, tick the pages to keep.
2. Extract and clean: cut articles out of the pages with an LLM; review them.
3. Build index: chunk, embed and save the index.

Parameters are in hi.static and the case's case.yaml. The same steps
run without the app as uv run python -m hi.corpus.pipeline.
"""

import pandas as pd
import streamlit as st

from hi.corpus.articles import accept_article
from hi.corpus.extract import align
from hi.corpus.fetch import page_text
from hi.corpus.pipeline import SOURCES, all_hits, extract_page, is_done, load_pending, save_pending
from hi.static import CLEANING_MODEL, CLEANING_TEMPERATURE, INDEX_DIR

################################################################################
### 1. Fetch


def fetch_step():
    st.header("1. Fetch")
    if st.button("Search archives"):
        with st.spinner("Searching"):
            st.session_state.hits = all_hits()
    hits = st.session_state.get("hits", [])
    if not hits:
        return
    ### American Stories hits carry their article text, too long to show
    table = pd.DataFrame(hits).drop(columns=["text", "keywords"], errors="ignore")
    table.insert(0, "keep", [not is_done(h) for h in hits])
    edited = st.data_editor(table, disabled=list(table.columns[1:]), hide_index=True)
    st.session_state.kept = [h for h, keep in zip(hits, edited["keep"]) if keep]


################################################################################
### 2. Extract and clean


def _extract(hits):
    from hi.llm import CostTracker, chat_model   # needs the API key, so only when used
    tracker = st.session_state.setdefault("cost", CostTracker())
    model = chat_model(CLEANING_MODEL, temperature=CLEANING_TEMPERATURE, callbacks=[tracker])
    progress = st.progress(0.0)
    for n, hit in enumerate(hits, 1):
        try:
            extract_page(model, hit)
        except Exception as e:   # network, archive or LLM: report, go on
            st.warning(f"{hit['page_key']}: {e!r}")
        progress.progress(n / len(hits), text=hit["page_key"])


def _review(key, item):
    """Raw window beside the cleaned article, with Accept and Reject."""
    hit = item["hit"]
    raw = page_text(hit)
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
    pending = load_pending()
    del pending[key]
    save_pending(pending)
    st.rerun()


def extract_step():
    st.header("2. Extract and clean")
    kept = st.session_state.get("kept", [])
    if st.button(f"Extract articles from {len(kept)} pages", disabled=not kept):
        _extract(kept)
    if "cost" in st.session_state:
        st.caption(f"Extraction so far: {st.session_state.cost.total}")
    for key, item in load_pending().items():
        _review(key, item)


################################################################################
### 3. Build index


def build_step():
    st.header("3. Build index")
    if st.button("Build index"):
        from hi.retrieval.embeddings import load_embedder
        from hi.retrieval.index import build_index, load_documents, load_index, save_index
        documents = load_documents(SOURCES)
        if not documents:
            st.warning("No documents yet: accept some articles first.")
            return
        try:
            previous = load_index(INDEX_DIR)
        except (FileNotFoundError, ValueError):   # no index yet, or another embedding model
            previous = None
        with st.spinner("Chunking and embedding"):
            index = build_index(documents, load_embedder(), previous=previous)
            save_index(index, INDEX_DIR)
        st.success(f"{len(index.articles)} documents, {len(index.chunks)} chunks "
                   f"saved to {INDEX_DIR}")


################################################################################
st.set_page_config(page_title="Whodunit corpus", layout="wide")
st.title("Whodunit corpus")
fetch_step()
extract_step()
build_step()
