"""search_case_file: hybrid search over the case's documents.

Term gating of the query is done by middleware before the tool runs;
locks, dismissals and filters are a mask applied before ranking.
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### What the model sees of an article
from ..static import CHARS_PER_TOKEN, FULL_ARTICLE_MAX_TOKENS


def _header(article):
    """'[doc:<id>] The Sun, 1911-09-10, p. 1: WORTH STOLE "MONA LISA."'"""
    page = f", p. {article['page']}" if article["page"] else ""
    badge = " (reconstructed document)" if article["synthetic"] else ""
    return f"[doc:{article['id']}] {article['label']}, {article['date']}{page}{badge}: {article['title']}"


def _shown_chunks(index, matched):
    """Matched chunks with their neighbours in the same article, in
    reading order. An article's chunks are consecutive in the index."""
    doc_id = index.doc_ids[matched[0]]
    near = {j for i in matched for j in (i - 1, i, i + 1)
            if 0 <= j < len(index.chunks) and index.doc_ids[j] == doc_id}
    return sorted(near)


def article_view(index, doc_id, matched):
    """The text the model gets for one found article: all of it when
    short, else the matched chunks and their neighbours, marked as
    truncated."""
    article = index.articles[doc_id]
    if len(article["text"]) <= FULL_ARTICLE_MAX_TOKENS * CHARS_PER_TOKEN:
        return f"{_header(article)}\n\n{article['text']}"
    parts = [index.chunks[i]["text"] for i in _shown_chunks(index, matched)]
    return f"{_header(article)} (truncated: matching parts only)\n\n" + "\n\n[…]\n\n".join(parts)


__all__ += ["article_view"]

################################################################################
### Filters
import numpy as np

from ..retrieval.locks import allowed_mask


def _filter_mask(index, language, date_from, date_to):
    """Chunks matching the optional language and date filters; dates
    are ISO strings, so they compare as text."""
    return np.array([ (language is None or c["lang"] == language)
                      and (date_from is None or c["date"] >= date_from)
                      and (date_to is None or c["date"] <= date_to)
                      for c in index.chunks ], dtype=bool)


################################################################################
### The tool
from typing import Literal

from langchain.tools import ToolRuntime, tool

from ..agent.state import Context
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from ..retrieval.gating import entities_in
from ..retrieval.search import search
from .casebook import dismissed_ids


@tool
def search_case_file(query: str, runtime: ToolRuntime[Context],
                     language: Literal["en", "fr"] | None = None,
                     date_from: str | None = None, date_to: str | None = None) -> Command:
    """Search the case file (newspaper articles and documents, English
    and French) for the query. Returns at most 3 documents, each headed
    by its [doc:<id>] citation tag. Optional filters: language, and
    dates as YYYY-MM-DD."""
    context, state = runtime.context, runtime.state
    index = context.index
    allowed = ( allowed_mask(index.doc_ids, index.requires, state.get("retrieved_doc_ids", set()),
                             dismissed_ids(state.get("casebook", {})))
                & _filter_mask(index, language, date_from, date_to) )
    found = search(index, context.embedder, query, allowed)
    views = [article_view(index, doc_id, matched) for doc_id, matched in found]
    text = "\n\n=====\n\n".join(views) if views else "No matching documents."
    _msg.info(f"search {query!r}: {[doc_id for doc_id, _ in found]}")
    ### only text the model actually got discovers gated entities
    return Command(update={
        "messages": [ToolMessage(text, tool_call_id=runtime.tool_call_id)],
        "retrieved_doc_ids": {doc_id for doc_id, _ in found},
        "discovered": entities_in(text, context.gated_terms) })


__all__ += ["search_case_file"]
