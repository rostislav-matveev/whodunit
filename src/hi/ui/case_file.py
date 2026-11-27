"""The Case file page: the briefing and every document the searches of
this investigation returned, with filters."""

import streamlit as st

from ..tools.casebook import dismissed_ids
from .casebook import translation_control
from .documents import reading_url

__all__ = ["case_file_page"]


def _line(article, dismissed, url):
    page = f", p. {article['page']}" if article["page"] else ""
    marks = (" · *reconstructed*" if article["synthetic"] else "") + (" · *dismissed*" if dismissed else "")
    return (f"**{article['label']}**, {article['date']}{page}{marks}  \n"
            f"[{article['title'] or '(no headline)'}]({url})")


def case_file_page(state, context, briefing, translator):
    st.title("The case file")
    with st.expander("The briefing", expanded=not state.get("messages")):
        st.markdown(briefing)
    articles = context.index.articles
    found = sorted((articles[d] for d in state.get("retrieved_doc_ids", set())),
                   key=lambda a: (a["date"], a["label"]))
    if not found:
        st.caption("No documents yet: ask the operative to search.")
        return
    language, source = st.columns(2)
    languages = language.multiselect("Language", sorted({a["lang"] for a in found}))
    sources = source.multiselect("Source", sorted({a["label"] for a in found}))
    dates = sorted({a["date"] for a in found})
    first, last = ( st.select_slider("Dates", dates, value=(dates[0], dates[-1]))
                    if len(dates) > 1 else (dates[0], dates[0]) )
    shown = [ a for a in found if (not languages or a["lang"] in languages)
              and (not sources or a["label"] in sources) and first <= a["date"] <= last ]
    dismissed = dismissed_ids(state.get("casebook", {}))
    st.caption(f"{len(shown)} of {len(found)} documents")
    always = st.session_state.get("always_translate", False)
    with st.spinner("Translating..."):
        for a in shown:
            line, english = st.columns([5, 1])
            line.markdown(_line(a, a["id"] in dismissed, reading_url(a, translator, always)))
            translation_control(translator, a, english)
