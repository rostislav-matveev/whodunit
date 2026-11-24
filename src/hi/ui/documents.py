"""Documents as plain HTML pages, opened in their own browser tab.

Streamlit serves files under static/ at app/static/ (enableStaticServing
in .streamlit/config.toml). A document is written there only once a
search has returned it, so locked documents never exist as files.
Paper styling and highlights come later.
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### Rendering
import html

_PAGE = """<!doctype html>
<html lang="{lang}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{label}, {date}</title>
<style>
body {{ max-width: 40em; margin: 2em auto; padding: 0 1em; font: 18px/1.5 Georgia, serif;
        background: #f6efdc; color: #222; }}
header {{ border-bottom: 1px solid #999; margin-bottom: 1.5em; }}
.ribbon {{ background: #8b1a1a; color: white; padding: .2em .6em; font: bold 14px sans-serif; }}
</style></head>
<body><header>
{ribbon}<p>{label}, {date}{page}{link}</p>
<h1>{title}</h1>
</header>
{paragraphs}
</body></html>
"""


def render_document(article):
    """A self-contained HTML page of an indexed article. All archive text
    is escaped, so it stays data, not markup."""
    e = html.escape
    page = f", p. {article['page']}" if article["page"] else ""
    link = f' — <a href="{e(article["url"])}">source</a>' if article["url"] else ""
    ribbon = '<p class="ribbon">Reconstructed document</p>\n' if article["synthetic"] else ""
    paragraphs = "\n".join(f"<p>{e(p)}</p>" for p in article["text"].split("\n\n") if p.strip())
    return _PAGE.format(lang=e(article["lang"]), label=e(article["label"]), date=e(article["date"]),
                        page=e(page), link=link, ribbon=ribbon, title=e(article["title"]),
                        paragraphs=paragraphs)


__all__ += ["render_document"]

################################################################################
### Files served to the browser
from ..static import RENDERED_DIR


def document_url(article):
    """Write the article's page, if not yet written, and return its URL
    on the app's server."""
    path = RENDERED_DIR / f"{article['id']}.html"
    if not path.exists():
        RENDERED_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(render_document(article), encoding="utf-8")
    return f"/app/static/rendered/{article['id']}.html"


__all__ += ["document_url"]
