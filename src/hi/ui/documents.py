"""Documents as plain HTML pages, opened in their own browser tab.

Streamlit serves files under static/ at app/static/ (enableStaticServing
in .streamlit/config.toml). A document is written there only once a
search has returned it, so locked documents never exist as files. It is
rewritten when its page changes, e.g. with a new look.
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

from .look import font_faces

### Newspaper paper and period type; served from static/rendered/, so the
### fonts and the paper are one directory up
_STYLE = font_faces("..") + """
body { max-width: 40em; margin: 0 auto; padding: 2em 2.5em;
       font: 19px/1.55 "Old Standard TT", Georgia, serif; color: #1d1a16;
       background: #e9dfc6 url("../backgrounds/newspaper_texture.png") center / cover fixed; }
header { border-bottom: 3px double #3a3226; margin-bottom: 1.5em; }
header p { font-variant: small-caps; letter-spacing: .04em; }
h1 { font: 700 2em/1.15 "Bodoni Moda", serif; margin: .3em 0 .5em; }
p { text-align: justify; hyphens: auto; }
.ribbon { background: #8b1a1a; color: white; padding: .2em .6em; font: bold 14px sans-serif;
          letter-spacing: .05em; text-transform: uppercase; }
"""

_PAGE = """<!doctype html>
<html lang="{lang}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{label}, {date}</title>
<style>{style}</style></head>
<body><header>
{ribbon}<p>{label}, {date}{page}{link}</p>
<h1>{title}</h1>
</header>
{paragraphs}
</body></html>
"""


def render_document(article, english=None, english_available=False):
    """A self-contained HTML page of an indexed article, or of its English
    translation ({title, text}). All archive and model text is escaped,
    so it stays data, not markup."""
    e = html.escape
    title, text = (english["title"], english["text"]) if english else (article["title"], article["text"])
    page = f", p. {article['page']}" if article["page"] else ""
    link = f' — <a href="{e(article["url"])}">source</a>' if article["url"] else ""
    if english:
        link += f' — <a href="{e(article["id"])}.html">original</a>'
    elif english_available:
        link += f' — <a href="{e(article["id"])}.en.html">English</a>'
    ribbons = ( ["Reconstructed document"] * article["synthetic"]
                + ["Machine translation from the French"] * bool(english) )
    ribbon = "".join(f'<p class="ribbon">{r}</p>\n' for r in ribbons)
    paragraphs = "\n".join(f"<p>{e(p)}</p>" for p in text.split("\n\n") if p.strip())
    return _PAGE.format(style=_STYLE, lang="en" if english else e(article["lang"]), label=e(article["label"]),
                        date=e(article["date"]), page=e(page), link=link, ribbon=ribbon, title=e(title),
                        paragraphs=paragraphs)


__all__ += ["render_document"]

################################################################################
### Files served to the browser
from ..static import RENDERED_DIR


from .translation import cached_translation, translate


def _served(name, page):
    """Write a page, if it is new or changed; its URL on the app's server."""
    path = RENDERED_DIR / name
    if not path.exists() or path.read_text(encoding="utf-8") != page:
        RENDERED_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(page, encoding="utf-8")
    return f"/app/static/rendered/{name}"


def document_url(article):
    """URL of the article's page, which links to its English translation
    once there is one."""
    english = cached_translation(article) is not None
    return _served(f"{article['id']}.html", render_document(article, english_available=english))


def english_url(article):
    """URL of the page of the article's English translation, which must
    have been made (translation.translate)."""
    return _served(f"{article['id']}.en.html",
                   render_document(article, english=cached_translation(article)))


def reading_url(article, translator, always):
    """URL of the page the PI opens: the English one for a French article
    when they always want English, translated now if need be. If the
    translation fails (e.g. the model's answer is not valid JSON), the
    French page: reading must never stop the investigation."""
    if always and article["lang"] == "fr":
        try:
            translate(translator, article)
            return english_url(article)
        except Exception as e:
            _msg.warning(f"translation of {article['id']} failed: {e!r:.300}")
    return document_url(article)


__all__ += ["document_url", "english_url", "reading_url"]
