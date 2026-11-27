"""The period look: the desk behind the app, newspaper paper and period
type for documents. The fonts and backgrounds are served from static/
(enableStaticServing), so pages make no request elsewhere.
"""

__all__ = ["font_faces", "APP_CSS"]


def font_faces(static_url):
    """@font-face rules for Bodoni Moda (headlines) and Old Standard TT
    (text), with static/ served at static_url."""
    fonts = f"{static_url}/fonts"
    return f"""
@font-face {{ font-family: "Bodoni Moda"; src: url("{fonts}/BodoniModa-Variable.ttf");
              font-weight: 400 900; }}
@font-face {{ font-family: "Old Standard TT"; src: url("{fonts}/OldStandard-Regular.ttf"); }}
@font-face {{ font-family: "Old Standard TT"; src: url("{fonts}/OldStandard-Italic.ttf");
              font-style: italic; }}
@font-face {{ font-family: "Old Standard TT"; src: url("{fonts}/OldStandard-Bold.ttf");
              font-weight: bold; }}
"""


### The desk behind everything; the main column and the sidebar on paper,
### so the text stays readable over the picture
APP_CSS = font_faces("/app/static") + """
[data-testid="stAppViewContainer"] {
    background: url("/app/static/backgrounds/Investigator_Desk.png") center / cover fixed; }
[data-testid="stHeader"], [data-testid="stBottom"] > div { background: transparent; }
[data-testid="stMainBlockContainer"], [data-testid="stBottomBlockContainer"] {
    background: rgba(246, 239, 220, 0.9); box-shadow: 0 4px 24px rgba(0, 0, 0, 0.5); }
[data-testid="stMainBlockContainer"] { margin: 2rem 3rem 0; border-radius: 6px 6px 0 0; }
[data-testid="stBottomBlockContainer"] { margin: 0 3rem 1rem; border-radius: 0 0 6px 6px; }
[data-testid="stSidebar"] { background: rgba(246, 239, 220, 0.95); }
h1, h2, h3 { font-family: "Bodoni Moda", serif !important; }
"""
