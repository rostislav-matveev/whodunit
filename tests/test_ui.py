from hi.ui.documents import render_document


def test_render_document_escapes_archive_text():
    article = { "id": "aaaa000000000001", "label": "Le Gaulois", "date": "1911-09-10", "page": None,
                "url": "https://gallica.bnf.fr/x", "lang": "fr", "synthetic": True,
                "title": "<b>Titre</b>", "text": "Un <script>alert(1)</script>\n\nDeux" }
    page = render_document(article)
    assert "<script>" not in page and "&lt;script&gt;" in page and "&lt;b&gt;Titre" in page
    assert page.count("<p>") >= 2 and "Reconstructed document" in page and ", p. " not in page
