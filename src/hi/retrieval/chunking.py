"""Splitting article text into chunks with Docling's HybridChunker,
counting tokens with the embedding model's own tokenizer."""

from functools import cache
from io import BytesIO

from ..static import CHUNK_MAX_TOKENS, EMBEDDING_MODEL

__all__ = ["chunk_text"]


### Docling is slow to import and set up, so it is built on first use.
@cache
def _chunker():
    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    tokenizer = HuggingFaceTokenizer.from_pretrained(EMBEDDING_MODEL,
                                                     max_tokens=CHUNK_MAX_TOKENS)
    return HybridChunker(tokenizer=tokenizer, merge_peers=True)


def _markdown_document(text):
    """Docling document of Markdown text. Docling's converter guesses the
    format from the first bytes, and plain text can pass for a binary
    format ("ustar" at byte 257 makes a tar archive), so the Markdown
    backend is called directly."""
    from docling.backend.md_backend import MarkdownDocumentBackend
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.document import InputDocument
    stream = BytesIO(text.encode("utf-8"))
    document = InputDocument(path_or_stream=stream, format=InputFormat.MD,
                             backend=MarkdownDocumentBackend, filename="article.md")
    return MarkdownDocumentBackend(document, stream).convert()


def chunk_text(text):
    """Chunks of an article's text, at most CHUNK_MAX_TOKENS each;
    short neighbouring paragraphs are merged, long ones split."""
    return [chunk.text for chunk in _chunker().chunk(_markdown_document(text))]
