"""Splitting article text into chunks with Docling's HybridChunker,
counting tokens with the embedding model's own tokenizer."""

from functools import cache
from io import BytesIO

from ..static import CHUNK_MAX_TOKENS, EMBEDDING_MODEL

__all__ = ["chunk_text"]


### Docling is slow to import and set up, so both are built on first use.
@cache
def _converter():
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter
    ### Markdown only, so the PDF pipeline and its models are not loaded
    return DocumentConverter(allowed_formats=[InputFormat.MD])


@cache
def _chunker():
    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    tokenizer = HuggingFaceTokenizer.from_pretrained(EMBEDDING_MODEL,
                                                     max_tokens=CHUNK_MAX_TOKENS)
    return HybridChunker(tokenizer=tokenizer, merge_peers=True)


def chunk_text(text):
    """Chunks of an article's text, at most CHUNK_MAX_TOKENS each;
    short neighbouring paragraphs are merged, long ones split."""
    from docling_core.types.io import DocumentStream
    stream = DocumentStream(name="article.md", stream=BytesIO(text.encode("utf-8")))
    document = _converter().convert(stream).document
    return [chunk.text for chunk in _chunker().chunk(document)]
