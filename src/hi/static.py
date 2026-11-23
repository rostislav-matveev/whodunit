################################################################################
### Hardcoded parameters, changed here rather than in code.
### Plain values only, so importing this module has no side effects.
### Case-specific values (in-world date, cut-off, keywords) belong in
### cases/<case>/case.yaml instead.

__all__ = []

################################################################################
### Models by purpose, short names as keys of models.Models
OPERATIVE_MODEL = "deepseek-v4.1-flash"
JUDGE_MODEL = "deepseek-v4.1-flash"
TRANSLATION_MODEL = "deepseek-v4.1-flash"     ### query translation at search time
CLEANING_MODEL = "gpt-4.1-mini"               ### corpus cut-out and OCR cleaning
CLEANING_FALLBACK_MODEL = "mistral-large-4-0" ### if French cleaning is weak
CLEANING_TEMPERATURE = 0.0

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"  ### local, sentence-transformers

__all__ += ["OPERATIVE_MODEL", "JUDGE_MODEL", "TRANSLATION_MODEL",
            "CLEANING_MODEL", "CLEANING_FALLBACK_MODEL", "CLEANING_TEMPERATURE",
            "EMBEDDING_MODEL"]

################################################################################
### Corpus side tool
HITS_PER_KEYWORD = 40           ### pages per search keyword
CLEANING_WINDOW_TOKENS = 2500   ### each side of a keyword hit
FUZZY_ACCEPT_THRESHOLD = 85     ### rapidfuzz score, below it: manual review
DOC_ID_HEX_LENGTH = 16          ### first hex digits of the SHA-256

__all__ += ["HITS_PER_KEYWORD", "CLEANING_WINDOW_TOKENS",
            "FUZZY_ACCEPT_THRESHOLD", "DOC_ID_HEX_LENGTH"]

################################################################################
### Retrieval
CHUNK_MAX_TOKENS = 500
RRF_K = 60                      ### reciprocal rank fusion constant
MAX_ARTICLES_PER_SEARCH = 3
FULL_ARTICLE_MAX_TOKENS = 1500  ### longer articles: matching chunks only

__all__ += ["CHUNK_MAX_TOKENS", "RRF_K", "MAX_ARTICLES_PER_SEARCH",
            "FULL_ARTICLE_MAX_TOKENS"]

################################################################################
### Operative and guards
MAX_SEARCH_CALLS = 4            ### per turn
MAX_CASEBOOK_CALLS = 4          ### per turn
MAX_MODEL_CALLS = 12            ### per turn, general loop guard
MAX_GUARD_ATTEMPTS = 2          ### output_guard failures before safe_fallback
QUOTE_FUZZY_THRESHOLD = 90      ### add_evidence quote check
INPUT_MAX_CHARS = 2000          ### input_guard length limit

__all__ += ["MAX_SEARCH_CALLS", "MAX_CASEBOOK_CALLS", "MAX_MODEL_CALLS",
            "MAX_GUARD_ATTEMPTS", "QUOTE_FUZZY_THRESHOLD", "INPUT_MAX_CHARS"]
