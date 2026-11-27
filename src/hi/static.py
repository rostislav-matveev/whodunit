################################################################################
### Hardcoded parameters, changed here rather than in code.
### Plain values only, so importing this module has no side effects.
### Case-specific values (in-world date, cut-off, keywords) belong in
### cases/<case>/case.yaml instead.

__all__ = []

################################################################################
### Paths, independent of the current directory
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2] # src/hi/static.py -> project root
CASE_DIR = PROJECT_DIR / "cases" / "mona_lisa"
INDEX_DIR = PROJECT_DIR / "data" / "index"
AMERICAN_STORIES_DIR = PROJECT_DIR / "data" / "american_stories" # year archives, matches
PLEIAS_DIR = PROJECT_DIR / "data" / "pleias"   # French issues of the case years, matches
GATED_TERMS_FILE = CASE_DIR / "gated_terms.yaml"
ANSWER_KEY_FILE = CASE_DIR / "answer_key.yaml"     # loaded only by the judge and the output guard
RENDERED_DIR = PROJECT_DIR / "static" / "rendered"     # documents opened in browser tabs
TRANSLATION_DIR = PROJECT_DIR / "data" / "translations"  # English of French documents, for reading
INVESTIGATIONS_DB = PROJECT_DIR / "data" / "investigations.sqlite"   # checkpoints, saved names
PENDING_FILE = PROJECT_DIR / "data" / "pending.json"   # extracted articles waiting for review
PROCESSED_FILE = PROJECT_DIR / "data" / "processed_pages.txt"   # page keys already extracted

__all__ += ["PROJECT_DIR", "CASE_DIR", "INDEX_DIR", "AMERICAN_STORIES_DIR", "PLEIAS_DIR", "GATED_TERMS_FILE", "ANSWER_KEY_FILE",
            "RENDERED_DIR", "TRANSLATION_DIR", "INVESTIGATIONS_DB", "PENDING_FILE", "PROCESSED_FILE"]

################################################################################
### Models by purpose, short names as keys of models.Models
OPERATIVE_MODEL = "deepseek-v4.1-flash"
JUDGE_MODEL = "deepseek-v4.1-flash"
TRANSLATION_MODEL = "deepseek-v4.1-flash"     ### query translation at search time
CLEANING_MODEL = "gpt-4.1-mini"               ### corpus cut-out and OCR cleaning
CLEANING_FALLBACK_MODEL = "mistral-large-4-0" ### if French cleaning is weak
CLEANING_TEMPERATURE = 0.0

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"  ### local, sentence-transformers
### Qwen3 embeddings expect queries as "Instruct: <task>\nQuery:<query>"
EMBEDDING_INSTRUCTION = ("Given a question from a criminal investigation, "
                         "retrieve newspaper articles and documents that answer it")

__all__ += ["OPERATIVE_MODEL", "JUDGE_MODEL", "TRANSLATION_MODEL",
            "CLEANING_MODEL", "CLEANING_FALLBACK_MODEL", "CLEANING_TEMPERATURE",
            "EMBEDDING_MODEL", "EMBEDDING_INSTRUCTION"]

################################################################################
### Corpus side tool
HITS_PER_KEYWORD = 40           ### pages per search keyword
KEYWORD_NEAR_CHARS = 300        ### the words of a keyword within this distance in an issue
CLEANING_WINDOW_TOKENS = 2500   ### each side of a keyword hit
CHARS_PER_TOKEN = 4             ### rough, to turn the token window into characters
FUZZY_ACCEPT_THRESHOLD = 85     ### rapidfuzz score, below it: manual review
DEDUP_THRESHOLD = 70            ### rapidfuzz score on the openings: copies of a wire
                                ### story score 60-100 even on raw OCR, other stories 35-60
DEDUP_OPENING_WORDS = 50        ### words compared as an article's opening
DOC_ID_HEX_LENGTH = 16          ### first hex digits of the SHA-256
AMERICAN_STORIES_REPO = "dell-research-harvard/AmericanStories"  ### Hugging Face dataset
PLEIAS_REPO = "PleIAs/French-PD-Newspapers"                       ### Hugging Face dataset

__all__ += ["HITS_PER_KEYWORD", "KEYWORD_NEAR_CHARS", "CLEANING_WINDOW_TOKENS", "CHARS_PER_TOKEN",
            "FUZZY_ACCEPT_THRESHOLD", "DEDUP_THRESHOLD", "DEDUP_OPENING_WORDS",
            "DOC_ID_HEX_LENGTH", "AMERICAN_STORIES_REPO", "PLEIAS_REPO"]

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
