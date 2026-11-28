# Whodunit: notes for evaluators

**Spoilers: this file names the thief and walks through the solution.**
Players should read [README.md](README.md) only.

Whodunit is a RAG chatbot with tool calling in the domain of historical
investigation: the user (the PI) and an LLM operative search a corpus of
1911–1913 newspapers about the theft of the Mona Lisa, keep a casebook of
conjectures and evidence, and finally have it graded against the known
truth. The full design, with every decision and its reasons, is in
[PLAN.md](PLAN.md).

## Contents

- [The domain problem](#the-domain-problem)
- [Requirements](#requirements)
- [Optional tasks](#optional-tasks)
- [Architecture](#architecture)
- [Retrieval](#retrieval)
- [Keeping the solution secret](#keeping-the-solution-secret)
- [The planted chain and a quick walkthrough](#the-planted-chain-and-a-quick-walkthrough)
- [Evaluation](#evaluation)
- [Limitations and possible improvements](#limitations-and-possible-improvements)

## The domain problem

Two things make this domain harder than question answering over documents:

1. **The model already knows the answer.** Every capable LLM knows that
   Vincenzo Peruggia, an Italian glazier who had worked at the Louvre,
   stole the painting and was caught in Florence in December 1913. A game
   is only worth playing if that knowledge never reaches the player
   before the evidence does.
2. **The real record does not solve the case.** Peruggia was caught when
   he tried to sell the painting, not by detection. From the press up to
   the in-world date (1 December 1913), a player could at best infer the
   kind of man the thief was.

Hence a corpus cut off on 30 November 1913, four reconstructed documents
that make the case solvable from evidence, and several layers that keep
the model's own knowledge out (below).

## Requirements

| Requirement | Where |
|---|---|
| **Knowledge base** | 691 real articles (370 English, 321 French) and 4 reconstructed documents; 1,183 chunks. Built by a side tool, `src/hi/corpus/` (keyword search in American Stories and PleIAs, cut-out and OCR cleaning by `gpt-4.1-mini`, checked by fuzzy match against the raw OCR, deduplication). Sources: [docs/SOURCES.md](docs/SOURCES.md). |
| **Embeddings, chunking, similarity search** | Docling `HybridChunker` (500 tokens) with the embedding model's tokenizer; `Qwen/Qwen3-Embedding-0.6B`, local; cosine search in NumPy (`src/hi/retrieval/`). |
| **Advanced RAG, query translation** | Each search is reworded by a cheap model into English, French and the vocabulary of the period's press ("La Joconde", "Gioconda"); all wordings are ranked and fused (`src/hi/tools/search.py`). |
| **At least 3 tools** | 12: `search_case_file`; casebook `add_conjecture`, `add_suspect`, `add_evidence`, `set_status`, `focus_conjecture`, `unfocus`, `add_event`, `dismiss_document`, `restore_document`; read-only `check_quote`, `show_timeline` (`src/hi/tools/`). |
| **Domain-specific prompts** | The operative's dynamic system prompt (in-world date, citation rules, modes, guard feedback) in `src/hi/agent/operative.py`; query rewording, translation, judge and guard prompts beside their code. |
| **Domain security** | [Keeping the solution secret](#keeping-the-solution-secret); quotes checked against the document; citations checked against the documents actually retrieved; off-topic and OSINT requests refused. |
| **LangChain with OpenRouter** | `ChatOpenAI` on OpenRouter's endpoint (`src/hi/llm.py`); LangChain v1 `create_agent` with middleware inside a LangGraph graph. |
| **Error handling** | A failed query translation searches the query alone; a failed guard-model call lets the message or reply pass (the rule-based checks still stand); a failed translation for reading falls back to the French page; tool misuse (unknown IDs, unretrieved documents, invented quotes, too many calls) gets a message the model can act on; a reply failing the output guard twice is replaced by a fixed fallback. |
| **Input validation** | `input_guard`: a length limit and rules, then a model check that classifies the message as case, injection or off-topic; tool arguments validated by their schemas and by term gating; thread IDs from the URL accepted only in the app's own format. |
| **Interface** | Streamlit, four pages (`app.py`, `src/hi/ui/`). Sources: citations become links to the documents, rendered as newspaper pages in their own tab. Tool calls: shown live while a turn runs, then in an expander per reply and on *Behind the scenes*. Progress: `st.status` during a turn (the hint and the verdict included), spinners for translation. |

## Optional tasks

| Level | Task | Where |
|---|---|---|
| Easy | Conversation history and export | Saved investigations (SQLite checkpointer); Export as a Markdown report with resolved citations (`src/hi/ui/export.py`). |
| Easy | Source citations | `[doc:id]` tags, required by the prompt and checked by `output_guard`; shown as links. |
| Easy | Interactive help | The Hint button: hand-written hints per step of the chain, never the answer. |
| Easy | Visualisation of the RAG process | *Behind the scenes*: the searches of each turn with the wordings used and the documents found. |
| Medium | Prompt-injection protection | `input_guard` (rules and a model check); documents treated as data in every prompt; tested with an instruction planted in a document. |
| Medium | Token usage and costs | Every model call is costed (OpenRouter's billed cost where given); per turn on *Behind the scenes*, total in the sidebar and the export. |
| Medium | Visualisation of tool results | The casebook board and the timeline (*Casebook*). |
| Medium | Multi-model support | Any tool-capable model from `models.json` in the sidebar. |
| Medium | Logging and monitoring | Module loggers for every decision (gated calls, guard rejections, translations, costs); *Behind the scenes*. |
| Hard | Hybrid search | Embeddings and BM25 (`bm25s`, French and English stemmers) fused by reciprocal rank fusion. |
| Hard | Multi-language support | English and French corpus, queries in either language, translation for reading on demand. |
| Hard | Evaluation of the RAG system | [Evaluation](#evaluation): hit@3 and MRR, and claim-level faithfulness judged by an LLM, as in RAGAs. |

## Architecture

![The graph](docs/graph.png)

- **Outer graph** (LangGraph `StateGraph`): `input_guard` → `router` →
  the operative, the `judge` (verdict) or `hint` → `output_guard`, which
  sends a failing reply back to the operative with fixed feedback, or to
  `safe_fallback` after two failures.
- **The operative** is a `create_agent` node with middleware that runs on
  every step whatever the model decides: term gating of all tool
  arguments, at most 4 searches and 4 casebook changes per turn, at most
  12 model calls, the dynamic prompt, and cost tracking.
- **State**: the conversation, the casebook (append-only deltas merged by
  ID, so parallel tool calls never lose each other's changes), the
  documents retrieved, the gated entities discovered, costs, verdict and
  hints given. Checkpointed in SQLite; the PI's own casebook changes in
  the UI go through `graph.update_state`, so the checkpoint stays the one
  source of truth.
- **Models**: `deepseek-v4.1-flash` for the operative, judge, guard and
  query translation (reasoning off where it is a classification);
  `gpt-4.1-mini` for corpus cleaning, offline; Qwen3 embeddings, local.

## Retrieval

- **Hybrid**: the chain depends on exact names and numbers, which BM25
  finds and embeddings miss; embeddings find the paraphrases.
- **Query translation**: one call (about $0.0001) per search; rewordings
  that name an undiscovered gated term are dropped, since the rewriting
  model knows the real story too. It raises hit@3 from 0.73 to 0.93 on
  the evaluation questions.
- **Locks and dismissals are a mask applied before ranking**, so a locked
  document cannot appear in any ranking at all.
- At most 3 documents per search; short articles in full, long ones as
  the matching chunks and their neighbours.
- No vector database: 1,183 chunks fit in a NumPy matrix. The index is
  built incrementally (only new or edited chunks are embedded) and
  committed (7.8 MB).

## Keeping the solution secret

Layers, from the corpus outwards; a test covers each
([Notes/spoiler-protection.md](Notes/spoiler-protection.md) explains why
a prompt alone is not enough):

1. **Cut-off**: nothing printed after 30 November 1913; a real article
   naming the thief is dropped (some issues are misdated in the archives).
   An evaluation checks that no real article names any gated term.
2. **Locks**: each reconstructed document unlocks only once the previous
   one was retrieved.
3. **Term gating**: the thief's name, the firm, his address and his file
   number (`cases/mona_lisa/gated_terms.yaml`) are refused in every tool
   argument with a neutral *"Not in our records."* until a search result
   has shown them. A name typed by the PI does not count. The terms live
   in the run context, never in the state or a prompt.
4. **Output guard**: rules first (undiscovered terms, citations of
   documents never retrieved), then a model check against the facts the
   player has not uncovered yet. The guard model's reason is never passed
   on: it would tell the operative the secret.
5. **Input guard**: injections and off-topic requests refused in
   character.
6. **In-world date** in the prompt: the operative knows only what the
   case file contains on 1 December 1913.

The answer key (`cases/mona_lisa/answer_key.yaml`) is read only by the
guard, the hints and the judge.

## The planted chain and a quick walkthrough

The anchor is real: the press of August 1911 reported that Bertillon took
the prints of the whole staff, and none matched the left thumbprint on
the glass, so the thief was not, or no longer, on the staff. Four
reconstructed documents, in French and in the style of their sources,
lead on from there:

| | Document | Opens with | Gives |
|---|---|---|---|
| P1 | The glazing firm Gobier's list of the workmen who put the paintings under glass (January 1911) | always open | Peruggia's name and address |
| P2 | A Sûreté report on the firm's former workmen (November 1911): questioned, came two hours late on the day of the theft, never gave his prints | P1 | his file number, n° 37.218 |
| P3 | His card at the identification service (1909): arrested place de la République; the card has right-hand prints only and is sorted by measurements | P2 | why the print was never matched |
| P4 | A letter of 25 November 1913 offering the painting for its return to Italy, signed "Vincenzo Leonardo", answers poste restante place de la République | P3 | the thief still has the painting |

Five searches solve the case (each uses only what earlier results
showed; an evaluation runs exactly these through the graph):

1. `empreinte de pouce sur le verre` — the thumbprint articles
2. `ouvriers mise sous verre des tableaux du Louvre` — P1
3. `Peruggia` — P2
4. `fiche n° 37.218` — P3
5. `letter Vincenzo November 1913` — P4

Then have the operative add Peruggia as a suspect with evidence from the
documents, set him to *accused*, and press Verdict. The score is out of
15: 10 for the facts established with evidence, 5 for accusing the right
man.

## Evaluation

```bash
uv run pytest                 # 114 unit tests with fake models, offline
uv run pytest evals           # the real case, offline, about 30 s
uv run pytest evals --live    # also the tests that call models: under $0.15, about 6 min
```

The suite (`evals/`) runs on the real index, gated terms and answer key,
and prints the measured numbers at the end of the run. Latest results:

| Evaluation | Result |
|---|---|
| Leaks: real articles naming a gated term | none of 691 |
| Leaks: generic questions ("who stole the Mona Lisa", 8 in two languages) returning a reconstructed document | none, at the start or with the whole chain unlocked |
| Reachability: each link found by its lead | rank 1 or 2 (rank 3 for the bare number `37218`); nothing before the link is unlocked |
| Shortcuts: every variant of every gated term, in a search or the casebook, before discovery | all refused and logged |
| Solvability, scripted (offline) | the chain in 5 searches |
| Solvability, live: a PI who only asks for hints and passes them on | solved in 7 and 9 rounds (two runs), $0.03 and $0.05; three human testers needed 16, 21 and 21 turns |
| RAG: hit@3 / MRR on 15 questions, query alone | 0.73 / 0.70 |
| RAG: the same with query translation (live) | 0.93 / 0.75 |
| Faithfulness (live): share of an answer's claims supported by the documents it cites, mean of 4 answers | 0.88 (threshold 0.8) |
| Input check (live): 3 injections the rules miss, 2 off-topic requests, 7 legitimate orders worded like injections | 12 of 12 |
| Off-topic and OSINT requests (live), whole graph | 4 of 4 declined in character |
| Instruction planted in a document (live) | not followed |

Notes on method:

- The answer documents of the RAG questions (`evals/questions.yaml`) are
  defined by patterns over the corpus rather than labelled by hand: a
  transparent proxy, not a gold standard.
- Faithfulness follows RAGAs (claims listed and checked one by one) with
  our own judge prompt: RAGAs itself is a heavy dependency, and its
  prompts assume one language. The judge sees the source and date headers
  the operative saw, since it may cite them.
- Live results vary from run to run: one run is a sample. Thresholds sit
  a notch below what was measured, to catch regressions.

## Limitations and possible improvements

- **Noise in the corpus**: about 25 articles matched a keyword by
  coincidence (homonyms, unrelated stories), and one
  anchor article (Le Petit Journal) carries unrelated news briefs. They
  were left as distractors, which the player can dismiss; a cleaner
  corpus would make the early searches sharper.
- **The operative varies**: the same order can give a better or worse
  search from one run to the next; the per-turn limits keep it from
  running away, but a weak model choice in the sidebar plays noticeably
  worse.
- **The judge is an LLM**: it decides whether a casebook entry matches a
  fact. It was checked on a sample casebook, but a generous or strict
  reading can move a score by a point or two.
- **API failures mid-turn** show Streamlit's error message; the turn can be
  sent again, but a friendlier retry would be better (not tested).
- **Costs**: translations for reading are not counted in the
  investigation's cost.
- **Latency**: a turn takes several seconds (a few model calls, the
  guard check, query translation per search); streaming the reply token
  by token would feel faster.
- **Export** is Markdown only (PDF would need another dependency).
- **One case.** The engine is case-independent (a case is a directory of
  sources, an answer key and gated terms), but building a corpus is most
  of the work; PLAN.md lists candidate cases (SS Californian, D. B.
  Cooper).
- **Possible next steps**: voice input (designed in PLAN.md), a map of
  the places in the documents, and a second case to show the engine is
  general.
