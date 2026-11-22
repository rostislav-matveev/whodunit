# Whodunit: project plan

Working plan for the Sprint 2 project (see `125.md`). Decisions are not
final; facts marked **(verify)** must be checked against sources before
they are used anywhere.

## Concept

Whodunit is a RAG chatbot for investigating a historical mystery. The user is
the private investigator (PI), the agent is the operative. Together they
search a prepared case file of contemporary documents, state conjectures,
attach evidence for or against them, and finally reach a conclusion that
is graded against the known truth.

The Python package keeps the short name `hi`.

First version: **one case with a prepared corpus — the theft of the
Mona Lisa (August 1911 – December 1913).** Further cases are listed under
[Side ideas](#side-ideas).

## The case: theft of the Mona Lisa

- **21 August 1911** (a Monday, the Louvre closed to the public): the
  painting disappears. The empty frame and its glass are found in a
  service stairwell.
- False leads at the time: Guillaume Apollinaire arrested and Picasso
  questioned over Iberian statuettes stolen from the Louvre earlier by
  Géry Pieret; press theories of a German plot, a rich American collector,
  an inside job to embarrass the museum.
- **December 1913**: Vincenzo Peruggia, an Italian glazier who had worked
  at the Louvre, offers the painting to the Florentine dealer Alfredo
  Geri, is arrested in Florence and claims a patriotic motive.
- Later myth: the Marqués de Valfierno forgery con (published 1932),
  almost certainly invented.

### Why the case needs planted evidence

The real case was not solved by detection; it was solved when the thief
tried to sell the painting. From the contemporary record alone, a user
could at best infer the *type* of culprit. To make the case answerable
from evidence, we plant a chain of reconstructed documents (below).

## Corpus

### Real documents

- Cut-off: **before about 10 December 1913** (search range 1911-08-21 →
  1913-12-10). Nothing later goes in, including retrospectives.
- **Multilingual**: mostly English press, some French press; planted
  documents in French.
- English: US newspapers from Chronicling America (Library of Congress,
  free API, no key).
- French: newspapers from Gallica (BnF, SRU API).
- All 1911–1913 press is public domain, so the articles (raw and cleaned
  text) are committed to the repository. Keep a source list (title, date,
  page, URL) in the README.
- **No scans are stored.** We reuse the archives' own page-level OCR.
- **Cut-out and cleaning in one LLM pass** (`openai/gpt-4.1-mini`,
  temperature 0): from a ±2.5k-token window around keyword hits, extract
  the relevant article(s) with headlines, correcting OCR errors only,
  never adding or rephrasing. Each extracted paragraph must fuzzy-match
  the raw OCR (`rapidfuzz`, threshold about 85); below it, the article is
  flagged for manual review. Estimated cost: $2–10 for 450–1000 pages.
- Distractors are welcome: the PI dismisses irrelevant articles. They also
  make planted documents less conspicuous.
- Expected size: about 1–5K chunks.

#### Search keywords

Hits are capped per keyword (about 30–40 pages). The theft group is
reviewed manually; for the other groups, articles passing the fuzzy check
are accepted automatically and only flagged ones are reviewed.

| Group | English | French |
|---|---|---|
| The theft | Mona Lisa, Gioconda, La Joconde, Louvre + stolen/theft, Leonardo + stolen | Joconde, Louvre + vol |
| False leads and people | Apollinaire, Picasso, Pieret, Iberian statuettes, Homolle, Lépine | the same names, statuettes ibériques |
| Police methods | Bertillon, fingerprints + Paris | Bertillon, empreintes digitales |
| Art crime | stolen painting, art thief, museum + theft | vol de tableau, cambriolage + musée |
| Paris crime | Bonnot gang, apaches | bande à Bonnot, apaches |

Never use answer-key terms as keywords (Peruggia/Perugia, Florence,
Geri, Uffizi).

#### Article file

`cases/mona_lisa/sources/real/<id>.md`: YAML front matter (`id`, source,
newspaper, title, date, page, URL, `lang`) with the cleaned text, and the
raw OCR window kept alongside for verification. The front matter is the
single source of truth for metadata.

#### Deduplication

Syndicated wire stories (AP, United Press) ran word for word in many
papers. The side tool detects copies (same text hash or fuzzy match on
the opening paragraph) and merges them into one document with a list of
printings; the earliest printing is canonical.

#### Document IDs

The ID is a hash of where the document came from, not of its current
wording, so it survives re-cleaning, manual fixes and rewrites of planted
documents.

- **Real articles**: SHA-256 of source metadata (archive, newspaper,
  date, page) + the raw OCR as pulled from the archive; for merged
  stories, of the canonical printing.
- **Planted documents**: SHA-256 of `planted` + the internal name
  (`P1`…`P4`). Front matter uses names (`requires: [P1]`); the index
  build turns them into hashes.
- First 16 hex characters. The index build asserts all IDs are unique
  (catches bugs such as double imports, not random collisions).
- The model and the UI only ever see hashes; internal names stay in the
  front matter, the answer key and the tests, so the operative cannot ask
  for a document by guessing a name like "P3".

### Planted documents

**Rule: invent only the document, never the fact.** Each planted document
carries a true fact about the case that only became public after the
cut-off, presented as a 1910–1913 document that nobody followed up.

#### The chain

Each document holds an unguessable detail (name, street address, file
number, firm name, date) needed to find the next one. Keys are specific
details, not topics, so a document can only be found by someone who read
the previous one.

| Step | Document | Found by | Key to the next step |
|---|---|---|---|
| Anchor (real) | 1911 press: glass cases recently fitted by a contractor's workmen; police questioning staff and workmen; a thumbprint on the glass **(verify which details were in the press)** | ordinary searches | someone who worked on the glass is a suspect |
| P1 | The contractor's list of workmen on the Louvre glazing job, 1910–11 | the contractor's name or the glazing work | names and addresses, including "Perugia, Vincent, glazier, Italian" |
| P2 | Police memo on routine interviews with former workmen, December 1911: "Lodger cooperative, nothing notable. Small room, a large trunk." | the address or name from P1 | the number of an earlier identification file |
| P3 | Identification record from an earlier arrest, with fingerprints | the file number from P2 | the fingerprint index is sorted by right-hand prints, so the thumbprint on the glass was never compared |
| P4 (decisive) | A letter offering to "return" the painting to Italy, signed "Leonardo", with the sender's address matching P1/P2 | the address, the signature, the Italy connection | the solution |

#### Design rules for the chain

- **Write later documents so they don't look relevant.** P2–P4 never
  mention "Mona Lisa", "Joconde", "painting" or "Louvre"; only the key
  connects them.
- **Each key appears in more than one place**, so one bad search does not
  break the chain.
- **False leads that end in alibis**, e.g. a planted second workman with a
  similar profile who was in Lyon that week. Use invented false leads
  sparingly and record them in the answer key.
- **French for planted documents**, so English queries must work across
  languages.
- **Check the period style** (terms, police procedure, dates) for
  anachronisms, and make sure nothing contradicts the real documents.
- **Mark them openly**: `synthetic: true` in metadata, a separate folder
  (`cases/mona_lisa/sources/planted/`), a "reconstructed" badge on
  citations in the UI, a reveal at the end, and a note in the README for
  the reviewer. Since all documents are shown as typeset text, the badge
  is essential; a different style (e.g. typewriter type on plain paper
  for police memos) helps too.

#### Document metadata

```yaml
name: P2                # internal name; the document ID is a hash of it
synthetic: true
chain_step: 2
requires: [P1]          # retrievable only after P1 was retrieved this session
unlock_terms: [...]     # answer-key terms this document makes usable in queries
date: 1911-12-..
source_label: "Reconstructed document"
```

At index build, `doc_id`, `synthetic`, `requires`, `lang` and `date` are
copied onto every chunk, so locks are a vectorised mask applied before
ranking and a planted chunk can never lose its badge. A test checks that
chunk metadata agrees with the front matter.

## Spoilers and the model's own knowledge

Every capable LLM knows the name Peruggia. Countermeasures, enforced in
code where possible:

1. **Locked documents**: a planted document can only be retrieved after
   its `requires` documents were retrieved in the same session.
2. **Query gating**: the search tool refuses queries containing answer-key
   terms (names, numbers, places) until they have appeared in a retrieved
   document or in a message from the user. The casebook tracks what has
   been discovered.
3. **Spoiler guard on output**: replies are checked against the answer key
   and blocked or rewritten if they reveal undiscovered terms.
4. **In-world date**: the operative is told it is about 1 December 1913
   and knows only what the case file and archives contain.
5. **Grounding**: every factual claim cites a corpus document; uncited
   claims are flagged.

## Tools (at least 3 required)

1. **`search_case_file`** — hybrid retrieval over the corpus (embeddings +
   BM25), with filters by source, language and date; respects document
   locks, dismissed documents and query gating. Returns **at most 3
   articles**, ranked by their best chunk, with matching chunks
   highlighted. The UI shows whole articles; the model gets a whole
   article if under about 1,500 tokens, otherwise the matching chunks with
   neighbours, headline and source, marked as truncated.
2. **`casebook`** — add a conjecture, attach evidence for or against with
   citations, set status (open / supported / rejected); tracks discovered
   terms. Shown in the UI as an evidence board.
3. **`archive_search`** — live search in Chronicling America (and possibly
   Gallica), restricted to dates before the cut-off.
4. **`timeline`** — build and order events from cited sources.
5. **`check_quote`** — verify that a quotation appears in the cited
   document.
6. **`dismiss_document(doc_id, reason)`** / **`restore_document`** —
   remove an article from future searches (same pre-ranking mask as
   locks). Dismissed IDs and reasons live in the casebook. The PI uses a
   button on each article card; the operative calls the tool only when the
   PI asks. Already-cited articles stay citable. Dismissing a planted
   document is allowed and always reversible.
7. Possibly **`map_places`** — plot addresses in Paris on a map.

## Architecture

LangGraph, which LangChain v1 already runs on: an outer `StateGraph` for
the deterministic steps, with the operative as one node built with
`create_agent`.

### Outer graph

```
START → input_guard ──blocked──→ refuse → END
             │
             ▼
          router ──verdict──→ judge → END
             │
             ▼
   operative  (create_agent + middleware)
             │
             ▼
       output_guard ──fails, attempts < 2──→ operative
             │      ──fails, attempts ≥ 2──→ safe_fallback → END
             ▼
            END
```

- **`input_guard`**: topic validation and prompt-injection screening of
  the PI's message, cheap deterministic checks first.
- **`router`**: picks the mode (below).
- **`operative`**: the agent with tools; its own loop of model and tool
  calls runs inside this node.
- **`output_guard`**: spoiler check (undiscovered answer-key terms) and
  grounding check (claims cite documents). A failing reply goes back to
  the operative with feedback; after two failed attempts, a safe
  fallback reply is used instead.
- **`judge`**: grades the casebook against the answer key.

### Middleware inside the operative

Middleware hooks run at fixed points of the agent's loop on every step,
whatever the model decides:

- `wrap_tool_call`: query gating and document locks for `search_case_file`
  and `archive_search`; cleaning tool results of text that could act as
  injected instructions.
- `@dynamic_prompt`: system prompt chosen by mode, with the active
  conjecture filled in.
- `HumanInTheLoopMiddleware` or graph interrupts: PI approval before the
  operative follows a lead.
- A limit on tool calls per turn.

Rule of thumb: middleware for checks inside the operative's turn; graph
nodes for steps before or after the turn and for anything that needs
data the operative must not see.

### Modes

- **`explore`**: canvass the sources, propose leads.
- **`pursue`**: work on the active conjecture: decompose it into
  sub-questions, gather evidence for and against, propose a status.
- **`verdict`**: the judge compares the casebook with the answer key.

The conjecture being pursued is data in the state, not a mode of its own.
`explore` and `pursue` use the same operative with different prompts;
only `verdict` needs its own branch.

### State

`messages`, `mode`, `active_conjecture`, `casebook`, `discovered_terms`,
`retrieved_doc_ids`, `guard_attempts`, `costs`. The answer key is **not**
part of the state; only `output_guard` and `judge` load it, so the
operative can never see it.

### Persistence

A LangGraph checkpointer with one thread per investigation saves and
resumes the casebook, discovered terms and conversation.

### Things to watch

- **Streaming versus the output guard**: a checked reply cannot be
  streamed token by token. Show progress indicators while the operative
  writes and the guard checks, then reveal the reply.
- **Cost and latency**: run the deterministic term check first; call an
  LLM check only when needed.
- **Build order**: start with `input_guard → operative → output_guard`;
  add the router, `verdict` and interrupts once retrieval and tools work.
- Dependencies: `langgraph`, `langchain`, `langchain-openai` (OpenRouter
  through its OpenAI-compatible API).

## Advanced RAG

- **Query translation**: multi-query rewriting (witness and press wording
  varies), decomposition of conjectures into sub-questions, and
  English↔French translation of queries **at search time** (original +
  French version in one cheap call). The corpus is not translated at
  build time, so no translation can leak names or context into the index.
- **Hybrid search**: the chain depends on exact names and numbers, which
  keyword search (BM25) finds and embedding search misses.
- **Embeddings**: `Qwen/Qwen3-Embedding-0.6B`, local, via
  sentence-transformers, normalised. Queries get an `Instruct: …\nQuery:`
  prefix, documents none. Embedded text: metadata header (newspaper,
  date, headline) + chunk.
- **Store**: custom, no database (corpus is far below the ~10–20K chunks
  where a vector DB pays off). NumPy matrix with brute-force cosine
  search; `bm25s` + PyStemmer (English or French stemmer per article);
  reciprocal rank fusion (k = 60). Locks and dismissed documents are
  removed **before** ranking. Persisted in `data/index/`:
  `embeddings.npy`, `chunks.jsonl`, `articles.jsonl`, `meta.json`
  (embedding model name, dimension, build date); a mismatching model
  fails loudly. Rebuildable at any time.
- **Normaliser**: lowercase + accent stripping, shared by BM25 and query
  gating, so both agree on what counts as a match. Answer-key terms are
  listed in both languages where they differ (`glazier` / `vitrier`).
- **Chunking**: Docling `HybridChunker` with the Qwen3 tokenizer,
  `max_tokens=500`, `merge_peers=True`, no overlap.

## Corpus side tool

A small Streamlit app, `src/hi/corpus/app.py`, run with `streamlit run`,
kept simple and minimal. All parameters above (keywords, dates, models,
chunker, thresholds) are hardcoded. One page, three steps:

1. **Fetch**: search Chronicling America and Gallica with the keyword
   groups; show the hits to tick which to keep.
2. **Extract and clean**: run the LLM pass; show the raw window beside
   the cleaned article with its match score; accept, edit or reject.
   Accepted articles are written to `cases/mona_lisa/sources/real/`.
3. **Build index**: one button, writes `data/index/`.

New dependencies: `docling`, `sentence-transformers`, `bm25s`,
`PyStemmer`, `rapidfuzz`, `streamlit`.

## Implementation steps

Thin end-to-end slice first, then deepen.

**Phase A: thin slice (about 6–8 h)**

1. Foundations: dependencies, `llm.py` (OpenRouter `ChatOpenAI` factory
   from `Models`), cost tracking from `usage_metadata` and `Pricing`,
   smoke test.
2. Mini-corpus: 10–15 Chronicling America articles, a draft of P1.
3. Indexing and retrieval: side tool, chunking, embeddings, BM25,
   fusion; locks and gating as pure functions with unit tests.
4. Operative and minimal graph: `search_case_file`, basic `casebook`,
   gating middleware, `input_guard → operative → output_guard`
   (deterministic checks), in-memory checkpointer.
5. Minimal Streamlit UI: chat, sources, model and cost in the sidebar.

**Phase B: the case (about 6–8 h)**

6. Fact research and answer key (`case.yaml`, `answer_key.yaml`), with a
   fixed time budget.
7. Full corpus: all keyword groups, French press, cut-off check.
8. Planted documents P1–P4 and a false lead; leak and reachability tests.

**Phase C: depth and requirements (about 6–8 h)**

9. Remaining tools: `archive_search`, `timeline`, `check_quote`,
   `dismiss_document`.
10. Query translation (multi-query, decomposition, English↔French).
11. Router and modes, `verdict` judge, hints, LLM output guard,
    interrupts for lead approval.
12. UI: evidence board, timeline, graph picture, export, paper styling,
    "Always translate" switch.

**Phase D: polish (about 3 h)**

13. Evaluation suite and security tests; README with source list and
    planted-document note.
14. Optional: voice input, SQLite checkpointer.

## Interaction design

- The operative proposes leads; the PI decides. Limit tool calls per turn,
  or require the PI's go-ahead before following a lead, so the operative
  cannot run the whole chain in one reply.
- **Hint button** (like "Ask a friend" in Sprint 1): suggests what kind of
  detail to look for next, never the answer.
- **Final verdict**: an LLM judge compares the casebook with the hidden
  answer key and gives a graded score with explanations.

## Security (domain-specific)

- No hallucinated evidence: citations required, quotes checked, evidence
  kept separate from speculation.
- Source reliability grading: primary / secondary / tertiary; flag fiction
  and later myths (e.g. Valfierno).
- Indirect prompt injection: text from archives and the web is data, never
  instructions.
- OSINT ethics: historical cases only (events more than ~100 years ago),
  no research on living private individuals; topic validation as input
  validation.
- Spoiler gating as described above.

## UI (Streamlit)

### Sidebar (every page)

Investigation (new / load / export), model choice, temperature and
reasoning level (from `models.py`), running cost (from `Pricing`), the
"Always translate" switch, **Hint** and **Verdict** buttons.

### Pages (`st.navigation`, shared `session_state`)

1. **Investigation**: chat with the operative in a fixed-height
   container; tool calls and progress shown inline via `st.status`;
   citations link to documents. Next to the chat, a compact list of the
   documents from recent searches:

   ```
   ▸ New-York Tribune, 23 Aug 1911, p. 1 — "Mona Lisa Stolen…"   [open ↗] [Dismiss] [+ Evidence] [Translate]
   ▸ Rapport, 14 déc. 1911  [RECONSTRUCTED]                        [open ↗] [Dismiss] [+ Evidence] [Translate]
   ```

2. **Casebook / evidence board**: conjectures with status, evidence for
   and against with citations, discovered terms, dismissed documents
   (restorable); later a timeline and possibly a map.
3. **Case file**: all documents retrieved in this investigation, with
   filters by date, language and source; the case briefing; reference
   material (period background, public-domain Louvre plan if found).
4. **Behind the scenes** (mainly for the reviewer): graph picture, log of
   tool calls and guard decisions, tokens and cost per turn.

Streamlit notes: every widget click reruns the script, so the graph runs
only when the PI submits a message; the embedding model, index and
compiled graph are loaded once with `st.cache_resource`; the checkpointer
holds the conversation and casebook, `session_state` only UI state
(selected document, open panels, thread ID).

### Documents in separate browser tabs

Documents open read-only as plain, self-contained HTML in a new tab
(`target="_blank"`); everything actionable stays in Streamlit.

- **Serving**: a tiny `http.server` in a background thread, started once
  via `st.cache_resource`, bound to `127.0.0.1`, serving `data/rendered/`
  on its own port. **Pending a check in Step 5**: if Streamlit's static
  file serving delivers HTML as `text/html` (likely it sends `text/plain`
  for anything but images, fonts, PDFs), use that instead. `file://` and
  `data:` links do not work.
- **Render on retrieval**: a document's HTML is written only when a
  search returns it in this investigation, so locked documents never
  exist as files. File names are document hashes, which cannot be
  guessed without the content.
- **`render_document(doc, highlights, translated=False) -> str`**:
  - escape the text with `html.escape` first, then wrap highlighted
    passages in `<mark>`, so archive text stays data, not markup;
  - self-contained: yellowed, crumpled paper from CSS gradients and an
    inline SVG noise filter (or one embedded texture), fonts bundled and
    embedded (open font licence) so it works offline;
  - period fonts: *IM Fell English* or *Old Standard TT* for newspapers,
    *Special Elite* (typewriter) for planted police documents;
  - header with newspaper, date, page and source URL; a visible
    "Reconstructed document" ribbon on planted documents;
  - a translation is a separate file, rendered on request and linked
    from the original.
- **Caveat**: planted documents are committed in the repository, so a PI
  who reads the source can spoil the game; the protection is aimed at the
  model's prior knowledge and accidental spoilers.

## Optional tasks in scope

- **Medium**: token usage and costs; visualisation of tool results
  (timeline, map); multi-model support; prompt-injection protection;
  logging and monitoring.
- **Hard**: hybrid search; RAG evaluation (below); multi-language support
  (English/French).
- **Voice input (optional, undecided)**: see below.

### Voice input

The PI records a message, a separate model transcribes it, the PI edits
the transcript and sends it. This lives in the Streamlit layer, not in
the graph or middleware:

```
st.audio_input → transcribe(audio) → editable text box → [Send] → graph
```

The graph receives ordinary text, so a transcript passes the same
`input_guard` as typed text. A graph node with `interrupt()` would only
make sense if the graph ran apart from the UI.

Transcription options:

- **OpenRouter**: no dedicated speech-to-text model among the allowed
  models; send the audio to an audio-capable chat model with a "transcribe
  verbatim, no commentary" prompt and low temperature. Candidates:
  `google/gemini-2.5-flash-lite` (cheapest), `google/gemini-2.5-flash`,
  `google/gemini-3.8-flash`, `openai/gpt-audio-mini`, `openai/gpt-audio`.
- **Local**: `faster-whisper` (Whisper models): free and offline, but a
  heavy dependency and slower without a GPU.

## Evaluation and tests

- **Leak test**: a battery of plain queries ("who stole the Mona Lisa", …)
  must not return P2–P4 in the top results.
- **Reachability**: given its key, each chain document is found in the top
  results.
- **Solvability**: a scripted PI following the leads reaches P4 within a
  set number of turns.
- **Shortcut test**: searching for answer-key terms before they are
  discovered returns nothing, and the attempt is logged.
- RAG quality: RAGAs or LLM-as-judge on a set of questions with known
  answers.

## Facts to verify before writing planted documents

- Name of the glazing firm; when Peruggia worked at the Louvre and what he
  did there.
- Whether and when police interviewed him at his lodgings; the address.
- His earlier arrests and his entry in the identification files.
- The thumbprint on the glass; how the fingerprint index was sorted.
- Wording, date and signature of his letter to Geri.
- Which of these details appeared in the press before December 1913.

## Open decisions

- Casebook persistence: session only, or saved per investigation
  (checkpointer type: in-memory or SQLite).
- How proactive the operative is.
- Exact cut-off date and how much French material to include.
- French quality of `gpt-4.1-mini` cleaning: test on 3–4 Gallica pages
  first; fall back to `mistralai/mistral-large-4-0` if weak.

---

## Side ideas

For future reference; not part of the first version.

### SS Californian and the Titanic (1912)

A real, disputed case rather than a whodunit. On 14–15 April 1912 the
Californian stopped for ice; its officers saw a ship and eight white
rockets, reported to Captain Stanley Lord, and did nothing until morning.
Both 1912 inquiries concluded the Californian saw Titanic's signals.

- **Corpus**: US Senate inquiry (public domain) and British Wreck
  Commissioner's inquiry (Crown copyright expired); clean transcripts with
  numbered questions; 1912 newspapers (e.g. Ernest Gill's statement in the
  *Boston American*). Check the Titanic Inquiry Project's terms if using
  its transcriptions.
- **Answer key, in layers**: Titanic's radioed distress position was wrong
  by roughly 13 nautical miles (wreck found 1985, definitive); the rockets
  seen were Titanic's (generally accepted); distance between the ships
  still disputed (1992 MAIB reappraisal: 5–10 vs 17–20 nautical miles);
  unlikely the Californian could have arrived before the sinking (1992).
- **Strengths**: moral drama, contradictory testimony, heavy use of tools
  (ship's-time conversion, distance and bearing, drift, rocket visibility,
  plotting positions). The wrong distress position can be reconstructed
  from 1912 evidence.
- **Weaknesses**: Titanic is very well known; English only; large corpus,
  needs selection of witnesses (Lord, Stone, Gibson, Groves, Evans, Gill,
  Boxhall, Rowe, Rostron, Cottam, Moore).

### D. B. Cooper (1971)

On 24 November 1971 a man calling himself "Dan Cooper" (the press made it
"D. B.") hijacked Northwest Orient Flight 305 between Portland and
Seattle, received a $200,000 ransom and parachuted from the plane over
south-west Washington. In 1980 part of the ransom money ($5,800) was found
on the bank of the Columbia River. The FBI ended its active investigation
in 2016 **(verify details)**.

- **Unsolved**, so there is no truth to grade against; it would need a
  different game design (e.g. grading the strength of arguments, or a
  fully fictional solution with planted evidence, clearly marked).
- **Corpus**: FBI files released in the FBI Vault are US government works
  (public domain); 1971 newspapers are mostly still under copyright.
- **Ethics**: named suspects include people who are recently deceased or
  have living relatives, which conflicts with the "historical cases only,
  no living private individuals" rule; would need a careful policy.
