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

- Cut-off: **before about 10 December 1913**. Nothing later goes in,
  including retrospectives.
- English: US newspapers from Chronicling America (Library of Congress,
  free API, no key).
- French: newspapers from Gallica (BnF).
- All 1911–1913 press is public domain, so the corpus can be committed
  to the repository. Keep a source list (title, date, page, URL) in the
  README.
- Expect poor OCR in newspaper scans; budget time for cleaning.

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
- **Mark them openly**: `synthetic: true` in metadata, a separate folder,
  a "reconstructed" badge on citations in the UI, a reveal at the end, and
  a note in the README for the reviewer.

#### Document metadata

```yaml
id: P2
synthetic: true
chain_step: 2
requires: [P1]          # retrievable only after P1 was retrieved this session
unlock_terms: [...]     # answer-key terms this document makes usable in queries
date: 1911-12-..
source_label: "Reconstructed document"
```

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
   locks and query gating.
2. **`casebook`** — add a conjecture, attach evidence for or against with
   citations, set status (open / supported / rejected); tracks discovered
   terms. Shown in the UI as an evidence board.
3. **`archive_search`** — live search in Chronicling America (and possibly
   Gallica), restricted to dates before the cut-off.
4. **`timeline`** — build and order events from cited sources.
5. **`check_quote`** — verify that a quotation appears in the cited
   document.
6. Possibly **`map_places`** — plot addresses in Paris on a map.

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
  English↔French translation of queries.
- **Hybrid search**: the chain depends on exact names and numbers, which
  keyword search (BM25) finds and embedding search misses.
- Embeddings: local Sentence Transformers as in Sprint 1, or
  `qwen/qwen3-embedding-8b` via OpenRouter (undecided). Vector store
  undecided (e.g. Chroma or FAISS).
- Chunking: Docling, as in Sprint 1.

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

- Chat with the operative; sources shown with each answer, reconstructed
  documents badged.
- Evidence board (casebook), timeline, tool-call results, progress
  indicators for retrieval and archive calls.
- Sidebar: model choice, temperature and reasoning level (from
  `models.py`), running cost (from `Pricing`), export of the investigation.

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

- Vector store and embedding model.
- Casebook persistence: session only, or saved per investigation
  (checkpointer type: in-memory or SQLite).
- How proactive the operative is.
- Exact cut-off date and how much French material to include.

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
