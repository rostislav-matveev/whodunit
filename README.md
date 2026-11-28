# Whodunit: the Mona Lisa case

> *Paris, the first of December, 1913.*
>
> **WANTED — a private investigator of discretion and patience,** to
> succeed where the Sûreté has failed. Twenty-seven months have passed
> since Leonardo's *Joconde* was carried out of the Louvre in broad
> daylight, and the police have nothing to show for it but an empty frame
> and a great many theories. An operative is provided, with the run of the
> newspapers of two years, French and foreign. Apply to the editor, in
> confidence.

![The investigation: the chief's orders, the operative's report with its sources, the documents found](docs/screenshot.png)

Whodunit is a detective game played against the newspaper archives of
1911–1913. You are the investigator; a diligent, if occasionally
excitable, operative searches the press for you, keeps your notes, and
cites a source for every fact it reports. The case is a real one, and so
are nearly seven hundred of its documents. Somewhere among them lies the
detail that nobody at the time followed up.

**For the gentlemen and ladies of the examining board:** the workings of
the machine, its evaluation, and the solution of the case are set out in
[EVALUATORS.md](EVALUATORS.md). Be warned that it gives the game away.

## How the game is played

- **Give your orders in plain words**, in English or in French: *"Find
  what the police found on the glass"*, *"Cherche ce que le Matin écrit du
  cadre"*. Your operative searches both languages at once, reads what it
  finds, and reports, marking which is evidence and which its own
  speculation.
- **Read the papers yourself.** Every document found is listed beside the
  conversation; open it and it appears as it was printed. French articles
  may be translated into English at the press of a button, or always, if
  you so choose.
- **Keep the casebook.** Have your operative note conjectures and
  suspects, attach evidence for or against them, quoted exactly from the
  papers, and set dated events upon the timeline. You may pursue a
  conjecture, reopen one you rejected, add evidence of your own, and
  dismiss a document that leads nowhere.
- **Ask for a hint** when the trail goes cold. Your operative will
  suggest what kind of detail to look for, never the answer.
- **Deliver your verdict** when you are ready. Your casebook is weighed
  against the truth, a score is given out of fifteen, and the whole story
  is told. The verdict is final: after it, the solution is no secret.

A word of advice: your operative is a creature of 1913. It knows only
what the papers have printed, and it will not be drawn on names it has
not seen in them. Nor will it run errands outside the case.

### The pages

| Page | What you will find there |
|---|---|
| **Investigation** | The conversation with your operative, and the ten documents found most lately. |
| **Casebook** | Conjectures, suspects, the timeline, and dismissed documents. |
| **Case file** | The briefing, and every document found so far, to be sorted by language, newspaper and date. |
| **Behind the scenes** | The machinery: a picture of the graph, the searches made each turn, and what each turn cost. |

In the sidebar: begin a new investigation, save one under a name and
resume it later, ask for a hint or the verdict, export the investigation
as a written report, choose the model, and see what the investigation has
cost so far. A whole game costs a few cents.

## Setting up

You need Python 3.11 or later with [uv](https://docs.astral.sh/uv/), and
an [OpenRouter](https://openrouter.ai/) API key. In a clone of this
repository:

```bash
uv sync
echo "OPENROUTER_API_KEY=sk-or-..." > .env
uv run streamlit run app.py
```

The first start downloads the embedding model
(`Qwen/Qwen3-Embedding-0.6B`, about 1.2 GB) from Hugging Face, which takes
a few minutes on a slow line; later starts take a few seconds. The search index of the case is
in the repository (`data/index/`), so nothing else needs building.
Investigations are kept in `data/investigations.sqlite`.

There is also a plain console version: `uv run hi`, with the commands
`/casebook`, `/cost`, `/hint`, `/verdict` and `/quit`.

## The sources

The English papers are American newspapers digitised by the Library of
Congress (Chronicling America), as cut into articles by the
[American Stories](https://huggingface.co/datasets/dell-research-harvard/AmericanStories)
dataset (CC BY 4.0). The French papers are digitised by the Bibliothèque
nationale de France (Gallica), through the OCR of
[PleIAs/French-PD-Newspapers](https://huggingface.co/datasets/PleIAs/French-PD-Newspapers).
All were printed between 21 August 1911 and 30 November 1913 and are in
the public domain. The text is the archives' own OCR, with its errors
corrected by a model and checked against the original. The full list,
with links to the pages, is in [docs/SOURCES.md](docs/SOURCES.md).

A few documents are reconstructed for the game, in the style of the
period, and marked *reconstructed* wherever they appear.

## For developers

```bash
uv run pytest                 # unit tests, offline, a few seconds
uv run pytest evals           # evaluation on the real case, offline, under a minute
uv run pytest evals --live    # also the evaluations that call models, a few cents
```

| Where | What |
|---|---|
| `app.py`, `src/hi/ui/` | The Streamlit application and its pages |
| `src/hi/agent/` | The graph: guards, router, judge, hints, the operative |
| `src/hi/tools/` | The operative's tools: search and casebook |
| `src/hi/retrieval/` | Index, embeddings, BM25, fusion, locks, term gating |
| `src/hi/corpus/` | Building the corpus from the archives (a side tool) |
| `cases/mona_lisa/` | The case: briefing, sources, answer key, gated terms |
| `tests/`, `evals/` | Unit tests and the evaluation suite |
| `PLAN.md` | The design, decisions and implementation steps in full |
