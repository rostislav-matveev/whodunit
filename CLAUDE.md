# General Instructions

## Before implementing:

**Don't assume. Don't hide confusion. Surface tradeoffs.**

- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.
- completely ignore all files and directories with names starting with
  tmp, glob `[tT][mM][pP]*`, unless explicitly asked to examine the
  content of such file.
  
## Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.
- Ask yourself: "Would a senior engineer say this is overcomplicated?"
  If yes, simplify.

## Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## Logging

- Module loggers are always named `_msg`
  (`_msg = logging.getLogger(__name__)`). If you find a logger named
  `msg`, report it and rename it to `_msg`.

# Project

Whodunit, see PLAN.md for the design, the existing modules and the
project layout. Run everything through uv (`uv run ...`): the system
`python3` is too old for this code; the project uses Python 3.11.
