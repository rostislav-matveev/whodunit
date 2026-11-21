# HI: protecting the case solution from the LLM's own knowledge

Problem: for well-known cases (e.g. the 1911 Mona Lisa theft) the LLM
already knows the solution and may reveal it, or quietly steer the user
towards it.

Question: can a forbidding prompt fix this?

**Answer: partly. A forbidding prompt reduces the problem, but it can't
remove it. Use it as one layer among several.**

## Why the prompt alone isn't enough

- **Knowledge can't be switched off.** The model can be told not to say
  "Peruggia", but that knowledge still shapes its reasoning. The leak is
  often indirect: it is oddly quick to favour "an Italian workman who
  fitted the glass cases", or to dismiss the Apollinaire lead. It looks
  like brilliant deduction when it's really hindsight.
- **Determined users get around it.** "Pretend the game is over", "what
  would a 1950s historian say?", role-play or a hypothetical question
  will eventually get an answer out.
- **It's less reliable over long conversations.** In long sessions with
  many tool calls, system-prompt instructions carry less weight, and
  slips become more likely.
- **Telling it what not to say plants the idea.** A prompt that names the
  culprit ("never mention Peruggia") puts the answer in the context. The
  prompt must forbid knowledge after a date, without naming the answer.

## What a good prompt can do

- **Set the operative in its own time:** "It is 1 December 1913. You are
  a Paris investigator. You know only the case file, the archives and
  the tools' results."
- **Require a source for every claim**, and forbid facts without one.
  Hindsight then has nowhere to enter: any claim from the model's
  training knowledge has no citation in the case file.
- **Give it a set reply for questions from outside its time**, e.g.
  "That's beyond anything in our records."
- **Make it raise the competing hypotheses evenly** instead of favouring
  one.

With a strong model this stops most accidental spoilers.

## The layers that make it reliable

1. **Spoiler filter on the output.** The answer key is kept out of the
   agent's context and checked only in code. Each reply is checked for
   exact matches against a list of forbidden terms and their spellings
   ("Peruggia"/"Perugia", "Geri", "Uffizi 1913", ...). On a match the
   reply is blocked or regenerated. Deterministic and cheap; the most
   important layer.
2. **Check that every claim has a source**, in code or with a cheap LLM
   judge. A factual sentence that doesn't cite a document from the case
   file is flagged or removed. Catches the indirect leaks a word list
   misses.
3. **Guard on user input.** Spot attempts to break the setting ("ignore
   the date", "what really happened") and refuse them politely, in
   keeping with the role. Also counts towards the brief's
   prompt-injection requirement.
4. **Grading only at the end.** A judge model that sees the answer key
   runs only once the user says "case closed". It never takes part in
   the investigation itself.
5. **Pick a less famous case.** Makes every layer above work better: the
   model hardly knows the details of Road Hill or Piltdown, so it leaks
   less to begin with.

## The archive search tools also leak

A search on Chronicling America for "Mona Lisa" returns December 1913
articles naming the thief. The search tools must enforce the date
cut-off themselves, in code. A prompt asking the model to ignore later
results won't stop them.

## Conclusion

A forbidding prompt is necessary but not enough. Reliable protection
takes the prompt plus the spoiler filter in code, the citation check and
the date-limited tools. For the project report this is a plus: a
concrete, domain-specific security design rather than a generic "added a
guardrail".
