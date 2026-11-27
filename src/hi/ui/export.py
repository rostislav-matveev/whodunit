"""The investigation as a Markdown report, for the Export button.

It holds only what the state holds, so before the verdict nothing of the
answer key can be in it. Citations are resolved to source and date.
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### Parts of the report
from langchain_core.messages import AIMessage, HumanMessage

from ..agent.guards import CITATION
from ..llm import total_cost


def _source(article):
    badge = ", reconstructed" if article["synthetic"] else ""
    return f"{article['label']}, {article['date']}{badge}"


def _cite(text, articles):
    """Citation tags as 'source, date (doc:id)'; unknown IDs stay as they are."""
    def resolve(match):
        article = articles.get(match.group(1))
        return f"[{_source(article)} · doc:{match.group(1)}]" if article else match.group(0)
    return CITATION.sub(resolve, text)


def _conversation(messages, articles):
    """The PI's messages and the operative's replies, without tool calls."""
    lines = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append(f"**PI:** {m.text}")
        elif isinstance(m, AIMessage) and m.text and not m.tool_calls:
            lines.append(f"**Operative:** {_cite(m.text, articles)}")
    return lines


def _evidence(items, articles):
    return [ f"- {e['stance']}: “{e['quote']}” — {_source(articles[e['doc_id']])} (doc:{e['doc_id']})"
             + (f". {e['note']}" if e["note"] else "")
             for e in items ]


def _history(entry):
    return [ f"  - turn {h['turn']}: {h['change']}" + (f" ({h['reason']})" if h["reason"] else "")
             for h in entry["history"] ]


def _casebook(casebook, articles):
    lines = ["## Conjectures", ""]
    for c in casebook.get("conjectures", {}).values():
        lines += [f"### {c['id']} ({c['status']})", "", c["text"], ""]
        lines += _evidence(c["evidence"], articles) + ["- history:"] + _history(c) + [""]
    lines += ["## Suspects", ""]
    for s in casebook.get("suspects", {}).values():
        lines += [f"### {s['name']} ({s['status']})", "", s["description"], ""]
        lines += _evidence(s["evidence"], articles) + ["- history:"] + _history(s) + [""]
    lines += ["## Timeline", ""]
    for e in sorted(casebook.get("events", {}).values(), key=lambda e: (e["date"], e["time"])):
        when = f"{e['date']} {e['time']}".rstrip()
        lines.append(f"- **{when}** {e['text']} — “{e['quote']}” — {_source(articles[e['doc_id']])}")
    lines += ["", "## Dismissed documents", ""]
    for doc_id, d in casebook.get("documents", {}).items():
        if d["status"] == "dismissed":
            lines.append(f"- {_source(articles[doc_id])} (doc:{doc_id}): {d['history'][-1]['reason']}")
    return lines


################################################################################
### The report


def report(state, articles, briefing, exported):
    """The investigation as Markdown; `exported` is the export's date."""
    casebook = state.get("casebook", {})
    lines = ["# Whodunit: the Mona Lisa case", "", f"Exported {exported}.", "",
             "## Briefing", "", briefing.strip(), "", "## Conversation", ""]
    for line in _conversation(state.get("messages", []), articles):
        lines += [line, ""]
    lines += _casebook(casebook, articles) + [""]
    if verdict := state.get("verdict"):
        lines += ["## Verdict", "", f"{verdict['score']} of {verdict['total']} points "
                  "(the full verdict and the reveal are in the conversation).", ""]
    lines += ["## Cost", "", str(total_cost(state.get("costs", {}))), ""]
    return "\n".join(lines)


__all__ += ["report"]
