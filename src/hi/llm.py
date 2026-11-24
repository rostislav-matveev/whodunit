"""Chat models through OpenRouter's OpenAI-compatible API, and their
token counts and cost.

The cost is what OpenRouter reports it billed for each call. It can be
several times the listed price in Models, as OpenRouter may route a
call to a pricier provider; the listed price is only the fallback for
a response without a reported cost."""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### Chat models
from langchain_openai import ChatOpenAI

from .models import Models, OPENROUTER_API_KEY, OPENROUTER_URL


def chat_model(name, **kwargs):
    """ChatOpenAI for a model by short name, e.g. 'gpt-4.1-mini';
    kwargs (temperature, callbacks, ...) go to ChatOpenAI."""
    return ChatOpenAI(model=Models[name].id, base_url=OPENROUTER_URL,
                      api_key=OPENROUTER_API_KEY, **kwargs)


__all__ += ["chat_model"]

################################################################################
### Cost of calls
from dataclasses import astuple, dataclass


@dataclass(frozen=True)
class Cost:
    """Token counts and cost of one or more model calls."""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0       ### part of input_tokens
    reasoning_tokens: int = 0    ### part of output_tokens
    usd: float = 0.0

    def __add__(self, other):
        return Cost(*(a + b for a, b in zip(astuple(self), astuple(other))))

    def __str__(self):
        return ( f"{self.calls} calls, {self.input_tokens:,} input tokens "
                 f"({self.cached_tokens:,} cached), {self.output_tokens:,} output tokens "
                 f"({self.reasoning_tokens:,} reasoning), ${self.usd:.4f}" )


def merge_costs(old, new):
    """Reducer for the state's costs, {AI message ID: Cost}. Keyed by
    message, so a cost that comes back again with the operative
    subgraph's state is not counted twice."""
    return {**(old or {}), **new}


def total_cost(costs):
    """Sum of the costs in a {message ID: Cost} dict."""
    return sum(costs.values(), Cost())


def _listed_usd(model_id, usage):
    """Cost at the listed prices of Models, in cents per million tokens."""
    model = next((m for m in Models.values() if m.id == model_id), None)
    if model is None:
        _msg.warning(f"no listed prices for {model_id!r}, cost counted as 0")
        return 0.0
    prices = model.pricing
    cached = usage.get("input_token_details", {}).get("cache_read", 0)
    cents = ( (usage["input_tokens"] - cached) * (prices.prompt or 0)
              + cached * (prices.input_cache_read or prices.prompt or 0)
              + usage["output_tokens"] * (prices.completion or 0) ) / 1e6
    return cents / 100


def cost_of(message):
    """Cost of the call that produced an AIMessage."""
    usage = message.usage_metadata
    if usage is None:
        return Cost(calls=1)
    usd = message.response_metadata.get("token_usage", {}).get("cost")
    if usd is None:
        usd = _listed_usd(message.response_metadata.get("model_name"), usage)
    return Cost( calls=1,
                 input_tokens=usage["input_tokens"],
                 output_tokens=usage["output_tokens"],
                 cached_tokens=usage.get("input_token_details", {}).get("cache_read", 0),
                 reasoning_tokens=usage.get("output_token_details", {}).get("reasoning", 0),
                 usd=usd )


__all__ += ["Cost", "merge_costs", "total_cost", "cost_of"]

################################################################################
### Tracking calls
from langchain_core.callbacks import BaseCallbackHandler


class CostTracker(BaseCallbackHandler):
    """Adds up the cost of the calls of every model it is passed to,
    as chat_model(name, callbacks=[tracker]); the sum is `total`."""

    def __init__(self):
        self.total = Cost()

    def on_llm_end(self, response, **kwargs):
        for generations in response.generations:
            for generation in generations:
                self.total += cost_of(generation.message)


__all__ += ["CostTracker"]
