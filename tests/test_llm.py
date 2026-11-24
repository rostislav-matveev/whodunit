from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from hi.llm import Cost, CostTracker, cost_of, merge_costs, total_cost
from hi.models import Models

USAGE = { "input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200,
          "input_token_details": {"cache_read": 400},
          "output_token_details": {"reasoning": 150} }


def _message(cost=None, model="openai/gpt-4.1-mini"):
    token_usage = {} if cost is None else {"cost": cost}
    return AIMessage("hi", usage_metadata=USAGE,
                     response_metadata={"token_usage": token_usage, "model_name": model})


def test_billed_cost_and_tokens():
    assert cost_of(_message(0.002)) == Cost(calls=1, input_tokens=1000, output_tokens=200,
                                            cached_tokens=400, reasoning_tokens=150, usd=0.002)


def test_listed_prices_when_not_billed():
    prices = Models["gpt-4.1-mini"].pricing
    cents = (600 * prices.prompt + 400 * prices.input_cache_read + 200 * prices.completion) / 1e6
    assert abs(cost_of(_message()).usd - cents / 100) < 1e-12
    assert cost_of(_message(model="nobody/unknown")).usd == 0.0


def test_no_usage_still_counts_the_call():
    assert cost_of(AIMessage("hi")) == Cost(calls=1)


def test_costs_add_up():
    one = cost_of(_message(0.002))
    assert total_cost(merge_costs({"a": one}, {"b": one})) == Cost(2, 2000, 400, 800, 300, 0.004)
    assert total_cost(merge_costs({"a": one}, {"a": one})) == one   # the same call counts once
    tracker = CostTracker()
    tracker.on_llm_end(LLMResult(generations=[[ChatGeneration(message=_message(0.001))],
                                              [ChatGeneration(message=_message(0.002))]]))
    assert tracker.total.calls == 2 and abs(tracker.total.usd - 0.003) < 1e-12
