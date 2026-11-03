"""Offline tests: a fake System One server stands in for Jev/Kev."""

import asyncio
import json

import httpx2
import pytest
from typesafe_sdk import AsyncTypeSafeClient

import harness

PAIRS = [
    {"pair_id": "t:1", "question": "Q1", "chosen": "short right", "rejected": "much longer wrong answer"},
    {"pair_id": "t:2", "question": "Q2", "chosen": "a much longer right answer", "rejected": "wrong"},
]


def fake_server(calls):
    """Prefers the longer response, with a small bias toward position A."""

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        s = body["state"]
        la, lb = len(s["response_A"]), len(s["response_B"])
        pa = min(0.95, max(0.05, 0.5 + 0.4 * (la - lb) / max(la, lb) + 0.05))
        return httpx2.Response(200, json={
            "model": body.get("model", "jev-1.13.0"),
            "answers": {"verdict": {"type": "choice", "choice": "A" if pa >= 0.5 else "B",
                                    "confidence": abs(2 * pa - 1),
                                    "probabilities": {"A": pa, "B": 1 - pa}}},
            "usage": {"input_tokens": 1000, "output_tokens": 0},
        })

    return httpx2.MockTransport(handler)


@pytest.fixture
def judge(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "CACHE", tmp_path)
    return harness.Judge("fake", "jev-1.13.0", usd_per_mtok=0.042)


def run(judge, calls, max_usd=1.0):
    client = AsyncTypeSafeClient(api_key="test", model=judge.model, transport=fake_server(calls))
    return asyncio.run(harness.run(PAIRS, judge, max_usd=max_usd, client=client, progress=False))


def test_both_orders_and_rubric(judge):
    calls = []
    run(judge, calls)
    assert len(calls) == 4
    for c in calls:
        assert c["model"] == "jev-1.13.0"
        v = c["questions"]["verdict"]
        assert v["instructions"] == harness.PAIR_INSTRUCTIONS
        assert set(v["criteria"]) == {"A", "B"}
    shown_first = {(c["state"]["question"], c["state"]["response_A"]) for c in calls}
    assert ("Q1", "short right") in shown_first and ("Q1", "much longer wrong answer") in shown_first


def test_average_over_orders(judge):
    results, spend = run(judge, [])
    r1, r2 = results
    # P(chosen) is averaged over both orders, so the position-A bias cancels.
    assert r1["p_chosen"] == pytest.approx((r1["p_chosen_cA"] + r1["p_chosen_cB"]) / 2)
    assert r1["p_chosen_cA"] - r1["p_chosen_cB"] == pytest.approx(0.10)
    assert r1["correct"] is False and r2["correct"] is True  # fake judge prefers length
    assert r1["q"] == pytest.approx(max(r1["p_chosen"], 1 - r1["p_chosen"]))
    assert spend["calls"] == 4 and spend["tokens"] == 4000


def test_cache_means_no_second_payment(judge):
    run(judge, [])
    calls = []
    results, spend = run(judge, calls)
    assert calls == [] and spend["calls"] == 0
    assert all(r["q"] is not None for r in results)
    assert harness.plan(PAIRS, judge)["to_call"] == 0


def test_budget_stops_new_calls(judge):
    calls = []
    # 1,000 tokens per call at $0.042/M = $0.000042; budget allows only the first few.
    client = AsyncTypeSafeClient(api_key="test", model=judge.model, transport=fake_server(calls))
    results, spend = asyncio.run(harness.run(PAIRS, judge, max_usd=0.00004, concurrency=1,
                                             client=client, progress=False))
    assert len(calls) == 1
    assert any(r.get("q") is None for r in results)


def test_plan_estimates_cost(judge):
    p = harness.plan(PAIRS, judge)
    assert p["calls"] == 4 and p["to_call"] == 4 and p["est_usd"] > 0
