import json
from types import SimpleNamespace as NS

import pytest

from portfolio_checkup.assistant import parse_search_result, unverified_numbers
from portfolio_checkup.etf_holdings import HoldingsValidationError
from portfolio_checkup.exposure import analyze
from portfolio_checkup.llm_providers import AnthropicProvider, GeminiProvider, OpenAIProvider
from portfolio_checkup.llm_tools import PortfolioTools, ToolError


@pytest.fixture
def tools(market, holdings, mixed_positions):
    return PortfolioTools(analyze(mixed_positions, market, holdings), market, holdings.get)


def test_company_exposure_tool(tools):
    r = json.loads(tools.call("get_company_exposure", {"company": "A公司"}))
    assert r["合併曝險_元"] == 52_000 and r["占組合_%"] == 52.0
    assert {s["來源商品"] for s in r["來源明細"]} == {"A公司（1111）", "ETF甲（0091）", "ETF乙（0092）"}
    assert json.loads(tools.call("get_company_exposure", {"company": "3333"}))["是否持有"] is False


def test_unknown_company_raises(tools):
    with pytest.raises(ToolError):
        tools.call("get_company_exposure", {"company": "不存在公司"})


def test_scenario_tool(tools):
    r = json.loads(tools.call("run_scenario", {"target_type": "company", "target": "1111", "drop_pct": 10}))
    assert r["估計損失_元"] == 5_200 and r["占組合_%"] == 5.2
    r = json.loads(tools.call("run_scenario", {"target_type": "industry", "target": "半導體", "drop_pct": 20}))
    assert r["估計損失_元"] == 10_400
    with pytest.raises(ToolError):
        tools.call("run_scenario", {"target_type": "industry", "target": "航運業", "drop_pct": 10})
    with pytest.raises(ToolError):
        tools.call("run_scenario", {"target_type": "company", "target": "1111", "drop_pct": 150})


def test_overlap_and_status_tools(tools):
    r = json.loads(tools.call("get_etf_overlap", {"etf_a": "0091", "etf_b": "0092"}))
    assert r["重疊度_%"] == 60.0
    with pytest.raises(ToolError):
        tools.call("get_etf_overlap", {"etf_a": "0091", "etf_b": "0093"})
    s = json.loads(tools.call("get_data_status", {}))
    assert {e["代號"] for e in s["ETF持股資料"]} == {"0091", "0092"}


def test_unverified_numbers(tools):
    tools.summary()
    tools.call("run_scenario", {"target_type": "company", "target": "1111", "drop_pct": 10})
    text = ("A公司（1111）合併曝險 52,000 元，約 5.2 萬元，占組合 52%。3 檔商品都含 A公司。"
            "若下跌 10%，損失 5,200 元（5.2%），資料日期 2026-12-14。另有 99.9% 是捏造的。")
    assert unverified_numbers(text, tools.known_numbers, {"1111"}) == ["99.9%"]


def test_parse_search_result(market):
    text = '說明文字 {"as_of": "2026-12-10", "source_url": "https://example.com/etf", "holdings": [' \
           '{"code": "1111", "name": "A公司", "weight_pct": 40}, {"code": "", "name": "B公司", "weight_pct": 30},' \
           '{"code": "", "name": "海外股", "weight_pct": 5}]}'
    h = parse_search_result("0093", text, market, "測試")
    assert h.stock_weight == pytest.approx(0.70)
    assert h.other_weight == pytest.approx(0.05)
    assert h.undecomposed_weight == pytest.approx(0.25)
    assert "https://example.com/etf" in h.source
    assert parse_search_result("0093", '{"holdings": []}', market, "測試") is None


@pytest.mark.parametrize("text", [
    '{"as_of": "2026-12-10", "holdings": [{"code": "1111", "name": "A公司", "weight_pct": 40}]}',
    '{"source_url": "https://x", "holdings": [{"name": "A公司", "weight_pct": 80}, {"name": "B公司", "weight_pct": 50}]}',
    '{"source_url": "https://x", "holdings": [{"name": "海外股", "weight_pct": 50}]}',
    "找不到資料",
])
def test_parse_search_result_rejects(market, text):
    with pytest.raises(HoldingsValidationError):
        parse_search_result("0093", text, market, "測試")


# --- 以模擬 SDK 回應驗證三家 provider 的 tool loop ---

def _provider(cls, client):
    p = cls.__new__(cls)
    p.api_key, p.model, p.client = "k", "m", client
    return p


def test_anthropic_tool_loop(tools):
    replies = iter([
        NS(stop_reason="tool_use", content=[NS(type="tool_use", id="t1", name="get_company_exposure",
                                                input={"company": "1111"})]),
        NS(stop_reason="end_turn", content=[NS(type="text", text="A公司占 52%")]),
    ])
    sent = []
    client = NS(beta=NS(messages=NS(create=lambda **kw: sent.append(kw) or next(replies))))
    r = _provider(AnthropicProvider, client).chat("sys", [], "問題", tools)
    assert r.text == "A公司占 52%" and r.tool_calls[0].name == "get_company_exposure"
    tool_result = sent[1]["messages"][-1]["content"][0]
    assert tool_result["tool_use_id"] == "t1" and "52000" in tool_result["content"]
    assert sent[0]["fallbacks"] == "default"


def test_openai_tool_loop(tools):
    replies = iter([
        NS(id="r1", output=[NS(type="function_call", call_id="c1", name="run_scenario",
                               arguments='{"target_type":"company","target":"1111","drop_pct":10}')]),
        NS(id="r2", output=[NS(type="message")], output_text="損失 5,200 元"),
    ])
    sent = []
    client = NS(responses=NS(create=lambda **kw: sent.append(kw) or next(replies)))
    r = _provider(OpenAIProvider, client).chat("sys", [], "問題", tools)
    assert r.text == "損失 5,200 元"
    assert sent[1]["previous_response_id"] == "r1" and sent[1]["input"][0]["call_id"] == "c1"


def test_gemini_tool_loop(tools):
    replies = iter([
        NS(function_calls=[NS(name="get_data_status", args={}, id="g1")],
           candidates=[NS(content={"role": "model"})]),
        NS(function_calls=None, text="資料日期 2026-12-14"),
    ])
    client = NS(models=NS(generate_content=lambda **kw: next(replies)))
    r = _provider(GeminiProvider, client).chat("sys", [], "問題", tools)
    assert r.text == "資料日期 2026-12-14" and r.tool_calls[0].name == "get_data_status"
