"""近期動態與 ETF 成分股更新（皆以假的 provider 測試，不呼叫外部 API）。"""
import datetime as dt
import json

import pandas as pd
import pytest

from portfolio_checkup.assistant import NEWS_PROMPT, recent_news, refresh_holdings, stale_etfs
from portfolio_checkup.etf_holdings import from_raw
from portfolio_checkup.exposure import analyze

TODAY = dt.date(2026, 12, 19)


class FakeProvider:
    label = "假 LLM"

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def web_search(self, prompt):
        self.prompts.append(prompt)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _search_reply(as_of, weights):
    items = [{"code": c, "name": n, "weight_pct": w} for c, n, w in weights]
    return json.dumps({"as_of": as_of, "source_url": "https://example.com/etf", "holdings": items}, ensure_ascii=False)


def _holding(market, code, as_of, source="MoneyDJ 持股明細"):
    return from_raw(code, pd.DataFrame({"name": ["A公司", "B公司"], "weight": [0.40, 0.50]}), market, as_of, source)


def test_stale_etfs(market):
    holdings = {
        "0091": _holding(market, "0091", TODAY - dt.timedelta(days=10)),            # 新：不列
        "0092": _holding(market, "0092", TODAY - dt.timedelta(days=20)),            # 舊
        "0093": _holding(market, "0093", None),                                     # 沒日期
        "0094": _holding(market, "0091", TODAY, "MoneyDJ 持股明細（本機快照）"),       # 快照
        "0095": _holding(market, "0091", None, "使用者上傳 CSV"),                     # 使用者：不列
        "0096": None,
    }
    rows = {r["code"]: r for r in stale_etfs(holdings, TODAY)}
    assert set(rows) == {"0092", "0093", "0094"}
    assert rows["0092"]["days"] == 20 and "20 天" in rows["0092"]["reason"]
    assert rows["0093"]["reason"] == "沒有資料日期"
    assert "快照" in rows["0094"]["reason"]


def test_refresh_accepts_newer_complete_data(market):
    current = _holding(market, "0091", dt.date(2026, 12, 1))
    llm = FakeProvider(_search_reply("2026-12-17", [("1111", "A公司", 45), ("2222", "B公司", 47)]))
    new, reason = refresh_holdings(llm, "0091", current, market)
    assert new is not None and new.as_of == dt.date(2026, 12, 17)
    assert new.stock_weight == pytest.approx(0.92)
    assert "已更新" in reason and "ETF甲" in llm.prompts[0]


@pytest.mark.parametrize("reply, expected", [
    (_search_reply("2026-11-30", [("1111", "A公司", 45), ("2222", "B公司", 47)]), "沒有比原資料"),
    (_search_reply("2026-12-17", [("1111", "A公司", 45)]), "可能只抓到前幾大持股"),
    (_search_reply("", [("1111", "A公司", 45), ("2222", "B公司", 47)]), "沒有資料日期"),
    ('{"holdings": []}', "找不到可信來源"),
    (_search_reply("2026-12-17", [("1111", "A公司", 80), ("2222", "B公司", 80)]), "驗證未通過"),
    (RuntimeError("連線逾時"), "搜尋失敗"),
])
def test_refresh_keeps_old_data(market, reply, expected):
    current = _holding(market, "0091", dt.date(2026, 12, 1))
    new, reason = refresh_holdings(FakeProvider(reply), "0091", current, market)
    assert new is None
    assert expected in reason and "保留原資料" in reason


def test_recent_news_prompt(market, holdings, mixed_positions):
    a = analyze(mixed_positions, market, holdings)
    llm = FakeProvider("- 12/18 A公司 法說會（[來源](https://example.com)）")
    text = recent_news(llm, a, today=TODAY)
    assert text.startswith("- 12/18")
    prompt = llm.prompts[0]
    assert "2026-12-19" in prompt and "A公司（1111）" in prompt and "半導體" in prompt
    assert "非台股" not in prompt and "未拆解" not in prompt
    assert NEWS_PROMPT.split("。")[0][:4] in prompt
