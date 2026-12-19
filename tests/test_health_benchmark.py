"""健檢警示與大盤比較（使用 conftest 的虛構市場）。"""
import pandas as pd
import pytest

from portfolio_checkup.benchmark import compare
from portfolio_checkup.etf_holdings import from_raw
from portfolio_checkup.exposure import analyze
from portfolio_checkup.health import CAUTION, INFO, WARN, evaluate
from portfolio_checkup.llm_tools import PortfolioTools

from .conftest import D


@pytest.fixture
def analysis(market, holdings, mixed_positions):
    return analyze(mixed_positions, market, holdings)


@pytest.fixture
def bench(market):
    # 虛構大盤：A 60%、B 30%、C 10%（半導體 70%、金融 30%）
    return from_raw("0050", pd.DataFrame({"code": ["1111", "2222", "3333"], "name": ["A公司", "B公司", "C公司"],
                                          "weight": [0.6, 0.3, 0.1]}), market, D, "測試")


def test_compare_with_benchmark(analysis, bench, market):
    bm = compare(analysis, bench, market)
    ind = bm["industries"].set_index("industry")
    # 組合：A 52,000、B 42,000（計畫書範例）→ 已拆解台股 94,000
    assert ind.loc["半導體", "port_pct"] == pytest.approx(52 / 94)
    assert ind.loc["半導體", "bench_pct"] == pytest.approx(0.7)
    assert ind.loc["半導體", "diff_pp"] == pytest.approx((52 / 94 - 0.7) * 100)
    assert ind["port_pct"].sum() == pytest.approx(1) and ind["bench_pct"].sum() == pytest.approx(1)
    comp = bm["companies"].set_index("code")
    assert comp.loc["3333", "port_pct"] == 0 and comp.loc["3333", "bench_pct"] == pytest.approx(0.1)
    assert compare(analysis, None, market) is None


def test_health_flags(analysis, holdings, bench, market):
    flags = evaluate(analysis, holdings, compare(analysis, bench, market))
    by_cat = {}
    for f in flags:
        by_cat.setdefault(f["category"], []).append(f)
    # A 52%、B 42% 都 ≥20% → 警示
    assert [f["level"] for f in by_cat["單一公司集中"]] == [WARN, WARN]
    assert "52.0%" in by_cat["單一公司集中"][0]["title"]
    # 半導體 52%、金融 42%；半導體附上大盤比重
    assert {f["level"] for f in by_cat["單一產業集中"]} == {WARN, CAUTION}
    assert "70.0%" in next(f for f in by_cat["單一產業集中"] if "半導體" in f["title"])["detail"]
    # 有效持股數約 2 → 警示
    assert by_cat["分散程度"][0]["level"] == WARN
    # 甲（A40 B50）與乙（A10 B85）重疊 60% → 注意
    assert by_cat["ETF 重疊"][0]["level"] == CAUTION and "60.0%" in by_cat["ETF 重疊"][0]["title"]
    # A 直接 30,000，透過 ETF 再 22,000 → 隱藏曝險提示
    assert by_cat["隱藏曝險"][0]["level"] == INFO
    # 依嚴重程度排序
    order = {WARN: 0, CAUTION: 1, INFO: 2}
    assert [order[f["level"]] for f in flags] == sorted(order[f["level"]] for f in flags)


def test_pure_stocks_have_no_etf_flags(market):
    positions = pd.DataFrame({"code": ["1111", "2222", "3333"], "shares": [1.0, 2.0, 5.0], "avg_cost": [1.0] * 3})
    cats = {f["category"] for f in evaluate(analyze(positions, market, {}), {})}
    assert "單一公司集中" in cats
    assert "ETF 重疊" not in cats and "隱藏曝險" not in cats


def test_summary_includes_health_and_benchmark(analysis, holdings, bench, market):
    bm = compare(analysis, bench, market)
    tools = PortfolioTools(analysis, market, holdings.get, health=evaluate(analysis, holdings, bm), benchmark=bm)
    s = tools.summary()
    assert s["健檢警示"][0]["等級"] == WARN
    assert s["與大盤比較"]["產業差異最大"][0]["產業"] in ("半導體", "金融保險")
    assert PortfolioTools(analysis, market, holdings.get).summary()["健檢警示"] == "未觸發任何門檻"
