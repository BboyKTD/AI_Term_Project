import pandas as pd
import pytest

from portfolio_checkup.exposure import (
    DIRECT, OTHER_INDUSTRY, UNDECOMPOSED_INDUSTRY, VIA_ETF, analyze, company_sources,
    etf_overlap, scenario_company, scenario_industry,
)


def test_plan_example_combined_exposure(market, holdings, mixed_positions):
    a = analyze(mixed_positions, market, holdings)
    assert a.mode == "混合配置"
    assert a.total_value == pytest.approx(100_000)
    row = a.companies.set_index("code").loc["1111"]
    assert row["value"] == pytest.approx(52_000)
    assert row["pct"] == pytest.approx(0.52)
    assert row["direct_value"] == pytest.approx(30_000)
    assert row["indirect_value"] == pytest.approx(22_000)
    assert row["n_sources"] == 3


def test_plan_example_scenario(market, holdings, mixed_positions):
    a = analyze(mixed_positions, market, holdings)
    s = scenario_company(a, "1111", 0.10)
    assert s["loss"] == pytest.approx(5_200)
    assert s["portfolio_impact"] == pytest.approx(0.052)


def test_exposure_lines_sum_to_total_value(market, holdings, mixed_positions):
    a = analyze(mixed_positions, market, holdings)
    assert a.lines["value"].sum() == pytest.approx(a.total_value)
    assert a.industries["pct"].sum() == pytest.approx(1.0)


def test_partial_holdings_not_rescaled(market, holdings, mixed_positions):
    a = analyze(mixed_positions, market, holdings)
    undecomposed = a.lines[(a.lines["source_code"] == "0091") & (a.lines["industry"] == UNDECOMPOSED_INDUSTRY)]
    assert undecomposed["value"].sum() == pytest.approx(5_000)  # 50,000 × 10%
    other = a.lines[(a.lines["source_code"] == "0092") & (a.lines["industry"] == OTHER_INDUSTRY)]
    assert other["value"].sum() == pytest.approx(1_000)  # 20,000 × 5%


def test_company_sources_breakdown(market, holdings, mixed_positions):
    a = analyze(mixed_positions, market, holdings)
    src = company_sources(a, "1111").set_index("source_code")
    assert src.loc["1111", "via"] == DIRECT
    assert src.loc["0091", "value"] == pytest.approx(20_000)
    assert src.loc["0092", "value"] == pytest.approx(2_000)


def test_pure_stock_has_no_indirect(market, holdings):
    pos = pd.DataFrame({"code": ["1111", "2222"], "shares": [100.0, 200.0], "avg_cost": [80.0, 40.0]})
    a = analyze(pos, market, holdings)
    assert a.mode == "純個股"
    assert (a.lines["via"] == DIRECT).all()
    assert a.companies["indirect_value"].sum() == 0
    assert a.total_pnl == pytest.approx(10_000 - 8_000 + 10_000 - 8_000)


def test_pure_etf_has_no_direct(market, holdings):
    pos = pd.DataFrame({"code": ["0091", "0092"], "shares": [500.0, 200.0], "avg_cost": [100.0, 100.0]})
    a = analyze(pos, market, holdings)
    assert a.mode == "純 ETF"
    assert a.companies["direct_value"].sum() == 0
    assert a.total_value == pytest.approx(70_000)  # ETF 市值只計一次


def test_etf_without_holdings_is_fully_undecomposed(market, holdings):
    pos = pd.DataFrame({"code": ["0093"], "shares": [100.0], "avg_cost": [100.0]})
    a = analyze(pos, market, holdings)
    assert a.companies.empty
    assert a.lines["industry"].tolist() == [UNDECOMPOSED_INDUSTRY]
    assert a.concentration["coverage"] == 0.0


def test_missing_cost_gives_no_total_pnl(market, holdings):
    pos = pd.DataFrame({"code": ["1111"], "shares": [100.0], "avg_cost": [float("nan")]})
    assert analyze(pos, market, holdings).total_pnl is None


def test_concentration_metrics(market, holdings):
    pos = pd.DataFrame({"code": ["1111", "2222"], "shares": [100.0, 200.0], "avg_cost": [1.0, 1.0]})
    c = analyze(pos, market, holdings).concentration
    assert c["hhi"] == pytest.approx(0.5)  # 各 50%
    assert c["effective_n"] == pytest.approx(2.0)
    assert c["coverage"] == pytest.approx(1.0)


def test_industry_scenario(market, holdings, mixed_positions):
    a = analyze(mixed_positions, market, holdings)
    s = scenario_industry(a, "半導體", 0.20)
    assert s["exposure_value"] == pytest.approx(52_000)
    assert s["loss"] == pytest.approx(10_400)


def test_etf_overlap(holdings):
    o = etf_overlap(holdings["0091"], holdings["0092"])
    assert o["overlap"] == pytest.approx(0.10 + 0.50)
    assert o["n_common"] == 2
