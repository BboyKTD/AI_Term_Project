"""調整模擬（虛構市場：A 100 元、ETF甲 100 元）。"""
import pandas as pd
import pytest

from portfolio_checkup.exposure import analyze
from portfolio_checkup.health import evaluate
from portfolio_checkup.whatif import apply_swap, company_changes, compare_metrics, solve_target


def _table(rows):
    return pd.DataFrame(rows, columns=["code", "shares"])


def test_apply_swap_equal_value(market):
    new, msg = apply_swap(_table([["1111", 300], ["0091", 500]]), "1111", 100, "2222", market)
    # 賣 A 100 股 × 100 元 = 10,000 元 → B（50 元）200 股
    assert dict(zip(new["code"], new["shares"])) == {"1111": 200, "0091": 500, "2222": 200}
    assert "10,000" in msg and "200 股" in msg


def test_apply_swap_sell_all_and_add_to_existing(market):
    new, _ = apply_swap(_table([["1111", 300], ["0091", 500]]), "1111", 300, "0091", market)
    assert dict(zip(new["code"], new["shares"])) == {"0091": 800}


def test_apply_swap_rounds_down(market):
    new, msg = apply_swap(_table([["2222", 3]]), "2222", 3, "1111", market)  # 150 元只能買 1 股 A
    assert dict(zip(new["code"], new["shares"])) == {"1111": 1}
    assert "餘額 50 元" in msg


@pytest.mark.parametrize("sell, shares, buy, expected", [
    ("9999", 1, "1111", "調整表中沒有"),
    ("1111", 0, "2222", "賣出股數"),
    ("1111", 301, "2222", "賣出股數"),
    ("1111", 10, "XXXX", "查無代號"),
])
def test_apply_swap_errors(market, sell, shares, buy, expected):
    with pytest.raises(ValueError, match=expected):
        apply_swap(_table([["1111", 300]]), sell, shares, buy, market)


def test_compare_before_after(market, holdings, mixed_positions):
    before = analyze(mixed_positions, market, holdings)
    after_pos = pd.DataFrame({"code": ["1111", "0091", "0092", "3333"], "shares": [100.0, 500.0, 200.0, 1000.0],
                              "avg_cost": [90.0, 100.0, 110.0, None]})
    after = analyze(after_pos, market, holdings)
    m = compare_metrics(before, after, evaluate(before, holdings), evaluate(after, holdings)).set_index("指標")
    assert m.loc["總市值（元）", "調整前"] == "100,000" and m.loc["總市值（元）", "調整後"] == "100,000"
    ch = company_changes(before, after).set_index("code")
    # A：52% → 32%；C：0% → 20%
    assert ch.loc["1111", "diff_pp"] == pytest.approx(-20)
    assert ch.loc["3333", "before"] == 0 and ch.loc["3333", "after"] == pytest.approx(0.20)


def _pct_of(code, market, holdings):
    def f(t):
        pos = t.assign(avg_cost=None)
        comp = analyze(pos, market, holdings).companies
        row = comp[comp["code"] == code]
        return float(row["pct"].iloc[0]) if len(row) else 0.0
    return f


def _mixed_table(mixed_positions):
    return mixed_positions[["code", "shares"]]


def test_solve_target_minimal_shares(market, holdings, mixed_positions):
    # A 目前 52%；每賣 1 股 A（100 元）換成 B，A 少 0.1 個百分點 → 降到 40% 需 120 股
    f = _pct_of("1111", market, holdings)
    r = solve_target(_mixed_table(mixed_positions), "1111", 0.40, "2222", market, f)
    assert r["status"] == "ok" and r["shares"] == 120
    assert r["result"] <= 0.40
    less, _ = apply_swap(_mixed_table(mixed_positions), "1111", 119, "2222", market)
    assert f(less) > 0.40  # 少賣 1 股就達不到，證明是最少股數


def test_solve_target_counts_etf_buyback(market, holdings, mixed_positions):
    # 換成 ETF甲（持有 A 40%）每股只降 0.06 個百分點 → 需 200 股，而不是 120 股
    r = solve_target(_mixed_table(mixed_positions), "1111", 0.40, "0091", market, _pct_of("1111", market, holdings))
    assert r["status"] == "ok" and r["shares"] == 200


def test_solve_target_infeasible_and_already(market, holdings, mixed_positions):
    f = _pct_of("1111", market, holdings)
    r = solve_target(_mixed_table(mixed_positions), "1111", 0.20, "0091", market, f)
    assert r["status"] == "infeasible" and r["shares"] == 300 and r["result"] > 0.20
    r = solve_target(_mixed_table(mixed_positions), "1111", 0.90, "2222", market, f)
    assert r["status"] == "already" and r["shares"] == 0


@pytest.mark.parametrize("code, limit, buy, expected", [
    ("2222", 0.3, "3333", "沒有直接持有"),
    ("1111", 0, "2222", "目標上限"),
    ("1111", 0.3, "1111", "不能和賣出的相同"),
])
def test_solve_target_errors(market, holdings, mixed_positions, code, limit, buy, expected):
    with pytest.raises(ValueError, match=expected):
        solve_target(_mixed_table(mixed_positions), code, limit, buy, market, _pct_of("1111", market, holdings))
