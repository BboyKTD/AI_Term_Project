"""調整模擬（虛構市場：A 100 元、ETF甲 100 元）。"""
import pandas as pd
import pytest

from portfolio_checkup.exposure import analyze
from portfolio_checkup.health import evaluate
from portfolio_checkup.whatif import apply_swap, company_changes, compare_metrics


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
