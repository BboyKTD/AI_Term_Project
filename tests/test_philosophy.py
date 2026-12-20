"""投資理念對照：分類、主動比重與範例組合的對照結果。"""
import pandas as pd
import pytest

from portfolio_checkup.etf_holdings import from_raw
from portfolio_checkup.evaluation import build_context
from portfolio_checkup.exposure import analyze
from portfolio_checkup.philosophy import (FAIL, NA, PASS, PHILOSOPHIES, active_share, bucket_weights, classify,
                                          evaluate_philosophy, summarize)


@pytest.mark.parametrize("code, is_etf, kind, expected", [
    ("2330", False, None, "個股"),
    ("0050", True, "股票型/其他", "市值型 ETF"),
    ("00878", True, "股票型/其他", "高股息 ETF"),
    ("00631L", True, "槓桿", "槓桿／反向 ETF"),
    ("00999", True, "股票型/其他", "其他 ETF"),
])
def test_classify(code, is_etf, kind, expected):
    assert classify(code, is_etf, kind) == expected


def test_active_share_identical_and_disjoint(market, holdings):
    jia = holdings["0091"]
    a = analyze(pd.DataFrame({"code": ["0091"], "shares": [100.0], "avg_cost": [None]}), market, holdings)
    assert active_share(a, jia) == pytest.approx(0.0)  # 只持有基準本身
    only_c = from_raw("0099", pd.DataFrame({"name": ["C公司"], "weight": [1.0]}), market, None, "test")
    assert active_share(a, only_c) == pytest.approx(1.0)  # 完全不重疊
    assert active_share(a, None) is None


def test_no_bench_marks_not_judged(market, holdings, mixed_positions):
    a = analyze(mixed_positions, market, holdings)
    df = evaluate_philosophy("指數化投資", a, holdings, None)
    assert (df["結果"] == NA).sum() == 1
    assert "無法判斷" in summarize(df)


@pytest.fixture(scope="module")
def example():
    a, holdings, _, _, _, _ = build_context()
    return a, holdings


def test_example_portfolio(example):
    a, holdings = example
    w = bucket_weights(a)
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["個股"] == pytest.approx(0.778, abs=0.002)
    dividend = evaluate_philosophy("高股息存股", a, holdings, holdings["0050"]).set_index("條件")
    assert dividend.loc["高股息 ETF 兩兩重疊 ≤ 40%", "結果"] == FAIL
    assert "0056／00878" in dividend.loc["高股息 ETF 兩兩重疊 ≤ 40%", "你的組合"]
    assert dividend.loc["不持有槓桿／反向 ETF", "結果"] == PASS
    for name in PHILOSOPHIES:
        df = evaluate_philosophy(name, a, holdings, holdings["0050"])
        assert len(df) == 4 and set(df["結果"]) <= {PASS, FAIL, NA}


def test_unknown_philosophy(example):
    with pytest.raises(ValueError):
        evaluate_philosophy("不存在", *example, None)
