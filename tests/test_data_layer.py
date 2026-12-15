import datetime as dt
import io
from pathlib import Path

import pandas as pd
import pytest

from portfolio_checkup.etf_holdings import (
    HoldingsValidationError, etf_kind, from_raw, parse_moneydj, read_holdings_csv,
)
from portfolio_checkup.market_data import roc_to_date
from portfolio_checkup.positions import validate_positions

FIXTURES = Path(__file__).parent / "fixtures"


def test_roc_date():
    assert roc_to_date("1151214") == dt.date(2026, 12, 14)
    assert roc_to_date("") is None


def test_etf_kind():
    assert etf_kind("00679B") == "債券"
    assert etf_kind("00631L") == "槓桿"
    assert etf_kind("0050") == "股票型/其他"


def test_parse_moneydj_fixture():
    raw, as_of = parse_moneydj((FIXTURES / "moneydj_0050.html").read_text(encoding="utf-8"))
    assert as_of == dt.date(2026, 12, 4)
    assert len(raw) == 50
    assert raw["weight"].sum() == pytest.approx(0.9982, abs=1e-4)
    assert raw.iloc[0]["name"] == "台積電"


def test_from_raw_rejects_over_100(market):
    raw = pd.DataFrame({"name": ["A公司", "B公司"], "weight": [0.7, 0.4]})
    with pytest.raises(HoldingsValidationError):
        from_raw("0091", raw, market, None, "測試")


def test_from_raw_merges_and_classifies(market):
    raw = pd.DataFrame({"code": ["1111", None, None, "9999"],
                        "name": ["A公司", "A公司", "未知債券", "不存在"],
                        "weight": [0.2, 0.1, 0.3, 0.1]})
    h = from_raw("0091", raw, market, None, "測試")
    assert h.stocks.set_index("code").loc["1111", "weight"] == pytest.approx(0.3)
    assert h.other_weight == pytest.approx(0.4)
    assert h.undecomposed_weight == pytest.approx(0.3)


def test_holdings_csv_percent_and_aliases(market):
    csv = "ETF代號,股票名稱,權重\n0091,A公司,40\n0091,B公司,50\n"
    h = read_holdings_csv(io.StringIO(csv), market)["0091"]
    assert h.stock_weight == pytest.approx(0.9)


def test_validate_positions(market):
    raw = pd.DataFrame({"代號": ["1111", "1111", "9999", "2222", "3333"],
                        "股數": ["100", "300", "10", "-5", "1,000"],
                        "平均成本": ["90", "110", "1", "1", ""]})
    clean, issues = validate_positions(raw, market)
    rows = clean.set_index("code")
    assert rows.loc["1111", "shares"] == 400
    assert rows.loc["1111", "avg_cost"] == pytest.approx(105)
    assert rows.loc["3333", "shares"] == 1000
    assert pd.isna(rows.loc["3333", "avg_cost"])
    assert {i.code for i in issues if i.level == "error"} == {"9999", "2222"}
