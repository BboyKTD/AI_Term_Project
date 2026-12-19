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


# ---------- 使用者 CSV：編碼與 Excel 去掉開頭 0 ----------

def test_read_positions_csv_big5_and_utf8(tmp_path):
    from portfolio_checkup.positions import read_positions_csv
    text = "代號,股數,平均成本\n1111,1000,90\n"
    for enc in ("cp950", "utf-8-sig", "utf-8"):
        path = tmp_path / f"p_{enc}.csv"
        path.write_bytes(text.encode(enc))
        df = read_positions_csv(path)
        assert list(df.columns) == ["code", "shares", "avg_cost"] and df.loc[0, "code"] == "1111"


def test_restore_leading_zeros(market):
    from portfolio_checkup.csv_io import restore_leading_zeros
    from portfolio_checkup.positions import validate_positions
    assert restore_leading_zeros("91", market) == ("0091", True)
    assert restore_leading_zeros("1111", market) == ("1111", False)
    assert restore_leading_zeros("9", market) == ("9", False)  # 0009/00009/000009 都不存在
    raw = pd.DataFrame({"code": ["91"], "shares": ["1,000"], "avg_cost": ["100"]})
    clean, issues = validate_positions(raw, market)
    assert clean.loc[0, "code"] == "0091" and clean.loc[0, "shares"] == 1000
    assert any("開頭的 0" in i.message for i in issues)


def test_read_holdings_csv_big5_with_stripped_zeros(tmp_path, market):
    from portfolio_checkup.etf_holdings import read_holdings_csv
    path = tmp_path / "h.csv"
    path.write_bytes("ETF代號,股票代號,股票名稱,權重,資料日期\n93,1111,A公司,60,2026-12-18\n93,,B公司,30,2026-12-18\n"
                     .encode("cp950"))
    h = read_holdings_csv(path, market)["0093"]
    assert h.stock_weight == pytest.approx(0.90) and h.as_of.isoformat() == "2026-12-18"


def test_templates_are_valid():
    from pathlib import Path
    from portfolio_checkup.positions import read_positions_csv
    root = Path(__file__).resolve().parent.parent / "templates"
    assert (root / "positions_template.csv").read_bytes().startswith(b"\xef\xbb\xbf")  # Excel 需要 BOM 才不會亂碼
    assert list(read_positions_csv(root / "positions_template.csv").columns) == ["code", "shares", "avg_cost"]
