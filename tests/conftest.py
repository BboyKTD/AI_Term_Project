import datetime as dt

import pandas as pd
import pytest

from portfolio_checkup.etf_holdings import EtfHoldings, from_raw
from portfolio_checkup.market_data import SECURITY_COLUMNS, MarketData

D = dt.date(2026, 12, 14)


@pytest.fixture
def market() -> MarketData:
    rows = [
        ("1111", "A公司", "上市", False, 100.0, D, "半導體"),
        ("2222", "B公司", "上市", False, 50.0, D, "金融保險"),
        ("3333", "C公司", "上櫃", False, 20.0, D, "半導體"),
        ("0091", "ETF甲", "上市", True, 100.0, D, "ETF"),
        ("0092", "ETF乙", "上市", True, 100.0, D, "ETF"),
        ("0093", "ETF丙", "上市", True, 100.0, D, "ETF"),
    ]
    df = pd.DataFrame(rows, columns=SECURITY_COLUMNS).set_index("code", drop=False)
    return MarketData(df, "測試")


@pytest.fixture
def holdings(market) -> dict[str, EtfHoldings]:
    jia = from_raw("0091", pd.DataFrame({"name": ["A公司", "B公司"], "weight": [0.40, 0.50]}),
                   market, D, "測試")
    yi = from_raw("0092", pd.DataFrame({"name": ["A公司", "B公司", "Apple Inc"], "weight": [0.10, 0.85, 0.05]}),
                  market, D, "測試")
    return {"0091": jia, "0092": yi}


@pytest.fixture
def mixed_positions() -> pd.DataFrame:
    # 計畫書範例：A 股票 30,000、ETF 甲 50,000、ETF 乙 20,000
    return pd.DataFrame({"code": ["1111", "0091", "0092"], "shares": [300.0, 500.0, 200.0],
                         "avg_cost": [90.0, 100.0, 110.0]})
