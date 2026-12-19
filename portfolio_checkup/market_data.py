"""上市（TWSE）與上櫃（TPEx）的收盤價、公司簡稱與產業別。"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_DIR = DATA_DIR / "cache"
SNAPSHOT_DIR = DATA_DIR / "snapshots"

TWSE_QUOTES = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
TWSE_COMPANIES = "https://openapi.twse.com.tw/v1/opendata/t187ap03_L"
TPEX_QUOTES = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"
TPEX_COMPANIES = "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O"

INDUSTRY_NAMES = {
    "01": "水泥工業", "02": "食品工業", "03": "塑膠工業", "04": "紡織纖維",
    "05": "電機機械", "06": "電器電纜", "08": "玻璃陶瓷", "09": "造紙工業",
    "10": "鋼鐵工業", "11": "橡膠工業", "12": "汽車工業", "14": "建材營造",
    "15": "航運業", "16": "觀光餐旅", "17": "金融保險", "18": "貿易百貨",
    "19": "綜合", "20": "其他", "21": "化學工業", "22": "生技醫療",
    "23": "油電燃氣", "24": "半導體", "25": "電腦及週邊設備", "26": "光電",
    "27": "通信網路", "28": "電子零組件", "29": "電子通路", "30": "資訊服務",
    "31": "其他電子", "32": "文化創意", "33": "農業科技", "34": "電子商務",
    "35": "綠能環保", "36": "數位雲端", "37": "運動休閒", "38": "居家生活",
    "91": "存託憑證",
}

SECURITY_COLUMNS = ["code", "name", "market", "is_etf", "close", "price_date", "industry"]


def roc_to_date(roc: str) -> dt.date | None:
    """'1151214' -> 2026-12-14"""
    roc = (roc or "").strip()
    if len(roc) < 7 or not roc.isdigit():
        return None
    return dt.date(int(roc[:-4]) + 1911, int(roc[-4:-2]), int(roc[-2:]))


def _to_float(value) -> float | None:
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return None


def _fetch_json(url: str, cache_name: str, timeout: int = 30) -> list[dict]:
    """同一天內重用快取，避免重複打 API。"""
    path = CACHE_DIR / dt.date.today().isoformat() / f"{cache_name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    data = resp.json()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def _industry_name(code: str | None) -> str | None:
    if not code:
        return None
    code = code.strip()
    return INDUSTRY_NAMES.get(code, f"未分類({code})")


def build_securities(twse_quotes, twse_companies, tpex_quotes, tpex_companies) -> pd.DataFrame:
    """把四份原始 API 資料整理成一張證券表。"""
    rows: dict[str, dict] = {}

    twse_ind = {r["公司代號"].strip(): r for r in twse_companies}
    for q in twse_quotes:
        code = q["Code"].strip()
        info = twse_ind.get(code)
        rows[code] = {
            "code": code,
            "name": (info["公司簡稱"].strip() if info else q["Name"].strip()),
            "market": "上市",
            "is_etf": code.startswith("00"),
            "close": _to_float(q.get("ClosingPrice")),
            "price_date": roc_to_date(q.get("Date", "")),
            "industry": _industry_name(info["產業別"]) if info else None,
        }

    tpex_ind = {r["SecuritiesCompanyCode"].strip(): r for r in tpex_companies}
    for q in tpex_quotes:
        code = q["SecuritiesCompanyCode"].strip()
        info = tpex_ind.get(code)
        # 上櫃行情包含權證、可轉債等，只保留上櫃公司與 ETF
        if info is None and not code.startswith("00"):
            continue
        rows[code] = {
            "code": code,
            "name": (info["CompanyAbbreviation"].strip() if info else q["CompanyName"].strip()),
            "market": "上櫃",
            "is_etf": code.startswith("00"),
            "close": _to_float(q.get("Close")),
            "price_date": roc_to_date(q.get("Date", "")),
            "industry": _industry_name(info["SecuritiesIndustryCode"]) if info else None,
        }

    # 已下市或當日無行情但仍在公司清單中的股票，保留產業資料
    for code, info in twse_ind.items():
        rows.setdefault(code, {
            "code": code, "name": info["公司簡稱"].strip(), "market": "上市", "is_etf": False,
            "close": None, "price_date": None, "industry": _industry_name(info["產業別"]),
        })
    for code, info in tpex_ind.items():
        rows.setdefault(code, {
            "code": code, "name": info["CompanyAbbreviation"].strip(), "market": "上櫃", "is_etf": False,
            "close": None, "price_date": None, "industry": _industry_name(info["SecuritiesIndustryCode"]),
        })

    df = pd.DataFrame(list(rows.values()), columns=SECURITY_COLUMNS)
    df.loc[df["is_etf"], "industry"] = "ETF"
    return df.set_index("code", drop=False).sort_index()


class MarketData:
    """證券查詢表：代號 -> 名稱、市場、收盤價、產業；名稱 -> 代號。"""

    def __init__(self, securities: pd.DataFrame, source: str):
        self.securities = securities
        self.source = source
        self._name_to_code = {n: c for c, n in zip(securities["code"], securities["name"])}

    @classmethod
    def load(cls, use_network: bool = True) -> "MarketData":
        if use_network:
            try:
                df = build_securities(
                    _fetch_json(TWSE_QUOTES, "twse_quotes"),
                    _fetch_json(TWSE_COMPANIES, "twse_companies"),
                    _fetch_json(TPEX_QUOTES, "tpex_quotes"),
                    _fetch_json(TPEX_COMPANIES, "tpex_companies"),
                )
                return cls(df, "證交所／櫃買中心 OpenAPI")
            except (requests.RequestException, ValueError, KeyError):
                pass
        return cls.from_snapshot()

    @classmethod
    def from_snapshot(cls, path: Path | None = None) -> "MarketData":
        path = path or SNAPSHOT_DIR / "securities.csv"
        df = pd.read_csv(path, dtype={"code": str})
        df["price_date"] = pd.to_datetime(df["price_date"]).dt.date
        df = df.astype({"is_etf": bool}).set_index("code", drop=False)
        df["industry"] = df["industry"].astype(object).where(df["industry"].notna(), None)
        return cls(df, f"本機快照（{path.name}）")

    def save_snapshot(self, path: Path | None = None) -> Path:
        path = path or SNAPSHOT_DIR / "securities.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.securities.to_csv(path, index=False)
        return path

    def has(self, code: str) -> bool:
        return code in self.securities.index

    def get(self, code: str) -> dict | None:
        if code not in self.securities.index:
            return None
        return self.securities.loc[code].to_dict()

    def digit_names(self) -> set[str]:
        """名稱中含有數字的證券（例如元大台灣50），供數字核對時排除。"""
        return {n for n in self.securities["name"].astype(str) if any(ch.isdigit() for ch in n)} | {"台灣50", "台灣 50"}

    def code_for_name(self, name: str) -> str | None:
        return self._name_to_code.get(name.strip())

    @property
    def price_date(self) -> dt.date | None:
        dates = self.securities["price_date"].dropna()
        return max(dates) if len(dates) else None
