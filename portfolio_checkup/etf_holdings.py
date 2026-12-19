"""ETF 持股明細：取得、驗證與快取。

取得順序：使用者 CSV 覆蓋 → 當日快取 → MoneyDJ → 本機快照 → LLM 搜尋（選用）。
所有來源都經過同一套驗證；已列出的權重不會被放大成 100%。
"""
from __future__ import annotations

import datetime as dt
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

from .csv_io import read_csv_auto, restore_leading_zeros
from .market_data import CACHE_DIR, SNAPSHOT_DIR, MarketData

MONEYDJ_URL = "https://www.moneydj.com/ETF/X/Basic/Basic0007a.xdjhtm?etfid={code}.TW"
ETF_SNAPSHOT_DIR = SNAPSHOT_DIR / "etf_holdings"
WEIGHT_TOLERANCE = 0.005

ETF_SUFFIX_LABELS = {"A": "主動式", "B": "債券", "L": "槓桿", "R": "反向", "U": "期貨/商品", "K": "外幣計價"}


def etf_kind(code: str) -> str:
    return ETF_SUFFIX_LABELS.get(code[-1], "股票型/其他")


class HoldingsValidationError(ValueError):
    pass


@dataclass
class EtfHoldings:
    """stocks：可對應到台股代號的持股；others：已列出但非台股（債券、海外股、無法辨識）。
    權重皆為對基金淨資產的比例（0~1）。"""

    etf_code: str
    as_of: dt.date | None
    source: str
    stocks: pd.DataFrame  # code, name, weight
    others: pd.DataFrame  # name, weight
    notes: list[str] = field(default_factory=list)

    @property
    def stock_weight(self) -> float:
        return float(self.stocks["weight"].sum())

    @property
    def other_weight(self) -> float:
        return float(self.others["weight"].sum())

    @property
    def undecomposed_weight(self) -> float:
        return max(0.0, 1.0 - self.stock_weight - self.other_weight)

    def to_frame(self) -> pd.DataFrame:
        df = pd.concat([self.stocks.assign(kind="台股"), self.others.assign(code=None, kind="其他")],
                       ignore_index=True)
        return df.assign(etf_code=self.etf_code, as_of=self.as_of, source=self.source)[
            ["etf_code", "code", "name", "weight", "kind", "as_of", "source"]]


def from_raw(etf_code: str, raw: pd.DataFrame, market: MarketData,
             as_of: dt.date | None, source: str) -> EtfHoldings:
    """raw 需有 name、weight（0~1），code 可選。驗證後轉成 EtfHoldings。"""
    notes: list[str] = []
    df = raw.copy()
    if "code" not in df.columns:
        df["code"] = None
    df["name"] = df["name"].astype(str).str.strip()
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")

    bad = df["weight"].isna() | (df["weight"] < 0)
    if bad.any():
        notes.append(f"略過 {int(bad.sum())} 筆權重缺漏或為負的資料")
        df = df[~bad]

    total = df["weight"].sum()
    if total > 1 + WEIGHT_TOLERANCE:
        raise HoldingsValidationError(f"{etf_code} 權重合計 {total:.2%} 超過 100%，資料不可信")

    def resolve(row) -> str | None:
        code = str(row["code"]).strip() if pd.notna(row["code"]) and str(row["code"]).strip() else None
        if code and market.has(code):
            return code
        return market.code_for_name(row["name"])

    df["code"] = df.apply(resolve, axis=1) if len(df) else pd.Series(dtype=object)
    is_stock = df["code"].map(lambda c: isinstance(c, str) and not market.get(c)["is_etf"]).astype(bool)
    stocks = df[is_stock]
    stocks = (stocks.groupby("code", as_index=False)
              .agg(name=("name", "first"), weight=("weight", "sum")))
    stocks["name"] = stocks["code"].map(lambda c: market.get(c)["name"])
    others = df[~is_stock][["name", "weight"]].reset_index(drop=True)

    return EtfHoldings(etf_code, as_of, source, stocks[["code", "name", "weight"]].reset_index(drop=True),
                       others, notes)


def parse_moneydj(html: str) -> tuple[pd.DataFrame, dt.date | None]:
    dates = re.findall(r"資料日期：(\d{4}/\d{2}/\d{2})", html)
    as_of = dt.datetime.strptime(dates[0], "%Y/%m/%d").date() if dates else None
    try:
        tables = [t for t in pd.read_html(io.StringIO(html)) if "股票名稱" in t.columns]
    except ValueError:
        tables = []
    if not tables:
        return pd.DataFrame(columns=["name", "weight"]), as_of
    df = pd.concat(tables, ignore_index=True)
    return pd.DataFrame({"name": df["股票名稱"], "weight": pd.to_numeric(df["比例"], errors="coerce") / 100}), as_of


def fetch_moneydj(etf_code: str, timeout: int = 30) -> tuple[pd.DataFrame, dt.date | None]:
    resp = requests.get(MONEYDJ_URL.format(code=etf_code), timeout=timeout,
                        headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    # 網站未宣告編碼，requests 會誤判為 ISO-8859-1
    return parse_moneydj(resp.content.decode("utf-8", "ignore"))


_CSV_ALIASES = {
    "etf_code": ["etf_code", "etf", "ETF代號", "ETF"],
    "code": ["code", "代號", "股票代號", "證券代號"],
    "name": ["name", "名稱", "股票名稱", "證券名稱"],
    "weight": ["weight", "權重", "比例", "權重(%)", "比例(%)"],
    "as_of": ["as_of", "資料日期", "日期"],
}


def _rename_aliases(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for target, aliases in _CSV_ALIASES.items():
        for col in df.columns:
            if str(col).strip() in aliases:
                mapping[col] = target
                break
    return df.rename(columns=mapping)


def read_holdings_csv(file, market: MarketData, default_etf: str | None = None) -> dict[str, EtfHoldings]:
    """使用者上傳的持股 CSV。可含多檔 ETF（etf_code 欄）；權重合計 > 1.5 視為百分比。"""
    df = _rename_aliases(read_csv_auto(file, dtype=str))
    if "etf_code" not in df.columns:
        if not default_etf:
            raise HoldingsValidationError("CSV 缺少 ETF 代號欄位（etf_code / ETF代號）")
        df["etf_code"] = default_etf
    if "name" not in df.columns or "weight" not in df.columns:
        raise HoldingsValidationError("CSV 至少需要名稱（name）與權重（weight）欄位")

    df["etf_code"] = df["etf_code"].astype(str).str.strip().map(lambda c: restore_leading_zeros(c, market)[0])
    if "code" in df.columns:
        df["code"] = df["code"].map(lambda c: restore_leading_zeros(str(c).strip(), market)[0] if pd.notna(c) else None)
    result = {}
    for etf_code, g in df.groupby("etf_code"):
        g = g.copy()
        g["weight"] = pd.to_numeric(g["weight"].str.replace("%", ""), errors="coerce")
        if g["weight"].sum() > 1.5:
            g["weight"] = g["weight"] / 100
        as_of = None
        if "as_of" in g.columns and g["as_of"].notna().any():
            as_of = pd.to_datetime(g["as_of"].dropna().iloc[0]).date()
        result[etf_code.strip()] = from_raw(etf_code.strip(), g, market, as_of, "使用者上傳 CSV")
    return result


def _save_frame(holdings: EtfHoldings, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    holdings.to_frame().to_csv(path, index=False)


def _load_frame(path: Path, market: MarketData) -> EtfHoldings:
    df = pd.read_csv(path, dtype={"code": str, "etf_code": str})
    as_of = pd.to_datetime(df["as_of"].dropna().iloc[0]).date() if df["as_of"].notna().any() else None
    source = df["source"].iloc[0] if len(df) else "未知"
    etf_code = path.stem
    return from_raw(etf_code, df[["code", "name", "weight"]], market, as_of, source)


LlmFallback = Callable[[str, MarketData], "EtfHoldings | None"]


class HoldingsProvider:
    def __init__(self, market: MarketData, use_network: bool = True,
                 llm_fallback: LlmFallback | None = None):
        self.market = market
        self.use_network = use_network
        self.llm_fallback = llm_fallback
        self.overrides: dict[str, EtfHoldings] = {}
        self._memo: dict[str, EtfHoldings | None] = {}

    def add_overrides(self, holdings: dict[str, EtfHoldings]) -> None:
        self.overrides.update(holdings)
        for code in holdings:
            self._memo.pop(code, None)

    def get(self, etf_code: str) -> EtfHoldings | None:
        if etf_code in self.overrides:
            return self.overrides[etf_code]
        if etf_code not in self._memo:
            self._memo[etf_code] = self._resolve(etf_code)
        return self._memo[etf_code]

    def _resolve(self, etf_code: str) -> EtfHoldings | None:
        failures: list[str] = []
        cache_path = CACHE_DIR / dt.date.today().isoformat() / "etf_holdings" / f"{etf_code}.csv"
        if cache_path.exists():
            return _load_frame(cache_path, self.market)

        if self.use_network:
            try:
                raw, as_of = fetch_moneydj(etf_code)
                if len(raw):
                    h = from_raw(etf_code, raw, self.market, as_of, "MoneyDJ 持股明細")
                    _save_frame(h, cache_path)
                    return h
                failures.append("MoneyDJ 查無持股資料")
            except (requests.RequestException, HoldingsValidationError) as e:
                failures.append(f"MoneyDJ 取得失敗：{e}")

        snapshot = ETF_SNAPSHOT_DIR / f"{etf_code}.csv"
        if snapshot.exists():
            h = _load_frame(snapshot, self.market)
            h.source = f"{h.source}（本機快照）"
            h.notes += failures
            return h

        if self.llm_fallback is not None:
            try:
                h = self.llm_fallback(etf_code, self.market)
            except HoldingsValidationError as e:
                failures.append(f"LLM 搜尋結果未通過驗證：{e}")
                h = None
            if h is not None:
                h.notes += failures
                return h
        return None

    def save_snapshot(self, etf_code: str) -> Path | None:
        h = self.get(etf_code)
        if h is None:
            return None
        path = ETF_SNAPSHOT_DIR / f"{etf_code}.csv"
        _save_frame(h, path)
        return path
