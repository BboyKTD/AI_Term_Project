"""使用者持股輸入：解析、檢查並合併重複代號。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .csv_io import read_csv_auto, restore_leading_zeros
from .market_data import MarketData

_ALIASES = {
    "code": ["code", "代號", "股票代號", "證券代號", "商品代號"],
    "shares": ["shares", "股數", "持有股數"],
    "avg_cost": ["avg_cost", "cost", "平均成本", "平均買入成本", "成本"],
}


@dataclass
class Issue:
    level: str  # "error" 會排除該筆；"warning" 保留但提示
    code: str
    message: str


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for target, aliases in _ALIASES.items():
        for col in df.columns:
            if str(col).strip() in aliases:
                mapping[col] = target
                break
    return df.rename(columns=mapping)


def read_positions_csv(file) -> pd.DataFrame:
    return _normalize_columns(read_csv_auto(file, dtype=str))


def validate_positions(raw: pd.DataFrame, market: MarketData) -> tuple[pd.DataFrame, list[Issue]]:
    """回傳乾淨的持股（code, shares, avg_cost）與問題清單。"""
    issues: list[Issue] = []
    df = _normalize_columns(raw.copy())
    for col in ("code", "shares"):
        if col not in df.columns:
            return pd.DataFrame(columns=["code", "shares", "avg_cost"]), [
                Issue("error", "", f"缺少必要欄位：{col}")]
    if "avg_cost" not in df.columns:
        df["avg_cost"] = None

    rows = []
    for _, r in df.iterrows():
        code = str(r["code"]).strip().upper() if pd.notna(r["code"]) else ""
        if not code:
            continue
        code, fixed = restore_leading_zeros(code, market)
        if fixed:
            issues.append(Issue("warning", code, f"代號 {str(r['code']).strip()} 已視為 {code}（Excel 可能去掉了開頭的 0）"))
        if not market.has(code):
            issues.append(Issue("error", code, "查無此代號（僅支援台灣上市櫃股票與 ETF）"))
            continue
        shares = pd.to_numeric(str(r["shares"]).replace(",", ""), errors="coerce")
        if pd.isna(shares) or shares <= 0:
            issues.append(Issue("error", code, f"股數無效：{r['shares']}"))
            continue
        cost = pd.to_numeric(str(r["avg_cost"]).replace(",", ""), errors="coerce") \
            if pd.notna(r["avg_cost"]) else float("nan")
        if pd.isna(cost) or cost < 0:
            issues.append(Issue("warning", code, "未提供有效平均成本，無法計算損益"))
            cost = float("nan")
        if market.get(code)["close"] is None or pd.isna(market.get(code)["close"]):
            issues.append(Issue("error", code, "查無收盤價（可能停牌或當日無成交）"))
            continue
        rows.append({"code": code, "shares": float(shares), "avg_cost": float(cost)})

    clean = pd.DataFrame(rows, columns=["code", "shares", "avg_cost"])
    if clean["code"].duplicated().any():
        dup = sorted(clean.loc[clean["code"].duplicated(), "code"].unique())
        issues.append(Issue("warning", ",".join(dup), "重複代號已合併，成本以股數加權平均"))
        clean["cost_total"] = clean["shares"] * clean["avg_cost"]
        clean = clean.groupby("code", as_index=False).agg(
            shares=("shares", "sum"), cost_total=("cost_total", lambda s: s.sum(min_count=len(s))))
        clean["avg_cost"] = clean["cost_total"] / clean["shares"]
        clean = clean.drop(columns="cost_total")
    return clean.reset_index(drop=True), issues
