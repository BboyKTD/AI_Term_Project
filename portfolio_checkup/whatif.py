"""調整模擬：比較調整前後的集中度與曝險。只做試算，不提供買賣建議。"""
from __future__ import annotations

import math

import pandas as pd

from .exposure import PortfolioAnalysis
from .health import CAUTION, INFO, WARN


def apply_swap(table: pd.DataFrame, sell_code: str, sell_shares: float, buy_code: str, market) -> tuple[pd.DataFrame, str]:
    """賣出 sell_code 若干股，以收盤價換成等值的 buy_code（無條件捨去到整股）。table 欄位：code, shares。"""
    sell_code, buy_code = str(sell_code or "").strip().upper(), str(buy_code or "").strip().upper()
    df = table.copy()
    df["code"] = df["code"].astype(str).str.strip().str.upper()
    df["shares"] = pd.to_numeric(df["shares"], errors="coerce").fillna(0.0)
    if sell_code not in set(df["code"]):
        raise ValueError(f"調整表中沒有 {sell_code}")
    if not market.has(buy_code):
        raise ValueError(f"查無代號 {buy_code}")
    held = df.loc[df["code"] == sell_code, "shares"].sum()
    if not sell_shares or sell_shares <= 0 or sell_shares > held:
        raise ValueError(f"賣出股數需介於 1 與目前的 {held:,.0f} 股之間")
    sell_px, buy_px = market.get(sell_code)["close"], market.get(buy_code)["close"]
    if not buy_px or pd.isna(buy_px):
        raise ValueError(f"{buy_code} 沒有收盤價")
    amount = sell_shares * sell_px
    buy_shares = math.floor(amount / buy_px)
    df.loc[df["code"] == sell_code, "shares"] = held - sell_shares
    df = df[(df["code"] != sell_code) | (df["shares"] > 0)].drop_duplicates("code", keep="first")
    if buy_code in set(df["code"]):
        df.loc[df["code"] == buy_code, "shares"] += buy_shares
    else:
        df = pd.concat([df, pd.DataFrame([{"code": buy_code, "shares": float(buy_shares)}])], ignore_index=True)
    msg = (f"賣出 {sell_code} {sell_shares:,.0f} 股（約 {amount:,.0f} 元，收盤價 {sell_px:,.2f}），"
           f"換成 {buy_code} {buy_shares:,} 股（收盤價 {buy_px:,.2f}，餘額 {amount - buy_shares * buy_px:,.0f} 元未投入）")
    return df.reset_index(drop=True), msg


def compare_metrics(before: PortfolioAnalysis, after: PortfolioAnalysis,
                    flags_before: list[dict], flags_after: list[dict]) -> pd.DataFrame:
    def row(a: PortfolioAnalysis, flags):
        c = a.concentration
        top = a.companies.iloc[0] if len(a.companies) else None
        ind = a.industries.iloc[0] if len(a.industries) else None
        return {
            "總市值（元）": f"{a.total_value:,.0f}",
            "最大單一公司": f"{top['name']} {top['pct']:.2%}" if top is not None else "—",
            "最大產業": f"{ind['industry']} {ind['pct']:.2%}" if ind is not None else "—",
            "前五大公司合計": f"{c['top5_pct']:.2%}",
            "有效持股數": "—" if c["effective_n"] is None else f"{c['effective_n']:.2f}",
            "健檢警示／注意／提示": "／".join(str(sum(f["level"] == l for f in flags)) for l in (WARN, CAUTION, INFO)),
        }
    b, a = row(before, flags_before), row(after, flags_after)
    return pd.DataFrame({"指標": list(b), "調整前": list(b.values()), "調整後": list(a.values())})


def company_changes(before: PortfolioAnalysis, after: PortfolioAnalysis, top_n: int = 10) -> pd.DataFrame:
    """兩邊前 top_n 大公司的聯集，列出調整前後占組合比例與差異（百分點）。"""
    b = before.companies[["code", "name", "pct"]].rename(columns={"pct": "before"})
    a = after.companies[["code", "name", "pct"]].rename(columns={"pct": "after"})
    keep = set(b.head(top_n)["code"]) | set(a.head(top_n)["code"])
    df = b.merge(a, on="code", how="outer", suffixes=("", "_a"))
    df["name"] = df["name"].fillna(df["name_a"])
    df = df[df["code"].isin(keep)].fillna({"before": 0.0, "after": 0.0}).drop(columns="name_a")
    df["diff_pp"] = (df["after"] - df["before"]) * 100
    return df.sort_values("before", ascending=False).reset_index(drop=True)
