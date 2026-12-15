"""計算核心：市值損益、穿透曝險、集中度、ETF 重疊與情境試算。

分母一律為使用者組合總市值；ETF 市值只計入總值一次，拆解只用於重新分類曝險。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .etf_holdings import EtfHoldings, etf_kind
from .market_data import MarketData

DIRECT = "直接持有"
VIA_ETF = "ETF 間接持有"
OTHER_INDUSTRY = "非台股／其他"
UNDECOMPOSED_INDUSTRY = "未拆解部位"

LINE_COLUMNS = ["source_code", "source_name", "via", "target_code", "target_name",
                "industry", "weight_in_source", "value", "pct"]


@dataclass
class PortfolioAnalysis:
    mode: str
    total_value: float
    total_cost: float | None
    positions: pd.DataFrame
    lines: pd.DataFrame
    companies: pd.DataFrame
    industries: pd.DataFrame
    concentration: dict
    etf_status: pd.DataFrame
    price_date: object = None
    notes: list[str] = field(default_factory=list)

    @property
    def total_pnl(self) -> float | None:
        return None if self.total_cost is None else self.total_value - self.total_cost


def _value_positions(positions: pd.DataFrame, market: MarketData) -> pd.DataFrame:
    df = positions.copy()
    info = df["code"].map(market.get)
    df["name"] = info.map(lambda i: i["name"])
    df["is_etf"] = info.map(lambda i: bool(i["is_etf"]))
    df["type"] = df["is_etf"].map({True: "ETF", False: "個股"})
    df["etf_kind"] = [etf_kind(c) if e else None for c, e in zip(df["code"], df["is_etf"])]
    df["industry"] = info.map(lambda i: i["industry"])
    df["close"] = info.map(lambda i: float(i["close"]))
    df["price_date"] = info.map(lambda i: i["price_date"])
    df["market_value"] = df["shares"] * df["close"]
    df["cost_basis"] = df["shares"] * df["avg_cost"]
    df["unrealized_pnl"] = df["market_value"] - df["cost_basis"]
    df["pnl_pct"] = df["unrealized_pnl"] / df["cost_basis"]
    total = df["market_value"].sum()
    df["weight"] = df["market_value"] / total if total else 0.0
    return df


def _exposure_lines(valued: pd.DataFrame, holdings: dict[str, EtfHoldings | None],
                    market: MarketData) -> pd.DataFrame:
    lines = []
    for _, p in valued.iterrows():
        mv = p["market_value"]
        if not p["is_etf"]:
            lines.append((p["code"], p["name"], DIRECT, p["code"], p["name"], p["industry"], 1.0, mv))
            continue
        h = holdings.get(p["code"])
        if h is None:
            lines.append((p["code"], p["name"], VIA_ETF, None, f"{p['name']} 未拆解部位（無持股資料）",
                          UNDECOMPOSED_INDUSTRY, 1.0, mv))
            continue
        for _, s in h.stocks.iterrows():
            industry = market.get(s["code"])["industry"]
            lines.append((p["code"], p["name"], VIA_ETF, s["code"], s["name"], industry,
                          s["weight"], mv * s["weight"]))
        if h.other_weight > 0:
            lines.append((p["code"], p["name"], VIA_ETF, None, f"{p['name']} 非台股／其他持股",
                          OTHER_INDUSTRY, h.other_weight, mv * h.other_weight))
        if h.undecomposed_weight > 0:
            lines.append((p["code"], p["name"], VIA_ETF, None, f"{p['name']} 未拆解部位",
                          UNDECOMPOSED_INDUSTRY, h.undecomposed_weight, mv * h.undecomposed_weight))

    df = pd.DataFrame(lines, columns=LINE_COLUMNS[:-1])
    total = valued["market_value"].sum()
    df["pct"] = df["value"] / total if total else 0.0
    return df


def _company_table(lines: pd.DataFrame) -> pd.DataFrame:
    stocks = lines[lines["target_code"].notna()]
    if stocks.empty:
        return pd.DataFrame(columns=["code", "name", "industry", "direct_value", "indirect_value",
                                     "value", "pct", "n_sources", "sources"])
    g = stocks.groupby("target_code")
    out = pd.DataFrame({
        "name": g["target_name"].first(),
        "industry": g["industry"].first(),
        "direct_value": g.apply(lambda x: x.loc[x["via"] == DIRECT, "value"].sum(), include_groups=False),
        "indirect_value": g.apply(lambda x: x.loc[x["via"] == VIA_ETF, "value"].sum(), include_groups=False),
        "value": g["value"].sum(),
        "pct": g["pct"].sum(),
        "n_sources": g["source_code"].nunique(),
        "sources": g["source_name"].agg(lambda s: "、".join(dict.fromkeys(s))),
    })
    out.index.name = "code"
    return out.reset_index().sort_values("value", ascending=False, ignore_index=True)


def _industry_table(lines: pd.DataFrame) -> pd.DataFrame:
    g = lines.assign(industry=lines["industry"].fillna("未分類")).groupby("industry")
    out = pd.DataFrame({"value": g["value"].sum(), "pct": g["pct"].sum()})
    return out.reset_index().sort_values("value", ascending=False, ignore_index=True)


def _concentration(companies: pd.DataFrame, total_value: float) -> dict:
    """HHI 以已拆解到公司層級的曝險重新正規化計算，並同時回報涵蓋率。"""
    decomposed = companies["value"].sum()
    if decomposed <= 0:
        return {"coverage": 0.0, "n_companies": 0, "hhi": None, "effective_n": None,
                "top1_pct": 0.0, "top5_pct": 0.0, "top10_pct": 0.0}
    shares = companies["value"] / decomposed
    hhi = float((shares ** 2).sum())
    return {
        "coverage": float(decomposed / total_value),
        "n_companies": int(len(companies)),
        "hhi": hhi,
        "effective_n": 1 / hhi,
        "top1_pct": float(companies["pct"].iloc[:1].sum()),
        "top5_pct": float(companies["pct"].iloc[:5].sum()),
        "top10_pct": float(companies["pct"].iloc[:10].sum()),
    }


def _etf_status(valued: pd.DataFrame, holdings: dict[str, EtfHoldings | None]) -> pd.DataFrame:
    rows = []
    for _, p in valued[valued["is_etf"]].iterrows():
        h = holdings.get(p["code"])
        rows.append({
            "code": p["code"], "name": p["name"], "etf_kind": p["etf_kind"],
            "source": h.source if h else "無資料",
            "as_of": h.as_of if h else None,
            "stock_weight": h.stock_weight if h else 0.0,
            "other_weight": h.other_weight if h else 0.0,
            "undecomposed_weight": h.undecomposed_weight if h else 1.0,
            "n_holdings": len(h.stocks) if h else 0,
            "notes": "；".join(h.notes) if h else "",
        })
    return pd.DataFrame(rows, columns=["code", "name", "etf_kind", "source", "as_of", "stock_weight",
                                       "other_weight", "undecomposed_weight", "n_holdings", "notes"])


def analyze(positions: pd.DataFrame, market: MarketData,
            holdings: dict[str, EtfHoldings | None]) -> PortfolioAnalysis:
    valued = _value_positions(positions, market)
    total = float(valued["market_value"].sum())
    total_cost = None if valued["cost_basis"].isna().any() else float(valued["cost_basis"].sum())

    has_etf, has_stock = valued["is_etf"].any(), (~valued["is_etf"]).any()
    mode = "混合配置" if has_etf and has_stock else ("純 ETF" if has_etf else "純個股")

    lines = _exposure_lines(valued, holdings, market)
    companies = _company_table(lines)
    etf_status = _etf_status(valued, holdings)

    notes = []
    for _, s in etf_status.iterrows():
        if s["as_of"] and valued["price_date"].max() and s["as_of"] != valued["price_date"].max():
            notes.append(f"{s['name']} 持股資料日期 {s['as_of']} 與股價日期 {valued['price_date'].max()} 不同")
        if s["undecomposed_weight"] > 0.02:
            notes.append(f"{s['name']} 有 {s['undecomposed_weight']:.1%} 未拆解（現金、期貨或未公布部位）")

    return PortfolioAnalysis(
        mode=mode, total_value=total, total_cost=total_cost, positions=valued, lines=lines,
        companies=companies, industries=_industry_table(lines),
        concentration=_concentration(companies, total), etf_status=etf_status,
        price_date=valued["price_date"].max() if len(valued) else None, notes=notes,
    )


def company_sources(analysis: PortfolioAnalysis, code: str) -> pd.DataFrame:
    """某公司的曝險來源明細：直接持股與各檔 ETF 各貢獻多少。"""
    df = analysis.lines[analysis.lines["target_code"] == code]
    return df[["source_code", "source_name", "via", "weight_in_source", "value", "pct"]] \
        .sort_values("value", ascending=False, ignore_index=True)


def scenario_company(analysis: PortfolioAnalysis, code: str, drop: float) -> dict:
    """假設只有該公司下跌 drop（0.1 = 10%），其他資產與 ETF 折溢價不變。"""
    src = company_sources(analysis, code)
    by_source = src.assign(loss=src["value"] * drop)
    loss = float(by_source["loss"].sum())
    return {"target": code, "drop": drop, "exposure_value": float(src["value"].sum()),
            "loss": loss, "portfolio_impact": loss / analysis.total_value if analysis.total_value else 0.0,
            "by_source": by_source}


def scenario_industry(analysis: PortfolioAnalysis, industry: str, drop: float) -> dict:
    """假設整個產業下跌 drop；未拆解與非台股部位不計入。"""
    src = analysis.lines[(analysis.lines["industry"] == industry) & analysis.lines["target_code"].notna()]
    by_source = (src.groupby(["source_code", "source_name", "via"], as_index=False)["value"].sum()
                 .assign(loss=lambda d: d["value"] * drop)
                 .sort_values("loss", ascending=False, ignore_index=True))
    loss = float(by_source["loss"].sum())
    return {"target": industry, "drop": drop, "exposure_value": float(src["value"].sum()),
            "loss": loss, "portfolio_impact": loss / analysis.total_value if analysis.total_value else 0.0,
            "by_source": by_source}


def etf_overlap(a: EtfHoldings, b: EtfHoldings) -> dict:
    """重疊度 = Σ min(w_a, w_b)，只計算兩邊都可對應到台股代號的持股。"""
    merged = a.stocks.merge(b.stocks, on="code", suffixes=("_a", "_b"))
    merged["overlap"] = merged[["weight_a", "weight_b"]].min(axis=1)
    merged = merged.sort_values("overlap", ascending=False, ignore_index=True)
    return {"etf_a": a.etf_code, "etf_b": b.etf_code, "overlap": float(merged["overlap"].sum()),
            "n_common": int(len(merged)),
            "common": merged[["code", "name_a", "weight_a", "weight_b", "overlap"]].rename(columns={"name_a": "name"})}
