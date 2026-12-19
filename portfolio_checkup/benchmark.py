"""與大盤比較：以 0050（台灣 50）成分股權重近似台股大盤，比較已拆解台股部位的產業與公司比重。"""
from __future__ import annotations

import pandas as pd

from .etf_holdings import EtfHoldings
from .exposure import PortfolioAnalysis
from .market_data import MarketData

BENCHMARK_CODE = "0050"
BENCHMARK_LABEL = "台灣 50（0050 成分股權重）"


def compare(analysis: PortfolioAnalysis, bench: EtfHoldings | None, market: MarketData,
            top_companies: int = 10) -> dict | None:
    """比較基準都是「已拆解到公司層級的台股部位」，兩邊各自歸一化為 100%。差異單位為百分點。"""
    comp = analysis.companies
    if bench is None or bench.stocks.empty or comp.empty or comp["value"].sum() <= 0:
        return None
    port = comp.assign(port_pct=comp["value"] / comp["value"].sum())[["code", "name", "industry", "port_pct"]]
    b = bench.stocks.copy()
    b["bench_pct"] = b["weight"] / b["weight"].sum()
    b["industry"] = b["code"].map(lambda c: (market.get(c) or {}).get("industry") or "其他")

    industries = (port.groupby("industry")["port_pct"].sum().to_frame()
                  .join(b.groupby("industry")["bench_pct"].sum(), how="outer").fillna(0.0).reset_index())
    industries["diff_pp"] = (industries["port_pct"] - industries["bench_pct"]) * 100
    industries = industries.sort_values("diff_pp", key=abs, ascending=False).reset_index(drop=True)

    companies = port.merge(b[["code", "name", "bench_pct"]], on="code", how="outer", suffixes=("", "_b"))
    companies["name"] = companies["name"].fillna(companies["name_b"])
    companies = companies.drop(columns="name_b").fillna({"port_pct": 0.0, "bench_pct": 0.0})
    keep = set(port.nlargest(top_companies, "port_pct")["code"]) | set(b.nlargest(top_companies, "bench_pct")["code"])
    companies = companies[companies["code"].isin(keep)].copy()
    companies["diff_pp"] = (companies["port_pct"] - companies["bench_pct"]) * 100
    companies = companies.sort_values("diff_pp", key=abs, ascending=False).reset_index(drop=True)

    return {"label": BENCHMARK_LABEL, "as_of": bench.as_of, "industries": industries,
            "companies": companies[["code", "name", "port_pct", "bench_pct", "diff_pp"]],
            "basis": "以已拆解的台股部位計算（未拆解與非台股部位不列入），兩邊各自加總為 100%"}
