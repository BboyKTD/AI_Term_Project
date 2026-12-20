"""投資理念對照：用幾種常見的投資理念檢查組合，列出符合與差距。

條件是本專案設定的簡化門檻，用來對照組合結構，不代表任何特定人士的觀點，也不是買賣建議。
ETF 類別以代號清單判斷（見 MARKET_CAP_ETFS／HIGH_DIVIDEND_ETFS），清單外的 ETF 歸為「其他 ETF」。
"""
from __future__ import annotations

from itertools import combinations

import pandas as pd

from .etf_holdings import EtfHoldings
from .exposure import PortfolioAnalysis, etf_overlap

MARKET_CAP_ETFS = {"0050": "元大台灣50", "006208": "富邦台50", "00692": "富邦公司治理",
                   "00850": "元大臺灣ESG永續", "00922": "國泰台灣領袖50", "00923": "群益台ESG低碳50",
                   "0051": "元大中型100", "006204": "永豐臺灣加權"}
HIGH_DIVIDEND_ETFS = {"0056": "元大高股息", "00878": "國泰永續高股息", "00919": "群益台灣精選高息",
                      "00929": "復華台灣科技優息", "00713": "元大台灣高息低波", "00940": "元大臺灣價值高息",
                      "00939": "統一台灣高息動能", "00934": "中信成長高股息", "00915": "凱基優選高股息30",
                      "00918": "大華優利高填息30", "00936": "台新永續高息中小", "00731": "復華富時高息低波"}

PASS, FAIL, NA = "✓ 符合", "✗ 未達", "— 無法判斷"


def classify(code: str, is_etf: bool, etf_kind: str | None) -> str:
    if not is_etf:
        return "個股"
    if etf_kind in ("槓桿", "反向"):
        return "槓桿／反向 ETF"
    if code in MARKET_CAP_ETFS:
        return "市值型 ETF"
    if code in HIGH_DIVIDEND_ETFS:
        return "高股息 ETF"
    return "其他 ETF"


def bucket_weights(a: PortfolioAnalysis) -> dict[str, float]:
    p = a.positions
    kinds = [classify(c, e, k) for c, e, k in zip(p["code"], p["is_etf"], p["etf_kind"])]
    return p.assign(kind=kinds).groupby("kind")["weight"].sum().to_dict()


def active_share(a: PortfolioAnalysis, bench: EtfHoldings | None) -> float | None:
    """主動比重：已拆解台股部位與 0050 權重的差異，0.5 × Σ|w組合 − w大盤|（兩邊各自歸一化）。"""
    comp = a.companies
    if bench is None or bench.stocks.empty or comp.empty or comp["value"].sum() <= 0:
        return None
    port = comp.groupby("code")["value"].sum()
    port = port / port.sum()
    b = bench.stocks.groupby("code")["weight"].sum()
    b = b / b.sum()
    both = pd.concat([port, b], axis=1).fillna(0.0)
    return float(0.5 * (both.iloc[:, 0] - both.iloc[:, 1]).abs().sum())


def max_pair_overlap(a: PortfolioAnalysis, holdings: dict, codes: set[str]) -> tuple[float, str] | None:
    held = [c for c in a.positions["code"] if c in codes and holdings.get(c) is not None]
    pairs = [(etf_overlap(holdings[x], holdings[y])["overlap"], f"{x}／{y}") for x, y in combinations(held, 2)]
    return max(pairs) if pairs else None


def _row(rule, actual, target, ok, gap=""):
    status = NA if ok is None else (PASS if ok else FAIL)
    return {"條件": rule, "你的組合": actual, "門檻": target, "結果": status, "差距說明": gap}


def _pct(x):
    return f"{x:.1%}"


def _company_rows(a: PortfolioAnalysis, limit: float) -> dict:
    top = a.companies.iloc[0] if len(a.companies) else None
    if top is None:
        return _row(f"單一公司穿透後 ≤ {limit:.0%}", "—", f"≤ {limit:.0%}", None)
    ok = top["pct"] <= limit
    return _row(f"單一公司穿透後 ≤ {limit:.0%}", f"{top['name']} {_pct(top['pct'])}", f"≤ {limit:.0%}", ok,
                "" if ok else f"{top['name']}超出 {(top['pct'] - limit) * 100:.1f} 個百分點，可用「調整模擬 → 目標反推」試算")


def evaluate_philosophy(name: str, a: PortfolioAnalysis, holdings: dict, bench: EtfHoldings | None) -> pd.DataFrame:
    w = bucket_weights(a)
    mcap, hdiv = w.get("市值型 ETF", 0.0), w.get("高股息 ETF", 0.0)
    stocks, lev = w.get("個股", 0.0), w.get("槓桿／反向 ETF", 0.0)
    rows = []
    if name == "指數化投資":
        rows.append(_row("市值型 ETF 占組合 ≥ 70%", _pct(mcap), "≥ 70%", mcap >= 0.70,
                         "" if mcap >= 0.70 else f"還差 {(0.70 - mcap) * 100:.1f} 個百分點"))
        rows.append(_row("個股直接持有合計 ≤ 20%", _pct(stocks), "≤ 20%", stocks <= 0.20,
                         "" if stocks <= 0.20 else f"超出 {(stocks - 0.20) * 100:.1f} 個百分點"))
        s = active_share(a, bench)
        rows.append(_row("與大盤（0050 權重）的主動比重 ≤ 20%", "—" if s is None else _pct(s), "≤ 20%",
                         None if s is None else s <= 0.20,
                         "主動比重＝0.5×Σ|組合權重−大盤權重|，越低越貼近大盤" if s is None or s > 0.20 else ""))
        rows.append(_row("不持有槓桿／反向 ETF", _pct(lev), "0%", lev == 0, "" if lev == 0 else "這類 ETF 不適合長期持有"))
    elif name == "高股息存股":
        rows.append(_row("高股息 ETF 占組合 ≥ 50%", _pct(hdiv), "≥ 50%", hdiv >= 0.50,
                         "" if hdiv >= 0.50 else f"還差 {(0.50 - hdiv) * 100:.1f} 個百分點"))
        rows.append(_company_rows(a, 0.10))
        ov = max_pair_overlap(a, holdings, set(HIGH_DIVIDEND_ETFS))
        rows.append(_row("高股息 ETF 兩兩重疊 ≤ 40%", "—" if ov is None else f"{ov[1]} {_pct(ov[0])}", "≤ 40%",
                         None if ov is None else ov[0] <= 0.40,
                         "持有兩檔以上高股息 ETF 才能判斷" if ov is None else
                         ("" if ov[0] <= 0.40 else "成分股高度重複，多買一檔的分散效果有限")))
        rows.append(_row("不持有槓桿／反向 ETF", _pct(lev), "0%", lev == 0, "" if lev == 0 else "這類 ETF 不適合長期持有"))
    elif name == "核心衛星":
        rows.append(_row("核心（市值型 ETF）≥ 60%", _pct(mcap), "≥ 60%", mcap >= 0.60,
                         "" if mcap >= 0.60 else f"還差 {(0.60 - mcap) * 100:.1f} 個百分點"))
        sat = 1 - mcap
        rows.append(_row("衛星（其餘部位）≤ 40%", _pct(sat), "≤ 40%", sat <= 0.40,
                         "" if sat <= 0.40 else f"超出 {(sat - 0.40) * 100:.1f} 個百分點"))
        p = a.positions[~a.positions["is_etf"]]
        top = p.loc[p["weight"].idxmax()] if len(p) else None
        rows.append(_row("單一衛星個股 ≤ 10%", "—" if top is None else f"{top['name']} {_pct(top['weight'])}",
                         "≤ 10%", True if top is None else top["weight"] <= 0.10,
                         "" if top is None or top["weight"] <= 0.10 else
                         f"{top['name']}直接持有超出 {(top['weight'] - 0.10) * 100:.1f} 個百分點"))
        rows.append(_company_rows(a, 0.20))
    else:
        raise ValueError(f"未知的理念：{name}")
    return pd.DataFrame(rows)


PHILOSOPHIES = {
    "指數化投資": "以低成本的市值型 ETF 為主，跟著整體市場走，不挑個股。",
    "高股息存股": "以高股息 ETF 為主，重視穩定配息與分散，避免單一公司過重。",
    "核心衛星": "大部分資金放在市值型 ETF 當核心，小部分放個股或主題 ETF 當衛星。",
}


def summarize(df: pd.DataFrame) -> str:
    judged = df[df["結果"] != NA]
    passed = int((judged["結果"] == PASS).sum())
    return f"{passed} / {len(judged)} 項符合" + ("" if len(judged) == len(df) else f"（{len(df) - len(judged)} 項無法判斷）")
