"""健檢警示：用明確、可說明的門檻標出集中與重疊風險。門檻是經驗值，不是投資建議。"""
from __future__ import annotations

from .etf_holdings import EtfHoldings
from .exposure import OTHER_INDUSTRY, UNDECOMPOSED_INDUSTRY, PortfolioAnalysis, etf_overlap

WARN, CAUTION, INFO = "警示", "注意", "提示"
LEVEL_ORDER = {WARN: 0, CAUTION: 1, INFO: 2}

THRESHOLDS = {
    "company": (0.10, 0.20),     # 注意、警示；10% 參考國內股票型基金投資單一公司上限（淨資產 10%）
    "industry": (0.30, 0.50),
    "effective_n": (10, 5),      # 低於即提示
    "overlap": (0.40, 0.70),
    "hidden": 0.01,              # 直接持有之外，透過 ETF 又多出的曝險占組合比例
    "undecomposed": 0.10,
}


def _flag(level, category, title, detail, rule):
    return {"level": level, "category": category, "title": title, "detail": detail, "rule": rule}


def evaluate(analysis: PortfolioAnalysis, holdings: dict[str, EtfHoldings | None],
             benchmark: dict | None = None) -> list[dict]:
    a, flags = analysis, []
    caution, warn = THRESHOLDS["company"]
    for _, r in a.companies[a.companies["pct"] >= caution].iterrows():
        level = WARN if r["pct"] >= warn else CAUTION
        flags.append(_flag(level, "單一公司集中", f"{r['name']}（{r['code']}）占組合 {r['pct']:.1%}",
                           f"合併直接與間接持有；來源：{r['sources']}。這家公司若下跌 10%，組合約損失 {r['pct'] * 10:.2f}%。",
                           f"≥{caution:.0%} 注意、≥{warn:.0%} 警示（國內股票型基金投資單一公司上限為淨資產 10%）"))

    bench_ind = {}
    if benchmark is not None:
        bench_ind = dict(zip(benchmark["industries"]["industry"], benchmark["industries"]["bench_pct"]))
    caution, warn = THRESHOLDS["industry"]
    for _, r in a.industries.iterrows():
        if r["industry"] in (OTHER_INDUSTRY, UNDECOMPOSED_INDUSTRY) or r["pct"] < caution:
            continue
        level = WARN if r["pct"] >= warn else CAUTION
        ref = ""
        if r["industry"] in bench_ind:
            b = bench_ind[r["industry"]]
            ref = f"作為參考，大盤（0050 權重）中{r['industry']}約占 {b:.1%}"
            ref += "，你的比重與大盤相近，這主要反映台股本身的產業結構。" if r["pct"] <= b + 0.05 else "。"
        flags.append(_flag(level, "單一產業集中", f"{r['industry']}占組合 {r['pct']:.1%}",
                           ref + "同產業公司常受相同景氣循環影響，跌幅容易同時發生。",
                           f"≥{caution:.0%} 注意、≥{warn:.0%} 警示"))

    eff = a.concentration.get("effective_n")
    caution, warn = THRESHOLDS["effective_n"]
    if eff is not None and eff < caution:
        flags.append(_flag(WARN if eff < warn else CAUTION, "分散程度", f"有效持股數只有 {eff:.1f} 家",
                           f"雖然實際持有 {a.concentration['n_companies']} 家公司，但權重集中，"
                           f"分散效果大約只等於平均持有 {eff:.1f} 家。",
                           f"有效持股數 = 1 / HHI；<{caution} 注意、<{warn} 警示"))

    etfs = [h for h in holdings.values() if h is not None]
    caution, warn = THRESHOLDS["overlap"]
    for i, x in enumerate(etfs):
        for y in etfs[i + 1:]:
            o = etf_overlap(x, y)["overlap"]
            if o >= caution:
                flags.append(_flag(WARN if o >= warn else CAUTION, "ETF 重疊",
                                   f"{x.etf_code} 與 {y.etf_code} 重疊 {o:.1%}",
                                   "兩檔 ETF 的持股高度相同，同時持有的分散效果有限。" if o >= warn
                                   else "兩檔 ETF 有相當比例的共同持股。",
                                   f"重疊度 = Σ min(兩檔權重)；≥{caution:.0%} 注意、≥{warn:.0%} 警示"))

    total = a.total_value
    hidden = a.companies[(a.companies["direct_value"] > 0) &
                         (a.companies["indirect_value"] / total >= THRESHOLDS["hidden"])]
    for _, r in hidden.head(3).iterrows():
        flags.append(_flag(INFO, "隱藏曝險", f"{r['name']}除了直接持有，還透過 ETF 間接持有",
                           f"直接持有占組合 {r['direct_value'] / total:.1%}，透過 ETF 再多 {r['indirect_value'] / total:.1%}，"
                           f"合計 {r['pct']:.1%}。",
                           f"間接部分 ≥{THRESHOLDS['hidden']:.0%} 時提示"))

    for _, p in a.positions.iterrows():
        if p.get("etf_kind") in ("槓桿", "反向"):
            flags.append(_flag(CAUTION, "槓桿／反向 ETF", f"持有{p['etf_kind']}型 ETF {p['name']}（{p['code']}）",
                               "這類 ETF 追蹤的是「每日」報酬倍數，長期持有的報酬可能明顯偏離指數倍數，波動也較大。",
                               "持有即提示"))

    undecomposed = a.industries.loc[a.industries["industry"] == UNDECOMPOSED_INDUSTRY, "pct"].sum()
    if undecomposed >= THRESHOLDS["undecomposed"]:
        flags.append(_flag(INFO, "資料限制", f"有 {undecomposed:.1%} 的部位無法拆解到公司",
                           "多為期貨、現金或未公布的持股，集中度只以已拆解部分計算，實際風險可能被低估。",
                           f"≥{THRESHOLDS['undecomposed']:.0%} 時提示"))

    return sorted(flags, key=lambda f: LEVEL_ORDER[f["level"]])
