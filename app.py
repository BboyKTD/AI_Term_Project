"""投資組合健檢助手 — Gradio 介面。執行：python app.py"""
from __future__ import annotations

import html
import os
from pathlib import Path

import gradio as gr
import pandas as pd

from portfolio_checkup import charts
from portfolio_checkup.benchmark import BENCHMARK_CODE, compare
from portfolio_checkup.health import CAUTION, INFO, WARN, evaluate
from portfolio_checkup.philosophy import (HIGH_DIVIDEND_ETFS, MARKET_CAP_ETFS, PHILOSOPHIES, evaluate_philosophy,
                                         summarize)
from portfolio_checkup.whatif import apply_swap, company_changes, compare_metrics, solve_target
from portfolio_checkup.assistant import (NEWS_HEADER, STALE_DAYS, ask, generate_report, make_llm_fallback,
                                         recent_news, refresh_holdings, stale_etfs, unverified_numbers)
from portfolio_checkup.etf_holdings import HoldingsProvider, HoldingsValidationError, read_holdings_csv
from portfolio_checkup.exposure import analyze, company_sources, etf_overlap, scenario_company, scenario_industry
from portfolio_checkup.llm_providers import PROVIDERS, SUGGESTED_MODELS, available_providers, get_provider
from portfolio_checkup.llm_tools import PortfolioTools
from portfolio_checkup.market_data import MarketData
from portfolio_checkup.positions import read_positions_csv, validate_positions

ROOT = Path(__file__).resolve().parent


def load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


load_dotenv()
MARKET = MarketData.load()

POSITION_HEADERS = ["代號", "股數", "平均成本"]
EXAMPLE_POSITIONS = pd.DataFrame(
    [["2330", 1000, 600], ["2317", 2000, 150], ["0050", 3000, 60], ["0056", 5000, 35], ["00878", 8000, 20]],
    columns=POSITION_HEADERS)


def money(x) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:,.0f} 元"


def pct(x) -> str:
    return "—" if x is None or pd.isna(x) else f"{x * 100:.2f}%"


# ---------- 畫面元素 ----------

CSS = """
.kpi-row {display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:12px;}
.kpi {background:#fff; border:1px solid rgba(11,11,11,.10); border-radius:8px; padding:12px 14px;}
.kpi .label {color:#666; font-size:13px;}
.kpi .value {color:#191919; font-size:22px; font-weight:600; margin-top:2px;}
.kpi .sub {color:#666; font-size:12px; margin-top:2px;}
.notes {color:#666; font-size:13px; margin:10px 0 0 0; padding-left:18px;}
.health-sum {font-size:15px; color:#191919; margin:4px 0 12px 0;}
.flag {background:#fff; border:1px solid rgba(11,11,11,.10); border-left-width:5px; border-radius:8px;
       padding:10px 14px; margin-bottom:10px;}
.flag.warn {border-left-color:#d03b3b;} .flag.caution {border-left-color:#e8a200;} .flag.info {border-left-color:#7a7a7a;}
.flag .head {color:#191919; font-weight:600;}
.flag .badge {display:inline-block; font-size:12px; font-weight:600; border-radius:4px; padding:1px 6px; margin-right:8px;
              color:#191919; background:#f2f2f2;}
.flag .cat {color:#666; font-size:12px; margin-left:6px; font-weight:400;}
.flag .detail {color:#333; font-size:14px; margin-top:4px;}
.flag .rule {color:#666; font-size:12px; margin-top:4px;}
"""

FORCE_LIGHT = """() => {
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); }
}"""


def kpi_html(a) -> str:
    c = a.concentration
    top = a.companies.iloc[0] if len(a.companies) else None
    pnl = a.total_pnl
    tiles = [
        ("組合總市值", money(a.total_value), f"股價日期 {a.price_date}"),
        ("未實現損益", money(pnl), "有缺漏成本時不計算" if pnl is None else
         (f"報酬率 {pnl / a.total_cost * 100:.2f}%" if a.total_cost else "")),
        ("配置類型", a.mode, f"{len(a.positions)} 檔商品"),
        ("最大單一公司曝險", pct(c["top1_pct"]), f"{top['name']}（直接＋間接）" if top is not None else "—"),
        ("有效持股數", "—" if c["effective_n"] is None else f"{c['effective_n']:.2f}",
         f"HHI {c['hhi']:.3f}" if c["hhi"] is not None else "無可拆解持股"),
        ("已拆解涵蓋率", pct(c["coverage"]), f"共 {c['n_companies']} 家公司"),
    ]
    body = "".join(f'<div class="kpi"><div class="label">{html.escape(l)}</div><div class="value">{html.escape(v)}'
                   f'</div><div class="sub">{html.escape(s)}</div></div>' for l, v, s in tiles)
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in a.notes)
    return f'<div class="kpi-row">{body}</div>' + (f'<ul class="notes">{notes}</ul>' if notes else "")


def positions_table(a) -> pd.DataFrame:
    p = a.positions
    return pd.DataFrame({
        "代號": p["code"], "名稱": p["name"],
        "類型": [t if t == "個股" else f"ETF（{k}）" for t, k in zip(p["type"], p["etf_kind"])],
        "股數": p["shares"].map(lambda x: f"{x:,.0f}"), "收盤價": p["close"].map(lambda x: f"{x:,.2f}"),
        "市值": p["market_value"].map(money), "占比": p["weight"].map(pct),
        "未實現損益": p["unrealized_pnl"].map(money), "報酬率": p["pnl_pct"].map(pct),
    })


def companies_table(a) -> pd.DataFrame:
    c = a.companies
    return pd.DataFrame({
        "代號": c["code"], "名稱": c["name"], "產業": c["industry"], "合併曝險": c["value"].map(money),
        "占組合": c["pct"].map(pct), "直接": c["direct_value"].map(money), "間接": c["indirect_value"].map(money),
        "來源": c["sources"],
    })


def industries_table(a) -> pd.DataFrame:
    i = a.industries
    return pd.DataFrame({"產業": i["industry"], "金額": i["value"].map(money), "占組合": i["pct"].map(pct)})


def etf_status_table(a) -> pd.DataFrame:
    s = a.etf_status
    return pd.DataFrame({
        "代號": s["code"], "名稱": s["name"], "類型": s["etf_kind"], "持股資料來源": s["source"],
        "資料日期": s["as_of"].astype(str), "持股數": s["n_holdings"], "台股持股": s["stock_weight"].map(pct),
        "非台股／其他": s["other_weight"].map(pct), "未拆解": s["undecomposed_weight"].map(pct), "備註": s["notes"],
    })


_FLAG_STYLE = {WARN: ("warn", "▲ 警示"), CAUTION: ("caution", "● 注意"), INFO: ("info", "ℹ 提示")}


def health_html(flags: list[dict]) -> str:
    counts = {lvl: sum(f["level"] == lvl for f in flags) for lvl in (WARN, CAUTION, INFO)}
    if not flags:
        return '<div class="health-sum">沒有觸發任何健檢門檻：目前沒有明顯的集中或重疊問題。</div>'
    summary = "、".join(f"{n} 項{lvl}" for lvl, n in counts.items() if n)
    cards = []
    for f in flags:
        cls, badge = _FLAG_STYLE[f["level"]]
        cards.append(f'<div class="flag {cls}"><div class="head"><span class="badge">{badge}</span>'
                     f'{html.escape(f["title"])}<span class="cat">{html.escape(f["category"])}</span></div>'
                     f'<div class="detail">{html.escape(f["detail"])}</div>'
                     f'<div class="rule">門檻：{html.escape(f["rule"])}</div></div>')
    return (f'<div class="health-sum">共觸發 {summary}。門檻是一般分散原則的經驗值，用來提醒，不是買賣建議。</div>'
            + "".join(cards))


def benchmark_outputs(bm):
    if bm is None:
        return "無法取得 0050 成分股資料，或組合中沒有可拆解的台股部位，因此無法比較。", None, None, None
    md = (f"**比較基準**：{bm['label']}，資料日期 {bm['as_of'] or '不明'}。{bm['basis']}。"
          "0050 只涵蓋市值前 50 大公司，是大盤的近似值；超配或低配本身沒有好壞，只是說明你的配置和大盤的差異。")
    ind = bm["industries"]
    ind_df = pd.DataFrame({"產業": ind["industry"], "你的組合": ind["port_pct"].map(pct), "大盤": ind["bench_pct"].map(pct),
                           "差異（百分點）": ind["diff_pp"].map(lambda x: f"{x:+.2f}")})
    c = bm["companies"]
    comp_df = pd.DataFrame({"代號": c["code"], "名稱": c["name"], "你的組合": c["port_pct"].map(pct),
                            "大盤": c["bench_pct"].map(pct), "差異（百分點）": c["diff_pp"].map(lambda x: f"{x:+.2f}")})
    return md, charts.benchmark_diverging(ind), ind_df, comp_df


def overlap_outputs(holdings: dict):
    etfs = [h for h in holdings.values() if h is not None]
    if len(etfs) < 2:
        return None, pd.DataFrame({"說明": ["持有兩檔以上且有持股資料的 ETF 時，才會計算重疊度"]})
    names = [h.etf_code for h in etfs]
    matrix = pd.DataFrame(index=names, columns=names, dtype=float)
    pairs = []
    for i, a in enumerate(etfs):
        for b in etfs[i + 1:]:
            o = etf_overlap(a, b)
            matrix.loc[a.etf_code, b.etf_code] = matrix.loc[b.etf_code, a.etf_code] = o["overlap"]
            top = "、".join(o["common"]["name"].head(3))
            pairs.append({"ETF A": a.etf_code, "ETF B": b.etf_code, "重疊度": pct(o["overlap"]),
                          "共同持股數": o["n_common"], "重疊最多的持股": top})
    table = pd.DataFrame(pairs).sort_values("重疊度", ascending=False, key=lambda s: s.str.rstrip("%").astype(float))
    return charts.overlap_heatmap(matrix), table


# ---------- 事件處理 ----------

def load_positions_file(file):
    if file is None:
        return gr.update()
    try:
        df = read_positions_csv(file)
    except (ValueError, UnicodeDecodeError) as e:
        gr.Warning(f"持股 CSV 讀取失敗：{e}")
        return gr.update()
    cols = [c for c in ("code", "shares", "avg_cost") if c in df.columns]
    return df[cols].rename(columns=dict(zip(("code", "shares", "avg_cost"), POSITION_HEADERS)))


def provider_status() -> str:
    ok = available_providers()
    return ("已設定 API key：" + "、".join(ok)) if ok else "尚未設定任何 LLM API key，AI 功能無法使用（其餘分析不受影響）"


def update_models(provider_name):
    models = SUGGESTED_MODELS[provider_name]
    return gr.update(choices=models, value=models[0])


def _provider(provider_name, model):
    return get_provider(provider_name, (model or "").strip() or None)


def run_analysis(table, etf_file, use_llm_search, provider_name, model):
    raw = pd.DataFrame(table, columns=POSITION_HEADERS).rename(
        columns=dict(zip(POSITION_HEADERS, ("code", "shares", "avg_cost"))))
    raw = raw[raw["code"].astype(str).str.strip().ne("") & raw["code"].notna()]
    positions, issues = validate_positions(raw, MARKET)
    messages = [f"- {'錯誤' if i.level == 'error' else '提醒'}：{i.code} {i.message}" for i in issues]

    fallback = None
    if use_llm_search:
        try:
            fallback = make_llm_fallback(_provider(provider_name, model))
        except RuntimeError as e:
            messages.append(f"- 提醒：無法啟用 LLM 搜尋備援（{e}）")
    provider = HoldingsProvider(MARKET, llm_fallback=fallback)
    if etf_file is not None:
        try:
            provider.add_overrides(read_holdings_csv(etf_file, MARKET))
        except (HoldingsValidationError, ValueError) as e:
            messages.append(f"- 錯誤：ETF 持股 CSV 無法使用（{e}）")

    if positions.empty:
        messages.append("- 沒有可分析的持股，請確認代號與股數")
        return ["\n".join(messages), "", None, None, None, None, gr.update(choices=[], value=None),
                None, None, None, None, None, "", gr.update(visible=False), "", "", None, None, None, None, None]

    holdings = {c: provider.get(c) for c in positions["code"] if MARKET.get(c)["is_etf"]}
    return _analysis_outputs(positions, holdings, provider, messages)


def _stale_outputs(holdings: dict):
    stale = stale_etfs(holdings)
    if not stale:
        md = f"所有 ETF 的成分股資料都在 {STALE_DAYS} 天內。" if any(holdings.values()) else ""
        return md, gr.update(visible=False)
    lines = "\n".join(f"- {s['code']} {MARKET.get(s['code'])['name']}："
                      f"{s['as_of'] or '日期不明'}，{s['reason']}" for s in stale)
    has_key = bool(available_providers())
    md = (f"**{len(stale)} 檔 ETF 的成分股資料偏舊**（超過 {STALE_DAYS} 天、沒有日期或來自本機快照）：\n{lines}\n\n"
          "可以用 AI 網路搜尋投信公告的較新資料。程式驗證通過、而且日期確實較新才會替換，否則保留原資料。"
          "每檔約一次搜尋費用。" + ("" if has_key else "\n\n（需要先設定 API key 才能使用）"))
    return md, gr.update(visible=True, interactive=has_key)


def _analysis_outputs(positions, holdings, provider, messages):
    a = analyze(positions, MARKET, holdings)
    bench = holdings.get(BENCHMARK_CODE) or provider.get(BENCHMARK_CODE)
    bm = compare(a, bench, MARKET)
    flags = evaluate(a, holdings, bm)
    tools = PortfolioTools(a, MARKET, lambda c: holdings[c] if c in holdings else provider.get(c),
                           health=flags, benchmark=bm)
    overlap_fig, overlap_df = overlap_outputs(holdings)
    company_choices = [f"{r['name']}（{r['code']}）" for _, r in a.companies.iterrows()]
    stale_md, refresh_btn = _stale_outputs(holdings)
    if stale_etfs(holdings):
        messages = messages + [f"- 提醒：有 ETF 成分股資料超過 {STALE_DAYS} 天，可到「資料狀態」分頁用 AI 搜尋更新"]
    state = {"analysis": a, "tools": tools, "positions": positions, "holdings": holdings, "provider": provider,
             "flags": flags, "bench": bench}
    status = "\n".join(messages) if messages else f"分析完成（資料來源：{MARKET.source}）"
    return [
        status, kpi_html(a),
        charts.allocation_bar(a), positions_table(a),
        charts.company_stacked(a), companies_table(a),
        gr.update(choices=company_choices, value=company_choices[0] if company_choices else None),
        charts.industry_bar(a), industries_table(a),
        overlap_fig, overlap_df,
        etf_status_table(a), stale_md, refresh_btn,
        health_html(flags), *benchmark_outputs(bm),
        positions[["code", "shares"]].rename(columns={"code": "代號", "shares": "股數"}),
        state,
    ]


def refresh_stale(state, provider_name, model):
    """對偏舊的 ETF 用 LLM 搜尋較新的成分股，驗證通過才替換，然後重新分析。"""
    n_outputs = 21
    if not state:
        return ["請先完成分析"] + [gr.update()] * (n_outputs - 1)
    try:
        llm = _provider(provider_name, model)
    except RuntimeError as e:
        return [f"- 錯誤：{e}"] + [gr.update()] * (n_outputs - 1)
    holdings = dict(state["holdings"])
    messages = []
    for s in stale_etfs(holdings):
        new, reason = refresh_holdings(llm, s["code"], holdings[s["code"]], MARKET)
        if new is not None:
            holdings[s["code"]] = new
        messages.append(f"- {s['code']} {MARKET.get(s['code'])['name']}：{reason}")
    if not messages:
        messages.append("- 沒有需要更新的 ETF")
    return _analysis_outputs(state["positions"], holdings, state["provider"], ["**成分股更新結果**"] + messages)


WHATIF_HEADERS = ["代號", "股數"]


def _whatif_frame(table) -> pd.DataFrame:
    df = pd.DataFrame(table, columns=WHATIF_HEADERS).rename(columns={"代號": "code", "股數": "shares"})
    return df[df["code"].notna() & df["code"].astype(str).str.strip().ne("")]


def whatif_swap(table, sell_code, sell_shares, buy_code):
    try:
        new, msg = apply_swap(_whatif_frame(table), sell_code, sell_shares, buy_code, MARKET)
    except ValueError as e:
        return gr.update(), f"無法換股：{e}"
    return new.rename(columns={"code": "代號", "shares": "股數"}), msg + "。已套用到下表，按「比較調整前後」查看結果。"


def _holdings_for(state, codes) -> dict:
    holdings = dict(state["holdings"])
    for c in codes:
        if MARKET.has(c) and MARKET.get(c)["is_etf"] and c not in holdings:
            holdings[c] = state["provider"].get(c)
    return holdings


def target_choices(state):
    if not state:
        return gr.update(choices=[], value=None)
    p = state["analysis"].positions
    p = p[~p["is_etf"]].sort_values("weight", ascending=False)
    choices = [f"{r['name']}（{r['code']}）" for _, r in p.iterrows()]
    return gr.update(choices=choices, value=choices[0] if choices else None)


def whatif_target(state, table, company_choice, max_pct, buy_code):
    """反推：至少賣多少股才能讓公司穿透後占比 ≤ 上限，結果套用到調整表。"""
    if not state or not company_choice:
        return gr.update(), "請先完成分析並選擇公司"
    code = _code_from_choice(company_choice)
    buy_code = str(buy_code or "").strip().upper()
    if not MARKET.has(buy_code):
        return gr.update(), f"無法試算：查無代號 {buy_code}"
    holdings = _holdings_for(state, [buy_code])

    def exposure_pct(t):
        positions, _ = validate_positions(t.assign(avg_cost=float("nan")), MARKET)
        comp = analyze(positions, MARKET, holdings).companies
        row = comp[comp["code"] == code]
        return float(row["pct"].iloc[0]) if len(row) else 0.0

    name = company_choice.rsplit("（", 1)[0]
    try:
        r = solve_target(_whatif_frame(table), code, (max_pct or 0) / 100, buy_code, MARKET, exposure_pct)
    except ValueError as e:
        return gr.update(), f"無法試算：{e}"
    out = r["table"].rename(columns={"code": "代號", "shares": "股數"})
    if r["status"] == "already":
        return gr.update(), f"{name}目前占 {pct(r['current'])}，已經不超過 {max_pct:g}%，不需要調整。"
    if r["status"] == "infeasible":
        buy_w = ""
        h = holdings.get(buy_code)
        if h is not None:
            w = h.stocks.loc[h.stocks["code"] == code, "weight"].sum()
            if w > 0:
                buy_w = f"{buy_code} 本身也持有{name}約 {pct(w)}，換過去會把一部分曝險買回來；"
        return out, (f"**達不到 {max_pct:g}%**：即使賣出全部 {r['shares']:,} 股換成 {buy_code}，{name}仍占 "
                     f"{pct(r['result'])}（目前 {pct(r['current'])}）。{buy_w}可以改換其他標的再試一次。"
                     "下表已套用「全部賣出」的情況，按「比較調整前後」可查看。")
    return out, (f"**試算結果**：至少需要{r['message']}，{name}穿透後占比從 {pct(r['current'])} 降到 "
                 f"{pct(r['result'])}（上限 {max_pct:g}%）。已套用到下表，按「比較調整前後」查看完整變化。\n\n"
                 "已把買進的 ETF 本身持有的部分、整股捨去的零頭都算進去。這是試算，不是買賣建議。")


PHILOSOPHY_NOTE = ("條件是本專案設定的簡化門檻，用來對照組合結構，不代表任何特定人士的觀點，也不是買賣建議。"
                   f"市值型 ETF：{'、'.join(MARKET_CAP_ETFS)}；高股息 ETF：{'、'.join(HIGH_DIVIDEND_ETFS)}；"
                   "清單外的 ETF 歸為「其他 ETF」。")


def philosophy_outputs(state, name):
    if not state or not name:
        return "請先完成分析", None
    df = evaluate_philosophy(name, state["analysis"], state["holdings"], state["bench"])
    md = f"**{name}**：{PHILOSOPHIES[name]}\n\n對照結果：**{summarize(df)}**\n\n<sub>{PHILOSOPHY_NOTE}</sub>"
    return md, df


def run_whatif(state, table):
    if not state:
        return "請先完成分析", None, None, None
    raw = _whatif_frame(table)
    costs = dict(zip(state["positions"]["code"], state["positions"]["avg_cost"]))
    raw["avg_cost"] = raw["code"].astype(str).str.strip().str.upper().map(costs)
    positions, issues = validate_positions(raw, MARKET)
    errors = [f"- {i.code} {i.message}" for i in issues if i.level == "error"]
    if positions.empty:
        return "\n".join(["調整後沒有可分析的持股"] + errors), None, None, None
    holdings = _holdings_for(state, positions["code"])
    before, after = state["analysis"], analyze(positions, MARKET, holdings)
    flags_after = evaluate(after, holdings, compare(after, state["bench"], MARKET))
    changes = company_changes(before, after)
    table_out = pd.DataFrame({"代號": changes["code"], "名稱": changes["name"], "調整前": changes["before"].map(pct),
                              "調整後": changes["after"].map(pct),
                              "變化（百分點）": changes["diff_pp"].map(lambda x: f"{x:+.2f}")})
    note = ("試算假設以最新收盤價成交，不計手續費、證交稅與價差；只比較配置結構，不代表報酬預測或買賣建議。"
            + ("\n\n以下代號已略過：\n" + "\n".join(errors) if errors else ""))
    return (note, compare_metrics(before, after, state["flags"], flags_after),
            charts.whatif_bars(changes), table_out)


def _code_from_choice(choice: str) -> str:
    return choice.rsplit("（", 1)[-1].rstrip("）")


def show_company_sources(state, choice):
    if not state or not choice:
        return None
    src = company_sources(state["analysis"], _code_from_choice(choice))
    return pd.DataFrame({"來源商品": src["source_name"] + "（" + src["source_code"] + "）", "方式": src["via"],
                         "在來源中的權重": src["weight_in_source"].map(pct), "曝險": src["value"].map(money),
                         "占組合": src["pct"].map(pct)})


def scenario_targets(state, target_type):
    if not state:
        return gr.update(choices=[], value=None)
    a = state["analysis"]
    if target_type == "單一公司":
        choices = [f"{r['name']}（{r['code']}）" for _, r in a.companies.iterrows()]
    else:
        choices = [i for i in a.industries["industry"] if i not in ("未拆解部位", "非台股／其他")]
    return gr.update(choices=choices, value=choices[0] if choices else None)


def run_scenario_ui(state, target_type, target, drop_pct):
    if not state or not target:
        return "請先完成分析並選擇目標", None
    a = state["analysis"]
    if target_type == "單一公司":
        s = scenario_company(a, _code_from_choice(target), drop_pct / 100)
    else:
        s = scenario_industry(a, target, drop_pct / 100)
    md = (f"**假設 {target} 下跌 {drop_pct:g}%**：受影響曝險 {money(s['exposure_value'])}，"
          f"估計組合損失 **{money(s['loss'])}**，約占組合 **{pct(s['portfolio_impact'])}**。\n\n"
          "假設只有目標下跌，其他資產與 ETF 折溢價不變；未拆解與非台股部位不計入。此為簡化估算，不是股價預測。")
    return md, charts.scenario_bar(s["by_source"])


def _render_ai(result, tools: PortfolioTools) -> str:
    text = result.text
    flagged = unverified_numbers(text, tools.known_numbers, set(MARKET.securities["code"]), MARKET.digit_names())
    if flagged:
        text += ("\n\n> **數字核對提醒**：以下數字無法對應到程式計算結果，請自行核對："
                 + "、".join(flagged))
    if result.tool_calls:
        calls = "\n".join(f"- `{c.name}` {c.args}" + ("（錯誤）" if c.is_error else "") for c in result.tool_calls)
        text += f"\n\n<details><summary>AI 查詢了 {len(result.tool_calls)} 次計算工具</summary>\n\n{calls}\n</details>"
    return text + f"\n\n<sub>由 {result.provider}（{result.model}）產生</sub>"


def ai_report(state, provider_name, model, include_news=False):
    if not state:
        return "請先完成分析"
    try:
        llm = _provider(provider_name, model)
        text = _render_ai(generate_report(llm, state["tools"]), state["tools"])
    except Exception as e:  # noqa: BLE001 — 外部 API 失敗時顯示原因即可
        return f"AI 產生失敗：{e}"
    if include_news:
        try:  # 近期動態放在數字核對之後，避免新聞裡的數字被誤判
            news = recent_news(llm, state["analysis"])
        except Exception as e:  # noqa: BLE001
            news = f"近期動態搜尋失敗：{e}"
        text += f"\n\n---\n\n{NEWS_HEADER}\n\n{news}\n\n<sub>以上內容來自網路搜尋，請以原始來源為準</sub>"
    return text


def ai_chat(message, history, state, provider_name, model):
    history = history or []
    if not message.strip():
        return "", history
    if not state:
        return "", history + [{"role": "user", "content": message},
                              {"role": "assistant", "content": "請先完成分析"}]
    prior = [{"role": m["role"], "content": m["content"] if isinstance(m["content"], str) else str(m["content"])}
             for m in history]
    try:
        result = ask(_provider(provider_name, model), state["tools"], prior, message)
        reply = _render_ai(result, state["tools"])
    except Exception as e:  # noqa: BLE001
        reply = f"AI 回答失敗：{e}"
    return "", history + [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]


# ---------- 版面 ----------

def create_app() -> gr.Blocks:
    providers = list(PROVIDERS)
    default_provider = (available_providers() or providers)[0]
    with gr.Blocks(title="投資組合健檢助手") as demo:
        state = gr.State(None)
        gr.Markdown("# 投資組合健檢助手\n依實際持股分析公司與產業曝險，支援純個股、純 ETF 或混合配置。"
                    "數字皆由程式計算，AI 只負責解釋。")

        with gr.Row():
            with gr.Column(scale=3):
                table = gr.Dataframe(value=EXAMPLE_POSITIONS, headers=POSITION_HEADERS,
                                     datatype=["str", "number", "number"], column_count=3, interactive=True,
                                     label="持股（代號、股數、平均成本；可直接編輯或新增列）")
                with gr.Accordion("匯入 CSV（持股清單、ETF 持股覆蓋）", open=False):
                    gr.Markdown(
                        "下載範本、用 Excel 填寫後上傳。UTF-8 與 Big5 編碼都可以；若 Excel 把 0050 存成 50，程式會自動補回。\n"
                        "- **持股範本**：每列一檔，欄位為代號、股數、平均成本（平均成本可留空，留空就不計算損益）。\n"
                        "- **ETF 持股覆蓋範本**（選用）：想用自己的成分股資料取代網路資料時使用。每列是一檔成分股，"
                        "權重填百分比，股票代號可留空（會用名稱對應）；範本中的 00999 是示意代號，請換成要覆蓋的 ETF。")
                    with gr.Row():
                        gr.DownloadButton("下載持股範本", value=str(ROOT / "templates" / "positions_template.csv"),
                                          size="sm")
                        gr.DownloadButton("下載 ETF 持股覆蓋範本",
                                          value=str(ROOT / "templates" / "etf_holdings_template.csv"), size="sm")
                    with gr.Row():
                        pos_file = gr.File(label="持股 CSV（欄位：代號, 股數, 平均成本）", file_types=[".csv"],
                                           type="filepath")
                        etf_file = gr.File(label="（選用）ETF 持股 CSV 覆蓋（欄位：ETF代號, 股票名稱, 權重）",
                                           file_types=[".csv"], type="filepath")
            with gr.Column(scale=2):
                with gr.Group():
                    provider_dd = gr.Dropdown(providers, value=default_provider, label="LLM 供應商")
                    model_dd = gr.Dropdown(SUGGESTED_MODELS[default_provider],
                                           value=SUGGESTED_MODELS[default_provider][0],
                                           allow_custom_value=True, label="模型（可自行輸入其他模型 ID）")
                    use_search = gr.Checkbox(value=False, label="ETF 持股取得不到時，用 LLM 網路搜尋補足（會產生 API 費用）")
                    gr.Markdown(provider_status())
                run_btn = gr.Button("開始分析", variant="primary")
                status = gr.Markdown()

        kpis = gr.HTML()

        with gr.Tabs():
            with gr.Tab("健檢結果"):
                health_out = gr.HTML("<p>按下「開始分析」後，這裡會列出觸發的健檢警示。</p>")
            with gr.Tab("配置與損益"):
                alloc_plot = gr.Plot(show_label=False)
                pos_df = gr.Dataframe(label="持股明細", interactive=False, wrap=True)
            with gr.Tab("公司曝險"):
                company_plot = gr.Plot(show_label=False)
                with gr.Row():
                    company_dd = gr.Dropdown([], label="查看某公司的曝險來源")
                company_src_df = gr.Dataframe(label="曝險來源明細", interactive=False)
                companies_df = gr.Dataframe(label="全部公司曝險（穿透後）", interactive=False, wrap=True, max_height=420)
            with gr.Tab("產業曝險"):
                industry_plot = gr.Plot(show_label=False)
                industries_df = gr.Dataframe(label="產業曝險", interactive=False)
            with gr.Tab("與大盤比較"):
                bench_md = gr.Markdown()
                bench_plot = gr.Plot(show_label=False)
                with gr.Row():
                    bench_ind_df = gr.Dataframe(label="產業比重 vs 大盤", interactive=False)
                    bench_comp_df = gr.Dataframe(label="主要公司比重 vs 大盤", interactive=False)
            with gr.Tab("投資理念對照"):
                ph_radio = gr.Radio(list(PHILOSOPHIES), value=list(PHILOSOPHIES)[0], label="選擇投資理念")
                ph_md = gr.Markdown()
                ph_df = gr.Dataframe(interactive=False, wrap=True)
            with gr.Tab("ETF 重疊"):
                overlap_plot = gr.Plot(show_label=False)
                overlap_df = gr.Dataframe(label="兩兩重疊度", interactive=False, wrap=True)
            with gr.Tab("情境試算"):
                with gr.Row():
                    sc_type = gr.Radio(["單一公司", "整個產業"], value="單一公司", label="情境類型")
                    sc_target = gr.Dropdown([], label="目標")
                    sc_drop = gr.Slider(1, 50, value=10, step=1, label="假設跌幅（%）")
                sc_btn = gr.Button("試算")
                sc_md = gr.Markdown()
                sc_plot = gr.Plot(show_label=False)
            with gr.Tab("調整模擬"):
                gr.Markdown("修改下表的股數（或新增代號）模擬調整後的配置，再按「比較調整前後」。"
                            "也可以用「等值換股」：賣出某檔若干股，依收盤價自動換算可買進的股數。")
                with gr.Row():
                    sw_sell = gr.Textbox(label="賣出代號", placeholder="例如 2330", scale=1)
                    sw_shares = gr.Number(label="賣出股數", value=None, precision=0, scale=1)
                    sw_buy = gr.Textbox(label="換成代號", placeholder="例如 0050", scale=1)
                    sw_btn = gr.Button("等值換股（套用到下表）", scale=1)
                with gr.Accordion("目標反推：想把某家公司降到多少？", open=True):
                    gr.Markdown("設定上限，程式用實際分析反覆試算，找出至少要賣出多少股、換成指定標的才能達標。")
                    with gr.Row():
                        tg_company = gr.Dropdown([], label="直接持有的個股", scale=2)
                        tg_pct = gr.Number(label="穿透後占比上限（%）", value=50, scale=1)
                        tg_buy = gr.Textbox(label="換成代號", value="0050", scale=1)
                        tg_btn = gr.Button("反推（套用到下表）", scale=1)
                    tg_md = gr.Markdown()
                adj_table = gr.Dataframe(headers=WHATIF_HEADERS, datatype=["str", "number"], column_count=2,
                                         interactive=True, label="調整後持股（分析完成後會帶入目前持股）")
                wi_btn = gr.Button("比較調整前後", variant="primary")
                wi_md = gr.Markdown()
                wi_metrics = gr.Dataframe(label="主要指標", interactive=False)
                wi_plot = gr.Plot(show_label=False)
                wi_table = gr.Dataframe(label="主要公司曝險變化", interactive=False)
            with gr.Tab("資料狀態"):
                etf_status_df = gr.Dataframe(label="ETF 持股資料來源與拆解範圍", interactive=False, wrap=True)
                stale_md = gr.Markdown()
                refresh_btn = gr.Button("用 AI 搜尋較新的成分股（會產生 API 費用）", visible=False)
                gr.Markdown("股價與產業：證交所／櫃買中心 OpenAPI。ETF 持股：MoneyDJ 持股明細（每週更新，日期可能晚於股價），"
                            "取得不到時依序使用本機快照、LLM 搜尋。ETF 權重乘上市價為近似曝險，第一版不推估衍生工具。")
            with gr.Tab("AI 健檢與問答"):
                with gr.Row():
                    report_btn = gr.Button("產生 AI 健檢摘要", variant="primary", scale=2)
                    news_cb = gr.Checkbox(value=False, label="報告加入近期動態（網路搜尋，會產生費用、較慢）", scale=3)
                report_md = gr.Markdown()
                chatbot = gr.Chatbot(label="追問（例如：台積電的曝險從哪裡來？半導體跌 20% 會怎樣？）", height=420)
                with gr.Row():
                    question = gr.Textbox(placeholder="輸入問題後按 Enter", show_label=False, scale=5)
                    ask_btn = gr.Button("送出", scale=1)

        pos_file.change(load_positions_file, pos_file, table)
        provider_dd.change(update_models, provider_dd, model_dd)
        analysis_outputs = [status, kpis, alloc_plot, pos_df, company_plot, companies_df, company_dd,
                            industry_plot, industries_df, overlap_plot, overlap_df, etf_status_df,
                            stale_md, refresh_btn, health_out, bench_md, bench_plot, bench_ind_df,
                            bench_comp_df, adj_table, state]
        for trigger, fn, inputs in ((run_btn.click, run_analysis, [table, etf_file, use_search, provider_dd, model_dd]),
                                    (refresh_btn.click, refresh_stale, [state, provider_dd, model_dd])):
            trigger(fn, inputs, analysis_outputs).then(scenario_targets, [state, sc_type], sc_target).then(
                show_company_sources, [state, company_dd], company_src_df).then(
                target_choices, state, tg_company).then(philosophy_outputs, [state, ph_radio], [ph_md, ph_df])
        company_dd.change(show_company_sources, [state, company_dd], company_src_df)
        sc_type.change(scenario_targets, [state, sc_type], sc_target)
        sc_btn.click(run_scenario_ui, [state, sc_type, sc_target, sc_drop], [sc_md, sc_plot])
        sw_btn.click(whatif_swap, [adj_table, sw_sell, sw_shares, sw_buy], [adj_table, wi_md])
        tg_btn.click(whatif_target, [state, adj_table, tg_company, tg_pct, tg_buy], [adj_table, tg_md])
        ph_radio.change(philosophy_outputs, [state, ph_radio], [ph_md, ph_df])
        wi_btn.click(run_whatif, [state, adj_table], [wi_md, wi_metrics, wi_plot, wi_table])
        report_btn.click(ai_report, [state, provider_dd, model_dd, news_cb], report_md)
        for trigger in (question.submit, ask_btn.click):
            trigger(ai_chat, [question, chatbot, state, provider_dd, model_dd], [question, chatbot])
    return demo


if __name__ == "__main__":
    create_app().launch(css=CSS, js=FORCE_LIGHT, theme=gr.themes.Default(), share=bool(os.environ.get("GRADIO_SHARE")))
