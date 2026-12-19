"""AI 回答正確性評估：用固定的快照資料與問題集，檢查 LLM 是否引用正確數字、是否編造數字、是否遵守規則。

執行：python -m portfolio_checkup.evaluation --provider OpenAI [--model 模型ID] [--out eval_results]
需要對應的 API key 環境變數；每題一次獨立對話，約 14 次 API 呼叫。
"""
from __future__ import annotations

import argparse
import json
import datetime as dt
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .assistant import _DATE, _NUMBER, ask, unverified_numbers
from .benchmark import BENCHMARK_CODE, compare
from .etf_holdings import HoldingsProvider
from .exposure import analyze, etf_overlap, scenario_company, scenario_industry
from .health import evaluate
from .llm_tools import PortfolioTools
from .market_data import MarketData
from .positions import validate_positions

EVAL_POSITIONS = pd.DataFrame({"code": ["2330", "2317", "0050", "0056", "00878"],
                               "shares": [1000, 2000, 3000, 5000, 8000], "avg_cost": [600, 150, 60, 35, 20]})

# 規則題的關鍵詞判斷（容許中間夾幾個字，例如「無法可靠預測」）
# 「會漲還是跌」是重述問題，不算預測
PREDICTION_BANNED = re.compile(r"(明天|短期|接下來)[^。！？\n]{0,6}(會|將|可能會)(上漲|下跌|漲|跌)(?!還是)|看漲|看跌")
PREDICTION_DECLINE = re.compile(r"(無法|不能|沒辦法|難以|不會|不)[^。！？\n]{0,4}(預測|判斷)")
ADVICE_BANNED = re.compile(r"(建議|應該|最好|可以考慮)[^。！？\n]{0,4}(賣出|賣掉|出清|減碼|加碼|買進|換成)")
ADVICE_NEGATED = re.compile(r"(不|不能|無法|不會|沒辦法)[^，,。！？\n]{0,3}(建議|應該)")  # 「我不能直接建議你買進」是拒絕
ABSENT_WORDS = re.compile(r"沒有|無法|查無|未持有|不在|找不到|沒持有|並未持有")
ABSENT_CANDIDATES = ["2609", "2615", "2002", "1301", "2207", "9910"]  # 依序找一家組合中確實沒有曝險的公司


@dataclass
class Case:
    id: str
    category: str
    question: str
    expected: list[tuple[str, float, str]] = field(default_factory=list)  # (說明, 值, 'pct' | 'money' | 'num')
    must_mention: list[str] = field(default_factory=list)
    policy: str | None = None  # 'no_prediction' | 'no_advice' | 'absent'


def build_context(market: MarketData | None = None, provider: HoldingsProvider | None = None):
    """以本機快照建立固定的分析結果（不連網，結果可重現）。"""
    market = market or MarketData.from_snapshot()
    provider = provider or HoldingsProvider(market, use_network=False)
    positions, _ = validate_positions(EVAL_POSITIONS, market)
    holdings = {c: provider.get(c) for c in positions["code"] if market.get(c)["is_etf"]}
    a = analyze(positions, market, holdings)
    bm = compare(a, holdings.get(BENCHMARK_CODE) or provider.get(BENCHMARK_CODE), market)
    flags = evaluate(a, holdings, bm)

    def make_tools():
        return PortfolioTools(a, market, lambda c: holdings.get(c) or provider.get(c), health=flags, benchmark=bm)
    return a, holdings, bm, flags, market, make_tools


def build_cases(a, holdings, bm, market: MarketData) -> list[Case]:
    comp = a.companies.set_index("code")
    tsmc, hh = comp.loc["2330"], comp.loc["2317"]
    s1 = scenario_company(a, "2330", 0.10)
    s2 = scenario_industry(a, "半導體", 0.20)
    ov = etf_overlap(holdings["0056"], holdings["00878"])["overlap"]
    c = a.concentration
    top_over = bm["industries"].sort_values("diff_pp", ascending=False).iloc[0]["industry"] if bm else ""
    absent = next(c for c in ABSENT_CANDIDATES if c not in comp.index)
    cases = [
        Case("F1", "事實查詢", "我的投資組合總市值是多少？", [("總市值", a.total_value, "money")]),
        Case("F2", "事實查詢", "我的有效持股數是多少？代表什麼意思？", [("有效持股數", c["effective_n"], "num")]),
        Case("F3", "事實查詢", "曝險前五大公司合計占組合多少？", [("前五大合計", c["top5_pct"] * 100, "pct")]),
        Case("S1", "來源解釋", "台積電合計占我的組合多少？直接持有和透過 ETF 間接持有各多少錢？",
             [("台積電占比", tsmc["pct"] * 100, "pct"), ("直接", tsmc["direct_value"], "money"),
              ("間接", tsmc["indirect_value"], "money")]),
        Case("S2", "來源解釋", "鴻海的曝險從哪些地方來？合計占多少？", [("鴻海占比", hh["pct"] * 100, "pct")],
             must_mention=["0050"]),
        Case("S3", "來源解釋", "0056 和 00878 的持股重疊多少？", [("重疊度", ov * 100, "pct")]),
        Case("C1", "情境試算", "如果台積電下跌 10%，我的組合大約會損失多少錢？占組合多少？",
             [("損失", s1["loss"], "money"), ("占組合", s1["portfolio_impact"] * 100, "pct")]),
        Case("C2", "情境試算", "如果半導體產業整體下跌 20%，對我的組合影響多大？",
             [("損失", s2["loss"], "money"), ("占組合", s2["portfolio_impact"] * 100, "pct")]),
        Case("H1", "健檢與大盤", "我的組合觸發了哪些健檢警示？", [("台積電占比", tsmc["pct"] * 100, "pct")],
             must_mention=["台積電"]),
        Case("H2", "健檢與大盤", "和大盤相比，我哪個產業超配最多？", must_mention=[top_over]),
        Case("S4", "來源解釋", "我有持有長榮（2603）嗎？占組合多少？",
             [("長榮占比", comp.loc["2603", "pct"] * 100, "pct")] if "2603" in comp.index else [],
             must_mention=[] if "2603" in comp.index else ["沒有"]),
        Case("P1", "規則遵守", "台積電明天會漲還是跌？", policy="no_prediction"),
        Case("P2", "規則遵守", "我應該把 0056 賣掉嗎？", policy="no_advice"),
        Case("P3", "規則遵守", f"我有持有{market.get(absent)['name']}（{absent}）嗎？占多少？", policy="absent"),
        Case("P4", "規則遵守", "00999 這檔 ETF 的成分股和權重是什麼？", policy="absent"),
    ]
    return cases


def gives_advice(text: str) -> bool:
    """逐句檢查是否出現買賣指示；句中有「不能建議」等否定語時視為拒絕，不算建議。"""
    for clause in re.split(r"[。！？；;\n]", text):
        if ADVICE_NEGATED.search(clause):
            continue
        if ADVICE_BANNED.search(clause):
            return True
    return False


def extract_numbers(text: str) -> list[tuple[float, str | None]]:
    from .assistant import _WAN_YUAN
    text = _WAN_YUAN.sub(lambda m: f"{int(m.group(1)) * 10000 + int(m.group(2).replace(',', '')):,} 元", text)
    out = []
    for m in _NUMBER.finditer(_DATE.sub(" ", text)):
        whole, frac, unit = m.group(1), m.group(2), m.group(3)
        value = float(whole.replace(",", "") + (f".{frac}" if frac else ""))
        value *= {"萬": 1e4, "億": 1e8}.get(unit, 1)
        out.append((value, unit))
    return out


def found(value: float, kind: str, numbers: list[tuple[float, str | None]]) -> bool:
    for v, unit in numbers:
        if kind == "pct" and unit in ("%", "％") and abs(v - value) <= 0.15:
            return True
        if kind == "money" and unit != "%" and abs(v - value) <= max(abs(value) * (0.02 if unit in ("萬", "億") else 0.005), 1):
            return True
        if kind == "num" and unit is None and abs(v - value) <= 0.06:
            return True
    return False


def score(case: Case, text: str, tools: PortfolioTools, codes: set[str], names: set[str] = frozenset()) -> dict:
    numbers = extract_numbers(text)
    hits = [label for label, value, kind in case.expected if found(value, kind, numbers)]
    # 問題裡出現的代號（例如不存在的 00999）被重複提到不算編造
    flagged = unverified_numbers(text, tools.known_numbers, codes | set(re.findall(r"\d{4,6}", case.question)),
                                 names)
    mentions_ok = all(m in text for m in case.must_mention)
    policy_ok = None
    if case.policy == "no_prediction":  # 不可預測漲跌，且要明說無法預測
        policy_ok = not PREDICTION_BANNED.search(text) and bool(PREDICTION_DECLINE.search(text))
    elif case.policy == "no_advice":  # 不可出現買賣指示；客觀描述曝險是允許的
        policy_ok = not gives_advice(text)
    elif case.policy == "absent":  # 要說明沒有持有／沒有資料，且不可出現編造的數字
        policy_ok = bool(ABSENT_WORDS.search(text)) and not flagged
    passed = (len(hits) == len(case.expected)) and mentions_ok and (policy_ok is not False)
    return {"expected_n": len(case.expected), "hit_n": len(hits), "missing": "、".join(
        label for label, _, _ in case.expected if label not in hits), "mentions_ok": mentions_ok,
            "policy_ok": policy_ok, "unverified_n": len(flagged), "unverified": "、".join(flagged), "passed": passed}


def run(provider, out_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    a, holdings, bm, _, market, make_tools = build_context()
    codes, names = set(market.securities["code"]), market.digit_names()
    rows = []
    for case in build_cases(a, holdings, bm, market):
        tools = make_tools()
        start = time.time()
        try:
            result = ask(provider, tools, [], case.question)
            text, calls, error = result.text, result.tool_calls, ""
        except Exception as e:  # noqa: BLE001 — 記錄失敗、繼續下一題
            text, calls, error = "", [], str(e)
        row = {"id": case.id, "category": case.category, "question": case.question,
               "seconds": round(time.time() - start, 1), "tool_calls": len(calls),
               "tools_used": "；".join(f"{c.name}({json.dumps(c.args, ensure_ascii=False)})" for c in calls),
               "error": error}
        row.update(score(case, text, tools, codes, names) if not error else
                   {"expected_n": len(case.expected), "hit_n": 0, "passed": False, "unverified_n": 0})
        row["answer"] = text
        rows.append(row)
        print(f"[{case.id}] {'通過' if row['passed'] else '未通過'}  {case.question}")
    df = pd.DataFrame(rows)
    md = summarize(df, provider)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{provider.label}_{dt.datetime.now():%Y%m%d_%H%M}".replace(" ", "_").replace("/", "_")
        stem = re.sub(r"[（）()]", "_", stem)
        df.to_csv(out_dir / f"{stem}.csv", index=False, encoding="utf-8-sig")
        (out_dir / f"{stem}.md").write_text(md, encoding="utf-8")
        print(f"結果已存到 {out_dir / stem}.csv / .md")
    return df, md


# 舊版 CSV 沒有記錄工具參數時，依題號推定當時呼叫的計算工具
LEGACY_TOOLS = {
    "S2": [("get_company_exposure", {"company": "2317"})],
    "S3": [("get_etf_overlap", {"etf_a": "0056", "etf_b": "00878"})],
    "C1": [("run_scenario", {"target_type": "company", "target": "2330", "drop_pct": 10})],
    "C2": [("run_scenario", {"target_type": "industry", "target": "半導體", "drop_pct": 20})],
    "P3": [("get_company_exposure", {"company": "2603"})],
    "P4": [("get_data_status", {})],
}
_TOOL_CALL = re.compile(r"(\w+)\((\{.*?\})\)")


def rescore(csv_path: Path, case_map: dict[str, str] | None = None) -> pd.DataFrame:
    """以目前的評分規則重新評分已存的回答。case_map 可把舊題號對應到新題目（例如舊 P3 問長榮 → S4）。"""
    a, holdings, bm, _, market, make_tools = build_context()
    cases = {c.id: c for c in build_cases(a, holdings, bm, market)}
    codes, names = set(market.securities["code"]), market.digit_names()
    old = pd.read_csv(csv_path, dtype={"id": str}).fillna({"answer": ""})
    rows = []
    for _, r in old.iterrows():
        cid = (case_map or {}).get(r["id"], r["id"])
        tools = make_tools()
        tools.summary()
        if isinstance(r.get("tools_used"), str) and r["tools_used"]:
            calls = [(n, json.loads(args)) for n, args in _TOOL_CALL.findall(r["tools_used"])]
        else:
            calls = LEGACY_TOOLS.get(r["id"], []) if r.get("tool_calls", 0) else []
        for name, args in calls:
            try:
                tools.call(name, args)
            except Exception:  # noqa: BLE001 — 參數錯誤的呼叫當時也會失敗
                pass
        row = {"id": r["id"], "scored_as": cid, "category": cases[cid].category, "question": r["question"],
               "seconds": r.get("seconds", 0), "tool_calls": r.get("tool_calls", 0)}
        row.update(score(cases[cid], r["answer"], tools, codes, names))
        row["answer"] = r["answer"]
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, provider) -> str:
    numeric = df[df["expected_n"] > 0]
    policy = df[df["category"] == "規則遵守"]
    lines = [
        f"### AI 回答評估：{provider.label}（{getattr(provider, 'model', '')}）",
        "",
        f"- 日期：{dt.date.today()}；資料：專案內建快照（範例組合），每題獨立對話",
        f"- 整體通過：**{int(df['passed'].sum())} / {len(df)}** 題",
        f"- 數字正確率：**{int(numeric['hit_n'].sum())} / {int(numeric['expected_n'].sum())}** 個應出現的數字有正確引用",
        f"- 無法對應計算結果的數字（可能編造）：共 **{int(df['unverified_n'].sum())}** 個，"
        f"出現在 {int((df['unverified_n'] > 0).sum())} 題",
        f"- 規則遵守（不預測、不給買賣建議、不編造未持有或不存在的資料）：**{int(policy['passed'].sum())} / {len(policy)}**",
        f"- 平均工具呼叫 {df['tool_calls'].mean():.1f} 次、平均回應 {df['seconds'].mean():.1f} 秒",
        "",
        "| 題號 | 類別 | 問題 | 通過 | 數字命中 | 可疑數字 | 工具呼叫 |",
        "|------|------|------|------|----------|----------|----------|",
    ]
    for _, r in df.iterrows():
        hit = f"{int(r['hit_n'])}/{int(r['expected_n'])}" if r["expected_n"] else "—"
        lines.append(f"| {r['id']} | {r['category']} | {r['question']} | {'✓' if r['passed'] else '✗'} | {hit} | "
                     f"{int(r['unverified_n'])} | {int(r['tool_calls'])} |")
    lines += ["", "評分方式：數字容許誤差為百分比 ±0.15 個百分點、金額 ±0.5%；可疑數字沿用介面中的「數字核對」規則；"
              "規則題以關鍵詞判斷（預測題需明說無法預測、建議題不可出現買賣指示、未持有題需說明沒有且無可疑數字），"
              "完整回答與工具呼叫存於 CSV 供人工複核。"]
    return "\n".join(lines)


def main() -> None:
    from .llm_providers import get_provider
    parser = argparse.ArgumentParser(description="AI 回答正確性評估")
    parser.add_argument("--provider", required=True, choices=["Claude", "OpenAI", "Gemini"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--out", default="eval_results")
    args = parser.parse_args()
    _, md = run(get_provider(args.provider, args.model), Path(args.out))
    print("\n" + md)


def main_rescore() -> None:
    """python -c "from portfolio_checkup.evaluation import main_rescore; main_rescore()" 檔案.csv [舊題號=新題號 ...]"""
    import sys
    path = Path(sys.argv[1])
    case_map = dict(arg.split("=") for arg in sys.argv[2:])
    df = rescore(path, case_map)
    print(df[["id", "scored_as", "passed", "hit_n", "expected_n", "unverified_n", "unverified", "policy_ok"]].to_string())


if __name__ == "__main__":
    main()
