"""AI 健檢報告、追問、數字一致性檢查與 ETF 持股搜尋備援。"""
from __future__ import annotations

import datetime as dt
import json
import re

import pandas as pd

from .etf_holdings import EtfHoldings, HoldingsValidationError, from_raw
from .llm_providers import ChatResult, Provider
from .llm_tools import PortfolioTools
from .market_data import MarketData

SYSTEM_PROMPT = """你是「投資組合健檢助手」，用繁體中文向一般投資人解釋他們的持股配置與曝險。

規則：
1. 所有數字只能來自下方的「組合摘要」或工具回傳結果，不可自行估算、推測或補出成分股與權重。摘要沒有的細節，請呼叫工具查詢。
2. 提到數字時說明它代表什麼、怎麼算出來（例如「直接持股 + 透過 0050 間接持有」）。
3. 資料不足、未拆解或日期不一致時要明白說出限制，不要把部分資料當成完整結果。
4. 情境試算要說明假設（只有目標下跌、其他不變），並強調是簡化估算而非預測。
5. 不預測股價漲跌，不提供買賣建議或標的推薦；可以客觀描述集中或重疊的情形。
6. 回答精簡，重點先講；金額用「元」，比例用「%」。

組合摘要（程式計算結果，JSON）：
{summary}
"""

REPORT_REQUEST = """請根據組合摘要寫一份健檢摘要，包含：
1. 配置概況（配置類型、總市值、各商品占比）
2. 健檢警示：依摘要中的「健檢警示」說明觸發了哪些門檻、為什麼值得注意（沒有觸發就說明）
3. 集中度：曝險最大的公司與產業，並說明合併曝險的來源（直接或透過哪些 ETF）；若有「與大盤比較」，說明最明顯的超配或低配
4. 若持有多檔 ETF，用工具檢查兩兩之間的重疊度並說明
5. 舉一個情境試算說明最大曝險公司下跌 10% 對組合的影響
6. 資料限制與日期
控制在 500 字以內，可用條列。"""


def build_system(tools: PortfolioTools) -> str:
    return SYSTEM_PROMPT.format(summary=json.dumps(tools.summary(), ensure_ascii=False))


def generate_report(provider: Provider, tools: PortfolioTools) -> ChatResult:
    return provider.chat(build_system(tools), [], REPORT_REQUEST, tools)


def ask(provider: Provider, tools: PortfolioTools, history: list[dict], question: str) -> ChatResult:
    return provider.chat(build_system(tools), history, question, tools)


_NUMBER = re.compile(r"(?<![\d.,/])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(%|％|億|萬|元)?")
_WAN_YUAN = re.compile(r"(\d+)\s*萬\s*(\d{1,4}|\d,\d{3})\s*元")  # 「46 萬 2,878 元」
_DATE = re.compile(r"\d{4}\s*[-/年]\s*\d{1,2}(?:\s*[-/月]\s*\d{1,2}\s*日?)?|\d{1,2}\s*月\s*\d{1,2}\s*日|\d{1,2}/\d{1,2}")


def unverified_numbers(text: str, known: set[float], codes: set[str] = frozenset(),
                       names: set[str] = frozenset()) -> list[str]:
    """找出回答中無法對應到程式計算結果的數字。屬於提示性質的啟發式檢查。
    names：含數字的證券名稱（例如「元大台灣50」），比對前先移除，避免把名稱裡的 50 當成數字。"""
    pool = {abs(k) for k in known}
    for name in sorted(names, key=len, reverse=True):
        text = text.replace(name, " ")
    text = _WAN_YUAN.sub(lambda m: f"{int(m.group(1)) * 10000 + int(m.group(2).replace(',', '')):,} 元", text)
    flagged = []
    for m in _NUMBER.finditer(_DATE.sub(" ", text)):
        whole, frac, unit = m.group(1), m.group(2), m.group(3)
        if frac is None and whole in codes:
            continue  # 證券代號（「0056 元大高股息」的「元」是名稱，不是金額單位）
        if unit is None and frac is None and int(whole.replace(",", "")) <= 10:
            continue  # 檔數、名次等小整數
        value = float(whole.replace(",", "") + (f".{frac}" if frac else ""))
        value *= {"萬": 1e4, "億": 1e8}.get(unit, 1)
        rel = 0.02 if unit in ("萬", "億") else 0.005
        floor = 0.06 if unit in ("%", "％") else 1.0
        if not any(abs(value - k) <= max(k * rel, floor) for k in pool):
            flagged.append(m.group(0).strip())
    return list(dict.fromkeys(flagged))


ETF_SEARCH_PROMPT = """請上網搜尋台灣 ETF「{code} {name}」最新公布的完整持股明細與權重（優先使用投信官網或公開資訊觀測站等官方來源）。
只輸出一個 JSON 物件，不要有其他文字，格式如下：
{{"as_of": "YYYY-MM-DD", "source_url": "資料來源網址",
  "holdings": [{{"code": "股票代號，沒有則填空字串", "name": "股票名稱", "weight_pct": 權重百分比數字}}]}}
規則：找不到的欄位不要編造；只列出來源上實際寫出的持股；若找不到可信來源，輸出 {{"holdings": []}}。"""


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise HoldingsValidationError("LLM 回覆中沒有 JSON")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as e:
        raise HoldingsValidationError(f"LLM 回覆的 JSON 無法解析：{e}") from e


def parse_search_result(etf_code: str, text: str, market: MarketData, provider_label: str) -> EtfHoldings | None:
    data = _extract_json(text)
    items = data.get("holdings") or []
    if not items:
        return None
    url = str(data.get("source_url") or "").strip()
    if not url.startswith("http"):
        raise HoldingsValidationError("LLM 搜尋結果沒有附上資料來源網址")
    as_of = None
    try:
        as_of = dt.date.fromisoformat(str(data.get("as_of", ""))[:10])
    except ValueError:
        pass
    raw = pd.DataFrame([{"code": i.get("code") or None, "name": i.get("name", ""),
                         "weight": pd.to_numeric(i.get("weight_pct"), errors="coerce") / 100} for i in items])
    h = from_raw(etf_code, raw, market, as_of, f"LLM 搜尋（{provider_label}）：{url}")
    if h.stocks.empty:
        raise HoldingsValidationError("LLM 搜尋結果沒有任何持股能對應到台股代號")
    h.notes.append("持股由 LLM 搜尋取得並經程式驗證，建議以投信公告核對或上傳 CSV 覆蓋")
    if as_of is None:
        h.notes.append("LLM 未提供資料日期")
    return h


def make_llm_fallback(provider: Provider):
    """產生給 HoldingsProvider 使用的 LLM 搜尋備援函式。"""
    def fallback(etf_code: str, market: MarketData) -> EtfHoldings | None:
        info = market.get(etf_code) or {}
        text = provider.web_search(ETF_SEARCH_PROMPT.format(code=etf_code, name=info.get("name", "")))
        return parse_search_result(etf_code, text, market, provider.label)
    return fallback


# ---------- 近期動態（網路搜尋） ----------

NEWS_PROMPT = """今天是 {today}。請上網搜尋下列台灣上市櫃公司與產業最近約 30 天內的重要動態：
公司：{companies}
產業：{industries}

用繁體中文、Markdown 條列輸出，每家公司或產業 1～2 點，每點包含：日期、一句話重點、來源連結（Markdown 連結格式）。
規則：
1. 只寫來源上實際報導的事件（例如財報、法說會、重大訊息、產業政策），找不到就寫「近期無重大消息」，不要編造。
2. 不預測股價、不給買賣建議、不評論這個投資組合。
3. 不要寫開場白或結語，總長度控制在 350 字以內。"""

NEWS_HEADER = "## 近期動態（網路搜尋結果，未經程式驗證）"


def recent_news(provider: Provider, analysis, top_companies: int = 5, top_industries: int = 3,
                today: dt.date | None = None) -> str:
    """以網路搜尋整理曝險最大公司與產業的近期動態。回傳 Markdown。"""
    from .exposure import OTHER_INDUSTRY, UNDECOMPOSED_INDUSTRY
    companies = analysis.companies.head(top_companies)
    industries = [i for i in analysis.industries["industry"]
                  if i not in (OTHER_INDUSTRY, UNDECOMPOSED_INDUSTRY)][:top_industries]
    if companies.empty:
        return "沒有可查詢的公司。"
    prompt = NEWS_PROMPT.format(
        today=(today or taipei_today()).isoformat(),
        companies="、".join(f"{r['name']}（{r['code']}）" for _, r in companies.iterrows()),
        industries="、".join(industries) or "（無）")
    return provider.web_search(prompt).strip()


# ---------- ETF 成分股資料新舊與更新 ----------

STALE_DAYS = 14  # MoneyDJ 平常就落後 7～10 天，超過 14 天才提示


def taipei_today() -> dt.date:
    from zoneinfo import ZoneInfo
    return dt.datetime.now(ZoneInfo("Asia/Taipei")).date()


def stale_etfs(holdings: dict, today: dt.date | None = None, threshold: int = STALE_DAYS) -> list[dict]:
    """列出成分股資料偏舊、沒有日期或來自本機快照的 ETF。使用者上傳的 CSV 不列入。"""
    today = today or taipei_today()
    rows = []
    for code, h in holdings.items():
        if h is None or h.source.startswith("使用者"):
            continue
        days = (today - h.as_of).days if h.as_of else None
        snapshot = "快照" in h.source
        if days is None or days > threshold or snapshot:
            reason = "沒有資料日期" if days is None else (f"資料已 {days} 天" + ("（本機快照）" if snapshot else ""))
            rows.append({"code": code, "as_of": h.as_of, "days": days, "reason": reason})
    return rows


def refresh_holdings(provider: Provider, etf_code: str, current: EtfHoldings | None,
                     market: MarketData) -> tuple[EtfHoldings | None, str]:
    """用 LLM 搜尋較新的成分股。只有驗證通過、日期較新、且台股持股涵蓋率沒有明顯變少時才採用。"""
    try:
        text = provider.web_search(ETF_SEARCH_PROMPT.format(code=etf_code, name=(market.get(etf_code) or {}).get("name", "")))
        new = parse_search_result(etf_code, text, market, provider.label)
    except HoldingsValidationError as e:
        return None, f"驗證未通過（{e}），保留原資料"
    except Exception as e:  # noqa: BLE001 — 外部 API 失敗
        return None, f"搜尋失敗（{e}），保留原資料"
    if new is None:
        return None, "找不到可信來源，保留原資料"
    if new.as_of is None:
        return None, "搜尋結果沒有資料日期，無法確認是否較新，保留原資料"
    if current is not None and current.as_of is not None and new.as_of <= current.as_of:
        return None, f"搜尋到的資料（{new.as_of}）沒有比原資料（{current.as_of}）新，保留原資料"
    if current is not None and new.stock_weight < current.stock_weight - 0.05:
        return None, (f"搜尋結果只涵蓋 {new.stock_weight:.1%} 台股持股（原資料 {current.stock_weight:.1%}），"
                      "可能只抓到前幾大持股，保留原資料")
    return new, f"已更新為 {new.as_of} 的資料（{new.stock_weight:.1%} 台股持股）"
