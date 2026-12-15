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
2. 集中度：曝險最大的公司與產業，並說明合併曝險的來源（直接或透過哪些 ETF）
3. 若持有多檔 ETF，用工具檢查兩兩之間的重疊度並說明
4. 舉一個情境試算說明最大曝險公司下跌 10% 對組合的影響
5. 資料限制與日期
控制在 400 字以內，可用條列。"""


def build_system(tools: PortfolioTools) -> str:
    return SYSTEM_PROMPT.format(summary=json.dumps(tools.summary(), ensure_ascii=False))


def generate_report(provider: Provider, tools: PortfolioTools) -> ChatResult:
    return provider.chat(build_system(tools), [], REPORT_REQUEST, tools)


def ask(provider: Provider, tools: PortfolioTools, history: list[dict], question: str) -> ChatResult:
    return provider.chat(build_system(tools), history, question, tools)


_NUMBER = re.compile(r"(?<![\d./-])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(%|％|億|萬|元)?")
_DATE = re.compile(r"\d{4}[-/年]\d{1,2}(?:[-/月]\d{1,2})?|\d{1,2}/\d{1,2}")


def unverified_numbers(text: str, known: set[float], codes: set[str] = frozenset()) -> list[str]:
    """找出回答中無法對應到程式計算結果的數字。屬於提示性質的啟發式檢查。"""
    pool = {abs(k) for k in known}
    flagged = []
    for m in _NUMBER.finditer(_DATE.sub(" ", text)):
        whole, frac, unit = m.group(1), m.group(2), m.group(3)
        if unit is None and frac is None and (whole in codes or int(whole.replace(",", "")) <= 10):
            continue  # 證券代號，或檔數、名次等小整數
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
