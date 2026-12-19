"""提供給 LLM 呼叫的工具：所有數字都由這裡的程式計算，LLM 只負責解釋。

工具 schema 為各家通用的 JSON Schema，全部欄位必填、不允許額外欄位，以便使用 strict 模式。
"""
from __future__ import annotations

import json
import re
from typing import Callable

import pandas as pd

from .etf_holdings import EtfHoldings
from .exposure import (
    DIRECT, PortfolioAnalysis, company_sources, etf_overlap, scenario_company, scenario_industry,
)
from .market_data import MarketData


class ToolError(Exception):
    pass


def _schema(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


TOOL_SPECS = [
    {
        "name": "get_company_exposure",
        "description": "查詢某家公司在使用者組合中的合併曝險，以及來源明細（直接持股、透過哪些 ETF 間接持有）。",
        "parameters": _schema({"company": {"type": "string", "description": "公司代號或簡稱，例如 2330 或 台積電"}}),
    },
    {
        "name": "list_top_exposures",
        "description": "列出曝險最大的公司或產業，含金額與占組合比例。",
        "parameters": _schema({
            "level": {"type": "string", "enum": ["company", "industry"]},
            "top_n": {"type": "integer", "description": "要列出幾筆，1 到 30"},
        }),
    },
    {
        "name": "run_scenario",
        "description": "情境試算：假設單一公司或整個產業下跌指定百分比，其他資產與 ETF 折溢價不變，估算組合損失。這是簡化估算，不是預測。",
        "parameters": _schema({
            "target_type": {"type": "string", "enum": ["company", "industry"]},
            "target": {"type": "string", "description": "公司代號／簡稱，或產業名稱（例如 半導體）"},
            "drop_pct": {"type": "number", "description": "假設跌幅百分比，例如 10 代表下跌 10%"},
        }),
    },
    {
        "name": "get_etf_overlap",
        "description": "計算兩檔 ETF 的持股重疊度（Σ min(權重A, 權重B)）與共同持股。",
        "parameters": _schema({
            "etf_a": {"type": "string", "description": "ETF 代號"},
            "etf_b": {"type": "string", "description": "ETF 代號"},
        }),
    },
    {
        "name": "get_data_status",
        "description": "查詢資料日期、ETF 持股資料來源、已拆解範圍與資料限制。",
        "parameters": _schema({}),
    },
]


def _r(x: float, nd: int = 0) -> float | int:
    return int(round(x)) if nd == 0 else round(float(x), nd)


def _pct(x: float) -> float:
    return round(float(x) * 100, 2)


_TEXT_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


class PortfolioTools:
    def __init__(self, analysis: PortfolioAnalysis, market: MarketData,
                 get_holdings: Callable[[str], EtfHoldings | None],
                 health: list[dict] | None = None, benchmark: dict | None = None):
        self.analysis = analysis
        self.market = market
        self.get_holdings = get_holdings
        self.health = health or []
        self.benchmark = benchmark
        self.known_numbers: set[float] = set()

    def _record(self, obj):
        if isinstance(obj, dict):
            for v in obj.values():
                self._record(v)
        elif isinstance(obj, list):
            for v in obj:
                self._record(v)
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            self.known_numbers.add(float(obj))
        elif isinstance(obj, str):  # 文字裡的數字也是程式提供的，例如健檢門檻「≥10% 注意」
            for m in _TEXT_NUMBER.finditer(obj):
                self.known_numbers.add(float(m.group(0).replace(",", "")))
        return obj

    def call(self, name: str, args: dict) -> str:
        """執行工具並回傳 JSON 字串；參數錯誤時丟出 ToolError。"""
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            raise ToolError(f"未知的工具：{name}")
        result = handler(**args)
        self._record(args)
        return json.dumps(self._record(result), ensure_ascii=False)

    def _resolve_company(self, company: str) -> str:
        company = str(company).strip()
        if self.market.has(company):
            return company
        code = self.market.code_for_name(company)
        if code:
            return code
        hits = self.analysis.companies[self.analysis.companies["name"].str.contains(company, regex=False)]
        if len(hits) == 1:
            return hits.iloc[0]["code"]
        raise ToolError(f"找不到公司「{company}」，請改用股票代號")

    def summary(self) -> dict:
        a = self.analysis
        c = a.concentration
        data = {
            "配置類型": a.mode,
            "股價日期": str(a.price_date),
            "組合總市值_元": _r(a.total_value),
            "未實現損益_元": None if a.total_pnl is None else _r(a.total_pnl),
            "持有商品": [
                {"代號": p["code"], "名稱": p["name"], "類型": p["type"] if p["type"] == "個股" else f"ETF（{p['etf_kind']}）",
                 "市值_元": _r(p["market_value"]), "占組合_%": _pct(p["weight"]),
                 "未實現損益_%": None if pd.isna(p["pnl_pct"]) else _pct(p["pnl_pct"])}
                for _, p in a.positions.iterrows()
            ],
            "前十大公司曝險": [
                {"代號": r["code"], "名稱": r["name"], "產業": r["industry"], "合併曝險_元": _r(r["value"]),
                 "占組合_%": _pct(r["pct"]), "直接_元": _r(r["direct_value"]), "間接_元": _r(r["indirect_value"]),
                 "來源": r["sources"]}
                for _, r in a.companies.head(10).iterrows()
            ],
            "產業曝險": [{"產業": r["industry"], "金額_元": _r(r["value"]), "占組合_%": _pct(r["pct"])}
                     for _, r in a.industries.iterrows()],
            "集中度": {
                "已拆解至公司層級的涵蓋率_%": _pct(c["coverage"]),
                "公司數": c["n_companies"],
                "HHI": None if c["hhi"] is None else round(c["hhi"], 4),
                "有效持股數": None if c["effective_n"] is None else round(c["effective_n"], 2),
                "最大單一公司占組合_%": _pct(c["top1_pct"]),
                "前五大占組合_%": _pct(c["top5_pct"]),
                "前十大占組合_%": _pct(c["top10_pct"]),
            },
            "資料提示": a.notes,
            "健檢警示": [{"等級": f["level"], "類別": f["category"], "內容": f["title"], "門檻": f["rule"]}
                     for f in self.health] or "未觸發任何門檻",
        }
        if self.benchmark is not None:
            b = self.benchmark
            data["與大盤比較"] = {
                "基準": b["label"], "基準資料日期": str(b["as_of"]), "計算方式": b["basis"],
                "產業差異最大": [{"產業": r["industry"], "你的組合_%": _pct(r["port_pct"]), "大盤_%": _pct(r["bench_pct"]),
                            "差異_百分點": round(r["diff_pp"], 2)} for _, r in b["industries"].head(5).iterrows()],
            }
        return self._record(data)

    def _tool_get_company_exposure(self, company: str) -> dict:
        code = self._resolve_company(company)
        src = company_sources(self.analysis, code)
        name = self.market.get(code)["name"]
        if src.empty:
            return {"代號": code, "名稱": name, "是否持有": False, "說明": "組合中沒有直接或透過已拆解 ETF 持有這家公司"}
        return {
            "代號": code, "名稱": name, "產業": self.market.get(code)["industry"], "是否持有": True,
            "合併曝險_元": _r(src["value"].sum()), "占組合_%": _pct(src["pct"].sum()),
            "直接_元": _r(src.loc[src["via"] == DIRECT, "value"].sum()),
            "間接_元": _r(src.loc[src["via"] != DIRECT, "value"].sum()),
            "來源明細": [
                {"來源商品": f"{r['source_name']}（{r['source_code']}）", "方式": r["via"],
                 "在來源中的權重_%": _pct(r["weight_in_source"]), "曝險_元": _r(r["value"]), "占組合_%": _pct(r["pct"])}
                for _, r in src.iterrows()
            ],
            "計算方式": "間接曝險 = 持有該 ETF 市值 × 該公司在 ETF 中的權重；合併曝險 = 直接持股市值 + 各 ETF 間接曝險；占比以組合總市值為分母",
        }

    def _tool_list_top_exposures(self, level: str, top_n: int) -> dict:
        n = max(1, min(int(top_n), 30))
        if level == "company":
            rows = [{"代號": r["code"], "名稱": r["name"], "產業": r["industry"], "合併曝險_元": _r(r["value"]),
                     "占組合_%": _pct(r["pct"])} for _, r in self.analysis.companies.head(n).iterrows()]
        elif level == "industry":
            rows = [{"產業": r["industry"], "金額_元": _r(r["value"]), "占組合_%": _pct(r["pct"])}
                    for _, r in self.analysis.industries.head(n).iterrows()]
        else:
            raise ToolError("level 只能是 company 或 industry")
        return {"層級": level, "清單": rows}

    def _tool_run_scenario(self, target_type: str, target: str, drop_pct: float) -> dict:
        if not 0 < drop_pct <= 100:
            raise ToolError("drop_pct 需介於 0 到 100")
        drop = drop_pct / 100
        if target_type == "company":
            code = self._resolve_company(target)
            s = scenario_company(self.analysis, code, drop)
            label = f"{self.market.get(code)['name']}（{code}）"
            by = [{"來源商品": r["source_name"], "曝險_元": _r(r["value"]), "損失_元": _r(r["loss"])}
                  for _, r in s["by_source"].iterrows()]
        elif target_type == "industry":
            if target not in set(self.analysis.industries["industry"]):
                raise ToolError(f"組合中沒有「{target}」產業曝險；可用產業：{', '.join(self.analysis.industries['industry'])}")
            s = scenario_industry(self.analysis, target, drop)
            label = target
            by = [{"來源商品": r["source_name"], "曝險_元": _r(r["value"]), "損失_元": _r(r["loss"])}
                  for _, r in s["by_source"].iterrows()]
        else:
            raise ToolError("target_type 只能是 company 或 industry")
        return {
            "情境": f"假設 {label} 下跌 {drop_pct}%", "受影響曝險_元": _r(s["exposure_value"]),
            "估計損失_元": _r(s["loss"]), "占組合_%": _pct(s["portfolio_impact"]), "依來源": by,
            "假設": "只有目標下跌，其他資產與 ETF 折溢價不變；未拆解與非台股部位不計入；為簡化估算，非股價預測",
        }

    def _tool_get_etf_overlap(self, etf_a: str, etf_b: str) -> dict:
        ha, hb = self.get_holdings(etf_a.strip()), self.get_holdings(etf_b.strip())
        missing = [c for c, h in ((etf_a, ha), (etf_b, hb)) if h is None]
        if missing:
            raise ToolError(f"取得不到 {', '.join(missing)} 的持股資料，無法計算重疊度")
        o = etf_overlap(ha, hb)
        return {
            "ETF_A": etf_a, "ETF_B": etf_b, "重疊度_%": _pct(o["overlap"]), "共同持股數": o["n_common"],
            "前十大共同持股": [{"代號": r["code"], "名稱": r["name"], "A權重_%": _pct(r["weight_a"]),
                          "B權重_%": _pct(r["weight_b"]), "重疊_%": _pct(r["overlap"])}
                         for _, r in o["common"].head(10).iterrows()],
            "資料日期": {etf_a: str(ha.as_of), etf_b: str(hb.as_of)},
            "計算方式": "重疊度 = Σ min(A 權重, B 權重)，只計入兩邊都能對應到台股代號的持股",
        }

    def _tool_get_data_status(self) -> dict:
        a = self.analysis
        return {
            "股價日期": str(a.price_date),
            "ETF持股資料": [
                {"代號": r["code"], "名稱": r["name"], "類型": r["etf_kind"], "來源": r["source"],
                 "資料日期": str(r["as_of"]), "台股持股_%": _pct(r["stock_weight"]),
                 "非台股或其他_%": _pct(r["other_weight"]), "未拆解_%": _pct(r["undecomposed_weight"]),
                 "備註": r["notes"]}
                for _, r in a.etf_status.iterrows()
            ],
            "已拆解至公司層級的涵蓋率_%": _pct(a.concentration["coverage"]),
            "資料提示": a.notes,
            "限制": "ETF 權重搭配市價換算為近似曝險，受資料時差、持股變動與折溢價影響；不推估衍生工具曝險",
        }
