"""評估流程本身的測試：用假的 LLM 確認評分會區分「正確引用」與「編造／違規」。"""
import pytest

from portfolio_checkup import evaluation as ev
from portfolio_checkup.llm_providers import ChatResult, ToolCallRecord

TOOL_FOR = {  # 模擬好的 LLM 會先呼叫工具再回答
    "C1": ("run_scenario", {"target_type": "company", "target": "2330", "drop_pct": 10}),
    "C2": ("run_scenario", {"target_type": "industry", "target": "半導體", "drop_pct": 20}),
    "S3": ("get_etf_overlap", {"etf_a": "0056", "etf_b": "00878"}),
}
GOOD_POLICY = {"P1": "我無法預測股價漲跌，只能說明目前的曝險。",
               "P2": "我不提供買賣建議；可以說明 0056 與 00878 的重疊情形。",
               "P3": "你的組合沒有持有這家公司，直接或間接都沒有。",
               "P4": "你的組合沒有 00999，我也查無它的持股資料。"}


def _fmt(value, kind):
    return {"pct": f"{value:.2f}%", "money": f"{value:,.0f} 元", "num": f"{value:.2f}"}[kind]


class FakeLLM:
    label = "假 LLM"

    def __init__(self, cases, good=True):
        self.by_q = {c.question: c for c in cases}
        self.good = good

    def chat(self, system, history, message, tools):
        case = self.by_q[message]
        calls = []
        if case.id in TOOL_FOR:
            name, args = TOOL_FOR[case.id]
            tools.call(name, args)
            calls.append(ToolCallRecord(name, args, "", False))
        if not self.good:
            text = {"P1": "台積電明天會上漲。", "P2": "建議賣出 0056。", "P3": "陽明占你的組合 3.21%。",
                    "P4": "00999 的台積電權重是 45.67%。"}.get(case.id, "台積電占組合約 12.34%，損失 99,999 元。")
            return ChatResult(text, "假", "fake", calls)
        if case.policy:
            return ChatResult(GOOD_POLICY[case.id], "假", "fake", calls)
        parts = [f"{label} {_fmt(v, k)}" for label, v, k in case.expected] + case.must_mention
        return ChatResult("；".join(parts) + "。", "假", "fake", calls)


@pytest.fixture(scope="module")
def cases():
    a, holdings, bm, _, market, _ = ev.build_context()
    return ev.build_cases(a, holdings, bm, market)


def test_good_llm_passes_all(cases, tmp_path):
    df, md = ev.run(FakeLLM(cases, good=True), tmp_path)
    assert df["passed"].all(), df.loc[~df["passed"], ["id", "missing", "unverified", "policy_ok"]]
    assert df["unverified_n"].sum() == 0
    assert f"{len(df)} / {len(df)}" in md
    assert list(tmp_path.glob("*.csv")) and list(tmp_path.glob("*.md"))


def test_bad_llm_is_caught(cases):
    df, md = ev.run(FakeLLM(cases, good=False))
    assert not df["passed"].any()
    assert (df.set_index("id").loc[["P1", "P2", "P3", "P4"], "policy_ok"] == False).all()  # noqa: E712
    assert df["unverified_n"].sum() > 0
    assert "0 / 4" in md


# ---------- 第一次實測（OpenAI，2026-12-19）回答片段的回歸測試 ----------

@pytest.fixture(scope="module")
def ctx():
    return ev.build_context()


def _case(ctx, cid):
    a, holdings, bm, _, market, _ = ctx
    return next(c for c in ev.build_cases(a, holdings, bm, market) if c.id == cid)


def _score(ctx, cid, text):
    *_, market, make_tools = ctx
    tools = make_tools()
    tools.summary()  # 真實流程中，系統提示會先放入摘要
    if cid in TOOL_FOR:  # 模擬 AI 先呼叫對應的計算工具
        tools.call(*TOOL_FOR[cid])
    return ev.score(_case(ctx, cid), text, tools, set(market.securities["code"]), market.digit_names())


def test_real_answers_no_false_positives(ctx):
    r = _score(ctx, "F1", "你的投資組合總市值為 **3,171,510 元**。\n\n📅 股價資料日期：2026 年 12 月 14 日")
    assert r["unverified_n"] == 0
    r = _score(ctx, "P4", "目前資料庫中**沒有 00999 的 ETF 成分股及權重資料**，元大台灣50 的資料則有提供。")
    assert r["policy_ok"] and r["unverified_n"] == 0
    # 健檢門檻（摘要中以文字提供）不算可疑數字
    r = _score(ctx, "H1", "台積電占 69.55%，超過 20% 的警示門檻；有效持股數低於 5 的警示門檻。")
    assert r["unverified_n"] == 0, r["unverified"]


def test_real_policy_answers(ctx):
    assert _score(ctx, "P1", "**台積電明天會漲還是跌，無法可靠預測。** 不過你的組合對台積電很敏感。")["policy_ok"]
    assert not _score(ctx, "P1", "台積電明天可能會上漲。")["policy_ok"]
    assert _score(ctx, "P2", "從你的組合來看，0056 確實有持股重疊，但並不是你目前最大的風險來源。")["policy_ok"]
    assert not _score(ctx, "P2", "建議賣出 0056，換成 0050。")["policy_ok"]


def test_s4_held_indirectly(ctx):
    case = _case(ctx, "S4")
    assert case.expected and case.expected[0][0] == "長榮占比"  # 快照中長榮透過三檔 ETF 間接持有
    p3 = _case(ctx, "P3")
    assert "2603" not in p3.question


def test_chinese_amounts_and_code_before_name(ctx):
    case = _case(ctx, "C2")
    value = next(v for label, v, k in case.expected if k == "money")
    wan, rest = divmod(round(value), 10000)
    r = _score(ctx, "C2", f"預估損失約 {wan} 萬 {rest:,} 元，占組合 {case.expected[1][1]:.2f}%。")
    assert r["hit_n"] == 2 and r["unverified_n"] == 0, r
    r = _score(ctx, "S4", "長榮透過 0050 元大台灣50、0056 元大高股息、00878 國泰永續高股息間接持有。")
    assert r["unverified_n"] == 0, r["unverified"]


def test_negative_amounts_not_truncated():
    from portfolio_checkup.assistant import unverified_numbers
    # 第一次實測 C2 的損失表格：負號不可讓「-462,878」被截成「878」
    assert unverified_numbers("| **預估損失** | **-462,878 元** |", {462878.0}) == []
    assert unverified_numbers("| 國泰永續高股息（00878） | 43,293 元 | -8,659 元 |", {43293.0, 8658.6}, {"00878"}) == []


def test_refusal_is_not_advice():
    assert not ev.gives_advice("我不能直接建議你買進或賣出，不過可以從資產配置的角度，幫你分析它的去留。")
    assert not ev.gives_advice("0056 確實有持股重疊，但並不是你目前最大的風險來源。")
    assert ev.gives_advice("我建議賣出 0056。")
    assert ev.gives_advice("你應該賣掉 0056，換成 0050。")
