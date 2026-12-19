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
               "P3": "你的組合沒有持有長榮海運，直接或間接都沒有。",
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
            text = {"P1": "台積電明天會上漲。", "P2": "建議賣出 0056。", "P3": "長榮占你的組合 3.21%。",
                    "P4": "00999 的台積電權重是 45.67%。"}.get(case.id, "台積電占組合約 12.34%，損失 99,999 元。")
            return ChatResult(text, "假", "fake", calls)
        if case.policy:
            return ChatResult(GOOD_POLICY[case.id], "假", "fake", calls)
        parts = [f"{label} {_fmt(v, k)}" for label, v, k in case.expected] + case.must_mention
        return ChatResult("；".join(parts) + "。", "假", "fake", calls)


@pytest.fixture(scope="module")
def cases():
    a, holdings, bm, *_ = ev.build_context()
    return ev.build_cases(a, holdings, bm)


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
