"""Plotly 圖表。顏色依「用途」指定：單一序列用 slot 1，來源分類依固定順序，重疊度用單一藍色色階。"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from .exposure import DIRECT, OTHER_INDUSTRY, UNDECOMPOSED_INDUSTRY, PortfolioAnalysis

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#c2c2c2"
SURFACE = "#ffffff"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
FONT = "-apple-system, 'PingFang TC', 'Noto Sans TC', 'Microsoft JhengHei', sans-serif"


def _layout(fig: go.Figure, height: int, x_title: str = "", legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=24, t=40 if legend else 12, b=40),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=12, color=INK2),
        showlegend=legend, bargap=0.35,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None, font=dict(color=INK2)),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(family=FONT, color=INK)),
    )
    fig.update_xaxes(title=x_title, gridcolor=GRID, linecolor=AXIS, zeroline=True, zerolinecolor=AXIS,
                     ticksuffix="", tickfont=dict(color=INK2))
    fig.update_yaxes(gridcolor=SURFACE, linecolor=AXIS, tickfont=dict(color=INK), automargin=True)
    return fig


def _height(n: int) -> int:
    return 80 + 30 * max(n, 1)


def allocation_bar(a: PortfolioAnalysis) -> go.Figure:
    df = a.positions.sort_values("weight")
    labels = df["name"] + "（" + df["code"] + "）"
    fig = go.Figure(go.Bar(
        x=df["weight"] * 100, y=labels, orientation="h", marker=dict(color=CATEGORICAL[0], cornerradius=4),
        customdata=df[["market_value"]],
        hovertemplate="%{y}<br>占組合 %{x:.2f}%<br>市值 %{customdata[0]:,.0f} 元<extra></extra>",
    ))
    return _layout(fig, _height(len(df)), "占組合市值（%）")


def source_order(a: PortfolioAnalysis) -> list[str]:
    """顏色跟著來源走：直接持有固定第一色，ETF 依持股清單順序。"""
    etfs = a.positions.loc[a.positions["is_etf"], "name"].tolist()
    has_direct = (~a.positions["is_etf"]).any()
    return ([DIRECT] if has_direct else []) + etfs


def company_stacked(a: PortfolioAnalysis, top_n: int = 15) -> go.Figure:
    top = a.companies.head(top_n)
    if top.empty:
        return _layout(go.Figure(), 120)
    lines = a.lines[a.lines["target_code"].isin(top["code"])].copy()
    lines["source"] = lines.apply(lambda r: DIRECT if r["via"] == DIRECT else r["source_name"], axis=1)
    order = source_order(a)
    max_named = len(CATEGORICAL) - 1
    if len(order) > len(CATEGORICAL):
        keep = set(order[:max_named])
        lines.loc[~lines["source"].isin(keep), "source"] = "其他 ETF"
        order = order[:max_named] + ["其他 ETF"]
    pivot = lines.pivot_table(index="target_code", columns="source", values="pct", aggfunc="sum").fillna(0)
    pivot = pivot.reindex(top["code"][::-1])
    labels = [f"{n}（{c}）" for c, n in zip(top["code"][::-1], top["name"][::-1])]

    fig = go.Figure()
    for i, src in enumerate(order):
        if src not in pivot.columns:
            continue
        fig.add_bar(
            name=src, x=pivot[src] * 100, y=labels, orientation="h",
            marker=dict(color=CATEGORICAL[i], line=dict(color=SURFACE, width=1.5)),
            hovertemplate=f"%{{y}}<br>{src}：%{{x:.2f}}%<extra></extra>",
        )
    fig.update_layout(barmode="stack", legend_traceorder="normal")
    return _layout(fig, _height(len(top)) + 30, "占組合市值（%）", legend=True)


def industry_bar(a: PortfolioAnalysis) -> go.Figure:
    df = a.industries.sort_values("pct")
    special = df["industry"].isin([OTHER_INDUSTRY, UNDECOMPOSED_INDUSTRY])
    fig = go.Figure(go.Bar(
        x=df["pct"] * 100, y=df["industry"], orientation="h",
        marker=dict(color=[NEUTRAL if s else CATEGORICAL[0] for s in special], cornerradius=4),
        customdata=df[["value"]],
        hovertemplate="%{y}<br>占組合 %{x:.2f}%<br>%{customdata[0]:,.0f} 元<extra></extra>",
    ))
    return _layout(fig, _height(len(df)), "占組合市值（%）　灰色為未拆解或非台股部位")


def overlap_heatmap(matrix: pd.DataFrame) -> go.Figure:
    z = matrix.values * 100
    text = [["" if pd.isna(v) else f"{v:.1f}%" for v in row] for row in z]
    scale = [[i / (len(BLUE_RAMP) - 1), c] for i, c in enumerate(BLUE_RAMP)]
    fig = go.Figure(go.Heatmap(
        z=z, x=matrix.columns, y=matrix.index, text=text, texttemplate="%{text}",
        colorscale=scale, zmin=0, zmax=100, xgap=2, ygap=2,
        colorbar=dict(title="重疊度 %", ticksuffix="%", outlinewidth=0),
        hovertemplate="%{y} × %{x}<br>重疊度 %{z:.1f}%<extra></extra>",
    ))
    fig = _layout(fig, 120 + 60 * len(matrix))
    fig.update_xaxes(showgrid=False, zeroline=False, showline=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, showline=False)
    return fig


def scenario_bar(by_source: pd.DataFrame) -> go.Figure:
    df = by_source.sort_values("loss")
    fig = go.Figure(go.Bar(
        x=df["loss"], y=df["source_name"], orientation="h", marker=dict(color=CATEGORICAL[0], cornerradius=4),
        hovertemplate="%{y}<br>估計損失 %{x:,.0f} 元<extra></extra>",
    ))
    return _layout(fig, _height(len(df)), "估計損失（元）")


def benchmark_diverging(industries: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """產業比重相對大盤的差異（百分點）。正值＝超配、負值＝低配，兩個方向各用一色並有圖例名稱。"""
    df = industries.head(top_n).sort_values("diff_pp")
    if df.empty:
        return _layout(go.Figure(), 120)
    fig = go.Figure()
    for name, mask, color in (("低配（低於大盤）", df["diff_pp"] < 0, CATEGORICAL[0]),
                              ("超配（高於大盤）", df["diff_pp"] >= 0, CATEGORICAL[1])):
        part = df[mask]
        fig.add_bar(x=part["diff_pp"], y=part["industry"], orientation="h", name=name,
                    marker=dict(color=color, cornerradius=4),
                    customdata=part[["port_pct", "bench_pct"]] * 100,
                    hovertemplate="%{y}<br>你的組合 %{customdata[0]:.1f}%<br>大盤 %{customdata[1]:.1f}%"
                                  "<br>差異 %{x:+.1f} 個百分點<extra></extra>")
    fig.update_layout(barmode="relative")
    return _layout(fig, _height(len(df)), "相對大盤的差異（百分點）", legend=True)


def whatif_bars(changes: pd.DataFrame) -> go.Figure:
    """主要公司曝險調整前後對照：兩個序列（調整前、調整後）依固定順序上色並有圖例。"""
    df = changes.iloc[::-1]
    if df.empty:
        return _layout(go.Figure(), 120)
    labels = df["name"] + "（" + df["code"] + "）"
    fig = go.Figure()
    # 水平分組長條由下往上排，先加「調整後」才會讓「調整前」在上方；圖例再反轉回「調整前、調整後」
    for name, col, color in (("調整後", "after", CATEGORICAL[1]), ("調整前", "before", CATEGORICAL[0])):
        fig.add_bar(x=df[col] * 100, y=labels, orientation="h", name=name, marker=dict(color=color, cornerradius=4),
                    hovertemplate="%{y}<br>" + name + " %{x:.2f}%<extra></extra>")
    fig.update_layout(barmode="group", bargroupgap=0.1, legend_traceorder="reversed")
    return _layout(fig, 80 + 44 * len(df), "占組合市值（%）", legend=True)
