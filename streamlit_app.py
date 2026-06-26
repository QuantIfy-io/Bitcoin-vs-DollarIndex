"""Streamlit: Bitcoin vs US Dollar Index — bundled warehouse data."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from massive_data_engine import (
    BTC_TICKER,
    DOLLAR_LABEL,
    DOLLAR_TICKER,
    dollar_regime_study,
    fitted_btc_from_dollar,
    lead_lag_correlations,
    load_warehouse_metadata,
    load_warehouse_panel,
    log_level_regression,
    log_regression_significance,
    rolling_beta,
    rolling_correlation,
    study_verdict,
    summary_metrics,
)

BRIGHT_BLUE = "#1E90FF"
BTC_COLOR = "#F7931A"

st.set_page_config(
    page_title="Bitcoin vs Dollar Index",
    page_icon="₿",
    layout="wide",
)


def _panel_layout(fig: go.Figure, title: str, *, show_legend: bool = True) -> go.Figure:
    bottom = 90 if show_legend else 56
    fig.update_layout(
        height=400,
        hovermode="x unified",
        margin=dict(t=52, b=bottom, l=56, r=16),
        title=dict(text=title, x=0.5, xanchor="center", y=0.98, yanchor="top", font=dict(size=14)),
        showlegend=show_legend,
    )
    if show_legend:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="center",
                x=0.5,
                tracegroupgap=16,
            ),
        )
    return fig


@st.cache_data
def _load_panel() -> pd.DataFrame:
    return load_warehouse_panel()


st.title("Bitcoin vs US Dollar Index")

st.markdown(
    """
    **Question:** When the **dollar strengthens**, should **Bitcoin** fall — and can the
    **US Dollar Index** help explain BTC moves?

    This app analyses **two years** of daily **Bitcoin** vs **US Dollar Index** proxy data. It tests correlation, regression,
    lead/lag timing, rolling beta, and dollar-regime behaviour.
    """
)

meta = load_warehouse_metadata()
warehouse_note = ""
if meta:
    warehouse_note = (
        f"Bundled snapshot: **{meta.get('panel_start')}** → **{meta.get('panel_end')}** "
        f"(downloaded {str(meta.get('downloaded_at_utc', ''))[:10]})."
    )

st.info(
    f"""
Massive.com does **not** carry ICE **DXY** directly. **UUP** tracks US Dollar Index (USDX) futures.
    """
)

try:
    panel = _load_panel()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

metrics = summary_metrics(panel)
reg = log_level_regression(panel)
verdict_title, verdict_body = study_verdict(metrics)
roll_corr = rolling_correlation(panel, window=63)
roll_beta = rolling_beta(panel, window=63)
lead_lag = lead_lag_correlations(panel)
regime = dollar_regime_study(panel)

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("BTC", f"${metrics['btc_end']:,.0f}", f"{metrics['btc_change_pct']:+.1f}%")
m2.metric(DOLLAR_TICKER, f"${metrics['dollar_end']:.2f}", f"{metrics['dollar_change_pct']:+.1f}%")
m3.metric("Return corr (1d)", f"{metrics['corr_return']:.2f}")
m4.metric("Beta (BTC ~ $)", f"{metrics['beta_return']:.2f}")
m5.metric("BTC vol (ann.)", f"{metrics['btc_vol_ann']:.1f}%")
m6.metric("Log regression R²", f"{metrics['log_reg_r2']:.2f}")

st.caption(
    f"Window: **{metrics['start_date']}** → **{metrics['end_date']}** "
    f"({metrics['n_days']} overlapping trading days)"
)

st.warning(f"**{verdict_title}**  \n{verdict_body}")

# --- Section 1: Dual axis raw ---
# st.subheader("1 — Raw levels (dual axis)")
# st.markdown(
#     "Same period on **two scales**: BTC in USD and the dollar ETF price. Useful for spotting "
#     "coincident turning points around macro events (Fed, dollar liquidity, risk-off weeks)."
# )

fig_dual = make_subplots(specs=[[{"secondary_y": True}]])
fig_dual.add_trace(
    go.Scatter(x=panel["date"], y=panel["btc"], name="BTC", line=dict(color=BTC_COLOR, width=2)),
    secondary_y=False,
)
fig_dual.add_trace(
    go.Scatter(
        x=panel["date"],
        y=panel["dollar"],
        name=DOLLAR_TICKER,
        line=dict(color=BRIGHT_BLUE, width=2),
    ),
    secondary_y=True,
)
fig_dual.update_yaxes(title_text="BTC (USD)", secondary_y=False)
fig_dual.update_yaxes(title_text=f"{DOLLAR_TICKER} (USD)", secondary_y=True)
fig_dual.update_xaxes(title_text="Date")
fig_dual.update_layout(
    height=420,
    margin=dict(t=52, b=72, l=56, r=56),
    hovermode="x unified",
    title=dict(
        text="BTC vs dollar proxy (dual axis)",
        x=0.5,
        xanchor="center",
        y=0.98,
        yanchor="top",
    ),
    legend=dict(orientation="h", yanchor="top", y=-0.14, x=0.5, xanchor="center"),
)
st.plotly_chart(fig_dual, use_container_width=True)

# --- Section 2: Log regression ---
st.subheader("Log regression: does dollar strength explain BTC levels?")
alpha = reg["intercept"]
beta = reg["beta"]
beta_latex = f"- {abs(beta):.3f}" if beta < 0 else f"+ {beta:.3f}"
st.latex(
    rf"\log(\mathrm{{BTC}}) = {alpha:.4f} {beta_latex} \times \log(\mathrm{{{DOLLAR_TICKER}}})"
)
st.caption(f"R² = {reg['r2']:.2f} · β < 0 would mean a stronger dollar associates with lower BTC in levels.")

reg_table, reg_summary = log_regression_significance(panel)
if not reg_table.empty:
    st.markdown("**Regression significance** — H₀: coefficient = 0 (two-sided t-test)")
    st.dataframe(
        reg_table.style.format(
            {
                "Estimate": "{:.4f}",
                "Std err": "{:.4f}",
                "t-stat": "{:.2f}",
                "p-value": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        f"N = **{int(reg_summary['n'])}** · R² = **{reg_summary['r2']:.3f}** · "
        f"Adj. R² = **{reg_summary['adj_r2']:.3f}** · "
        f"F(1, {int(reg_summary['df'])}) = **{reg_summary['f_stat']:.2f}** "
        f"(p = **{reg_summary['f_pvalue']:.4f}**) · "
        "Sig.: *** p<0.01, ** p<0.05, * p<0.10"
    )

study_l, study_r = st.columns(2)

with study_l:
    fitted = fitted_btc_from_dollar(panel, reg)
    fig_scatter = go.Figure()
    fig_scatter.add_trace(
        go.Scatter(
            x=panel["dollar"],
            y=panel["btc"],
            mode="markers",
            marker=dict(size=5, color=BTC_COLOR, opacity=0.4),
            name="Observed",
        )
    )
    order = panel["dollar"].argsort()
    fig_scatter.add_trace(
        go.Scatter(
            x=panel["dollar"].iloc[order],
            y=fitted.iloc[order],
            mode="lines",
            line=dict(color=BRIGHT_BLUE, width=2.5),
            name="Log-linear fit",
        )
    )
    fig_scatter.update_xaxes(title_text=f"{DOLLAR_TICKER} price")
    fig_scatter.update_yaxes(title_text="BTC (USD)")
    st.plotly_chart(
        _panel_layout(fig_scatter, "Levels: dollar proxy vs BTC"),
        use_container_width=True,
    )
    with st.expander("How this plot is calculated"):
        st.markdown(
            f"""
            - Each dot = one trading day ({metrics['n_days']} days)
            - **x** = {DOLLAR_TICKER} close · **y** = BTC close
            - Blue line: OLS on **log(BTC) ~ log({DOLLAR_TICKER})**, mapped back to USD
            - β = **{beta:.3f}**, R² = **{reg['r2']:.2f}**
            """
        )

with study_r:
    fig_lag = go.Figure()
    fig_lag.add_trace(
        go.Bar(
            x=lead_lag["lag_days"],
            y=lead_lag["correlation"],
            marker_color=["#2ca02c" if v >= 0 else "#d62728" for v in lead_lag["correlation"]],
            showlegend=False,
        )
    )
    fig_lag.add_hline(y=0, line_color="gray", line_dash="dash")
    fig_lag.update_xaxes(title_text="Lag (days): + = dollar move leads BTC")
    fig_lag.update_yaxes(title_text="Correlation")
    st.plotly_chart(
        _panel_layout(fig_lag, "Lead/lag: dollar returns vs BTC returns", show_legend=False),
        use_container_width=True,
    )
    with st.expander("How this plot is calculated"):
        st.markdown(
            """
            - **Δ{dollar}** = daily % change in UUP · **ΔBTC** = daily % change in BTC
            - Each bar = Pearson correlation at lag −10…+10 trading days
            - **+k**: dollar move today vs BTC return k days later
            - **0**: same-day co-movement (return correlation **"""
            + f"{metrics['corr_return']:.2f}"
            + """)
            """
        )

# --- Section 3: Rolling stats ---
st.subheader("Rolling relationship (63 trading days)")
st.markdown(
    """
    Static correlation can hide **regime shifts**. These charts show a **63-day rolling** window
    (~one quarter): does the dollar–BTC link strengthen in risk-off periods or fade when
    crypto has its own narrative (ETF flows, halving, regulation)?
    """
)

roll_l, roll_r = st.columns(2)

with roll_l:
    fig_rc = go.Figure()
    fig_rc.add_trace(
        go.Scatter(
            x=roll_corr["date"],
            y=roll_corr["rolling_corr"],
            line=dict(color=BRIGHT_BLUE, width=2),
            name="63d corr",
        )
    )
    fig_rc.add_hline(y=0, line_color="gray", line_dash="dash")
    fig_rc.update_yaxes(title_text="Correlation")
    st.plotly_chart(
        _panel_layout(fig_rc, "Rolling corr(Δdollar, ΔBTC)", show_legend=False),
        use_container_width=True,
    )

with roll_r:
    fig_rb = go.Figure()
    fig_rb.add_trace(
        go.Scatter(
            x=roll_beta["date"],
            y=roll_beta["rolling_beta"],
            line=dict(color=BTC_COLOR, width=2),
            name="63d beta",
        )
    )
    fig_rb.add_hline(y=0, line_color="gray", line_dash="dash")
    fig_rb.update_yaxes(title_text="Beta")
    st.plotly_chart(
        _panel_layout(fig_rb, "Rolling beta: BTC return ~ dollar return", show_legend=False),
        use_container_width=True,
    )

# --- Section 4: Regime + vol ---
st.subheader("Dollar regimes & volatility")
st.markdown(
    """
    Split days by whether the **dollar proxy rose or fell over the prior 5 sessions**.
  Average **next-day BTC return** in each regime — a simple conditional study of
    “dollar up week” vs “dollar down week” behaviour.
    """
)

reg_l, reg_r = st.columns([1, 1])

with reg_l:
    st.dataframe(
        regime.style.format(
            {
                "Avg BTC daily return (%)": "{:+.3f}",
                "BTC vol ann. (%)": "{:.1f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

with reg_r:
    fig_vol = go.Figure()
    fig_vol.add_trace(
        go.Scatter(
            x=panel["date"],
            y=panel["btc_vol_ann"],
            name="BTC 21d vol",
            line=dict(color=BTC_COLOR, width=2),
        )
    )
    fig_vol.add_trace(
        go.Scatter(
            x=panel["date"],
            y=panel["dollar_vol_ann"],
            name=f"{DOLLAR_TICKER} 21d vol",
            line=dict(color=BRIGHT_BLUE, width=2),
        )
    )
    fig_vol.update_yaxes(title_text="Ann. vol (%)")
    st.plotly_chart(
        _panel_layout(fig_vol, "Realised volatility (21-day rolling)"),
        use_container_width=True,
    )
