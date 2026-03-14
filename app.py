"""
TwinLens — Digital Twin Predictive Maintenance Platform
NASA CMAPSS FD001 | Databricks Apps compatible
"""

from pathlib import Path

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page config — must be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TwinLens | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants / colour palette
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "data" / "scored_dataset.csv"

RISK_COLOR = {
    "Healthy": "#22c55e",   # green-500
    "Warning": "#f59e0b",   # amber-500
    "Critical": "#ef4444",  # red-500
}

RISK_BG = {
    "Healthy": "rgba(34,197,94,0.15)",
    "Warning": "rgba(245,158,11,0.15)",
    "Critical": "rgba(239,68,68,0.15)",
}

PLOTLY_TEMPLATE = "plotly_dark"
CARD_BG = "#1e293b"          # slate-800
PAGE_BG = "#0f172a"          # slate-900
ACCENT = "#38bdf8"           # sky-400
ACCENT2 = "#818cf8"          # indigo-400

# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* ---------- Base ---------- */
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ---------- KPI card ---------- */
    .kpi-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px 22px;
        text-align: left;
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 700;
        color: #f1f5f9;
        line-height: 1;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 4px;
    }
    .kpi-accent { color: #38bdf8; }
    .kpi-warn   { color: #f59e0b; }
    .kpi-crit   { color: #ef4444; }
    .kpi-ok     { color: #22c55e; }

    /* ---------- Risk badge ---------- */
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
    }
    .badge-Healthy  { background: rgba(34,197,94,0.2);  color: #22c55e; }
    .badge-Warning  { background: rgba(245,158,11,0.2); color: #f59e0b; }
    .badge-Critical { background: rgba(239,68,68,0.2);  color: #ef4444; }

    /* ---------- Action card ---------- */
    .action-card {
        border-radius: 10px;
        padding: 16px 20px;
        margin-top: 8px;
        border-left: 4px solid;
    }
    .action-card-Critical { border-color: #ef4444; background: rgba(239,68,68,0.08); }
    .action-card-Warning  { border-color: #f59e0b; background: rgba(245,158,11,0.08); }
    .action-card-Healthy  { border-color: #22c55e; background: rgba(34,197,94,0.08); }
    .action-title { font-size: 0.78rem; text-transform: uppercase;
                    letter-spacing: 0.07em; color: #94a3b8; margin-bottom: 4px; }
    .action-text  { font-size: 1rem; font-weight: 600; color: #f1f5f9; }

    /* ---------- Section header ---------- */
    .section-header {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #475569;
        margin: 20px 0 8px;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 4px;
    }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] { background: #0f172a; border-right: 1px solid #1e293b; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        st.error(
            f"**scored_dataset.csv not found.**  \n"
            f"Run `python prepare_data.py` first to generate it at `{DATA_FILE}`."
        )
        st.stop()
    df = pd.read_csv(DATA_FILE)
    # Ensure types
    for col in ["engine_id", "cycle", "maintenance_due_cycle"]:
        df[col] = df[col].astype(int)
    for col in ["RUL", "health_score", "failure_probability",
                "fleet_utilization_pct", "estimated_downtime_hours",
                "cost_per_failure", "top_driver_1_score", "top_driver_2_score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def kpi_card(label: str, value: str, sub: str = "", css_class: str = "") -> str:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    val_class = f"kpi-value {css_class}" if css_class else "kpi-value"
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="{val_class}">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )


def risk_badge(band: str) -> str:
    return f'<span class="badge badge-{band}">{band}</span>'


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="font-size:1.4rem;font-weight:800;color:#38bdf8;'
        'letter-spacing:-0.02em;margin-bottom:2px;">⚙️ TwinLens</div>'
        '<div style="font-size:0.72rem;color:#475569;margin-bottom:24px;">'
        'Digital Twin · Predictive Maintenance</div>',
        unsafe_allow_html=True,
    )

    tab_sel = st.radio(
        "Navigation",
        ["Executive View", "Engineer View", "Scenario Planner"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown(
        '<div style="font-size:0.7rem;color:#334155;">'
        'Dataset: NASA CMAPSS FD001<br>'
        'Model: Random Forest Regressor<br>'
        'Theme: Dark / Plotly</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
with st.spinner("Loading fleet data …"):
    df = load_data()

# Latest snapshot per engine
latest = df.sort_values("cycle").groupby("engine_id").last().reset_index()

# ---------------------------------------------------------------------------
# ══════════════════════  TAB 1 — EXECUTIVE VIEW  ══════════════════════════
# ---------------------------------------------------------------------------
if tab_sel == "Executive View":
    st.markdown("## Executive Fleet Overview")
    st.markdown(
        '<div style="color:#64748b;font-size:0.85rem;margin-bottom:20px;">'
        'Real-time fleet health across all monitored turbofan engines · '
        'NASA CMAPSS FD001</div>',
        unsafe_allow_html=True,
    )

    # ---- KPI row ----
    total_engines = latest["engine_id"].nunique()
    n_crit = (latest["risk_band"] == "Critical").sum()
    n_warn = (latest["risk_band"] == "Warning").sum()
    risk_exposure_pct = (n_crit + n_warn) / total_engines * 100
    exp_loss = (latest.loc[latest["risk_band"] == "Critical", "cost_per_failure"].sum()
                + latest.loc[latest["risk_band"] == "Warning", "cost_per_failure"].sum() * 0.5)
    avg_health = latest["health_score"].mean()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(kpi_card("Total Engines", str(total_engines), "Active in fleet"), unsafe_allow_html=True)
    with k2:
        cls2 = "kpi-crit" if risk_exposure_pct > 50 else "kpi-warn" if risk_exposure_pct > 25 else "kpi-ok"
        st.markdown(
            kpi_card("Fleet Risk Exposure", f"{risk_exposure_pct:.1f}%",
                     f"{n_crit} Critical · {n_warn} Warning", cls2),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            kpi_card("Projected Expected Loss", f"${exp_loss:,.0f}",
                     "Critical + 50% Warning exposure", "kpi-crit"),
            unsafe_allow_html=True,
        )
    with k4:
        cls4 = "kpi-ok" if avg_health > 60 else "kpi-warn" if avg_health > 35 else "kpi-crit"
        st.markdown(
            kpi_card("Avg Fleet Health Score", f"{avg_health:.1f}",
                     "0 = failed · 100 = new", cls4),
            unsafe_allow_html=True,
        )

    st.markdown("")  # spacer

    # ---- Heatmap ----
    st.markdown('<div class="section-header">Fleet Health Heatmap</div>', unsafe_allow_html=True)

    # Sample cycles for readability (every 5th cycle, max 50 distinct)
    cycle_sample = sorted(df["cycle"].unique())
    step = max(1, len(cycle_sample) // 50)
    cycle_sample = cycle_sample[::step]

    heat_df = df[df["cycle"].isin(cycle_sample)].pivot_table(
        index="engine_id", columns="cycle", values="health_score", aggfunc="mean"
    )

    fig_heat = go.Figure(
        go.Heatmap(
            z=heat_df.values,
            x=[str(c) for c in heat_df.columns],
            y=[str(e) for e in heat_df.index],
            colorscale=[
                [0.0, "#ef4444"],
                [0.33, "#f59e0b"],
                [0.66, "#22c55e"],
                [1.0, "#86efac"],
            ],
            zmin=0, zmax=100,
            colorbar=dict(title="Health Score", tickfont=dict(color="#94a3b8")),
            hovertemplate="Engine %{y} · Cycle %{x}<br>Health: %{z:.1f}<extra></extra>",
        )
    )
    fig_heat.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=380,
        margin=dict(l=50, r=20, t=20, b=40),
        xaxis=dict(title="Cycle", tickfont=dict(size=9), color="#64748b"),
        yaxis=dict(title="Engine ID", tickfont=dict(size=9), color="#64748b"),
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    # ---- Bottom row: top-5 at-risk table + bar chart ----
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown('<div class="section-header">Top 5 Most At-Risk Engines</div>', unsafe_allow_html=True)
        top5 = latest.nlargest(5, "failure_probability")[
            ["engine_id", "cycle", "RUL", "health_score", "failure_probability", "risk_band"]
        ].copy()

        table_rows = []
        for _, row in top5.iterrows():
            badge = risk_badge(row["risk_band"])
            table_rows.append(
                f"<tr>"
                f"<td style='padding:6px 10px;color:#f1f5f9;font-weight:600;'>Engine {int(row['engine_id'])}</td>"
                f"<td style='padding:6px 10px;color:#94a3b8;'>{int(row['cycle'])}</td>"
                f"<td style='padding:6px 10px;color:#94a3b8;'>{int(row['RUL'])}</td>"
                f"<td style='padding:6px 10px;color:#94a3b8;'>{row['health_score']:.1f}</td>"
                f"<td style='padding:6px 10px;color:#94a3b8;'>{row['failure_probability']:.2f}</td>"
                f"<td style='padding:6px 10px;'>{badge}</td>"
                f"</tr>"
            )

        table_html = (
            "<table style='width:100%;border-collapse:collapse;font-size:0.82rem;'>"
            "<thead><tr style='border-bottom:1px solid #334155;'>"
            "<th style='padding:6px 10px;text-align:left;color:#475569;font-weight:500;'>Engine</th>"
            "<th style='padding:6px 10px;text-align:left;color:#475569;font-weight:500;'>Cycle</th>"
            "<th style='padding:6px 10px;text-align:left;color:#475569;font-weight:500;'>RUL</th>"
            "<th style='padding:6px 10px;text-align:left;color:#475569;font-weight:500;'>Health</th>"
            "<th style='padding:6px 10px;text-align:left;color:#475569;font-weight:500;'>Fail Prob</th>"
            "<th style='padding:6px 10px;text-align:left;color:#475569;font-weight:500;'>Risk</th>"
            "</tr></thead><tbody>"
            + "".join(table_rows)
            + "</tbody></table>"
        )
        st.markdown(table_html, unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="section-header">Expected Loss by Engine (Top 20)</div>', unsafe_allow_html=True)
        top20 = latest.nlargest(20, "failure_probability").copy()
        top20["expected_loss"] = top20["cost_per_failure"] * top20["failure_probability"]
        top20["label"] = top20["engine_id"].astype(str)
        top20 = top20.sort_values("expected_loss", ascending=True)

        fig_bar = go.Figure(
            go.Bar(
                x=top20["expected_loss"],
                y=top20["label"],
                orientation="h",
                marker=dict(
                    color=top20["failure_probability"],
                    colorscale=[[0, "#22c55e"], [0.33, "#f59e0b"], [0.66, "#ef4444"], [1, "#dc2626"]],
                    cmin=0, cmax=1,
                    colorbar=dict(title="Fail Prob", thickness=10, tickfont=dict(size=8, color="#94a3b8")),
                ),
                hovertemplate="Engine %{y}<br>Expected Loss: $%{x:,.0f}<extra></extra>",
            )
        )
        fig_bar.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
            margin=dict(l=10, r=10, t=10, b=30),
            xaxis=dict(title="Expected Loss ($)", tickformat="$,.0f", color="#64748b", tickfont=dict(size=9)),
            yaxis=dict(title="", color="#64748b", tickfont=dict(size=9)),
        )
        st.plotly_chart(fig_bar, use_container_width=True)


# ---------------------------------------------------------------------------
# ══════════════════════  TAB 2 — ENGINEER VIEW  ═══════════════════════════
# ---------------------------------------------------------------------------
elif tab_sel == "Engineer View":
    st.markdown("## Engineer Drill-Down")

    # ---- Engine selector (sidebar-style row) ----
    all_engines = sorted(df["engine_id"].unique())
    sel_engine = st.selectbox(
        "Select Engine",
        all_engines,
        format_func=lambda e: f"Engine {e}",
        index=0,
    )

    eng_df = df[df["engine_id"] == sel_engine].sort_values("cycle").reset_index(drop=True)
    eng_latest = eng_df.iloc[-1]

    # ---- KPI row ----
    k1, k2, k3, k4 = st.columns(4)
    rb = eng_latest["risk_band"]
    with k1:
        cls = "kpi-ok" if eng_latest["health_score"] > 60 else "kpi-warn" if eng_latest["health_score"] > 35 else "kpi-crit"
        st.markdown(
            kpi_card("Health Score", f"{eng_latest['health_score']:.1f}",
                     f"Risk: {rb}", cls),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            kpi_card("Remaining Useful Life", f"{int(eng_latest['RUL'])} cycles",
                     f"Maintenance due: cycle {int(eng_latest['maintenance_due_cycle'])}",
                     "kpi-accent"),
            unsafe_allow_html=True,
        )
    with k3:
        cls3 = "kpi-crit" if eng_latest["failure_probability"] >= 0.66 else \
               "kpi-warn" if eng_latest["failure_probability"] >= 0.33 else "kpi-ok"
        st.markdown(
            kpi_card("Failure Probability", f"{eng_latest['failure_probability']:.1%}",
                     "As of latest cycle", cls3),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            kpi_card("Fleet Utilization", f"{eng_latest['fleet_utilization_pct']:.1f}%",
                     "Cycles remaining / expected life", "kpi-accent"),
            unsafe_allow_html=True,
        )

    st.markdown("")

    # ---- Main charts row ----
    col_main, col_gauge = st.columns([3, 1])

    with col_main:
        # Sensor multi-select
        st.markdown('<div class="section-header">Sensor Time Series</div>', unsafe_allow_html=True)
        sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
        default_sensors = ["sensor_2", "sensor_3", "sensor_4"]
        selected_sensors = st.multiselect(
            "Sensors to plot",
            sensor_cols,
            default=[s for s in default_sensors if s in sensor_cols],
            label_visibility="collapsed",
        )

        if selected_sensors:
            fig_sensor = go.Figure()
            colors = px.colors.qualitative.Plotly
            for i, sc in enumerate(selected_sensors):
                fig_sensor.add_trace(
                    go.Scatter(
                        x=eng_df["cycle"],
                        y=eng_df[sc],
                        name=sc,
                        mode="lines",
                        line=dict(color=colors[i % len(colors)], width=1.5),
                        hovertemplate=f"{sc}: %{{y:.3f}}<extra></extra>",
                    )
                )
            fig_sensor.update_layout(
                template=PLOTLY_TEMPLATE,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=260,
                margin=dict(l=10, r=10, t=10, b=30),
                legend=dict(orientation="h", y=1.08, font=dict(size=10)),
                xaxis=dict(title="Cycle", color="#64748b", tickfont=dict(size=9)),
                yaxis=dict(title="Value", color="#64748b", tickfont=dict(size=9)),
            )
            st.plotly_chart(fig_sensor, use_container_width=True)
        else:
            st.info("Select at least one sensor above.")

    with col_gauge:
        st.markdown('<div class="section-header">Failure Probability</div>', unsafe_allow_html=True)
        fp = float(eng_latest["failure_probability"])
        gauge_color = RISK_COLOR[rb]

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=fp * 100,
                number=dict(suffix="%", font=dict(size=28, color="#f1f5f9")),
                gauge=dict(
                    axis=dict(range=[0, 100], tickfont=dict(size=9, color="#64748b")),
                    bar=dict(color=gauge_color),
                    bgcolor="#1e293b",
                    bordercolor="#334155",
                    steps=[
                        dict(range=[0, 33],   color="#0f172a"),
                        dict(range=[33, 66],  color="#0f172a"),
                        dict(range=[66, 100], color="#0f172a"),
                    ],
                    threshold=dict(
                        line=dict(color=gauge_color, width=3),
                        thickness=0.8,
                        value=fp * 100,
                    ),
                ),
            )
        )
        fig_gauge.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=220,
            margin=dict(l=10, r=10, t=30, b=0),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        band_color = RISK_COLOR[rb]
        st.markdown(
            f'<div style="text-align:center;font-size:0.85rem;'
            f'font-weight:700;color:{band_color};">{rb}</div>',
            unsafe_allow_html=True,
        )

    # ---- Health score over time + Top drivers ----
    col_health, col_drivers = st.columns([2, 1])

    with col_health:
        st.markdown('<div class="section-header">Health Score Over Cycles</div>', unsafe_allow_html=True)
        fig_health = go.Figure()
        fig_health.add_trace(
            go.Scatter(
                x=eng_df["cycle"],
                y=eng_df["health_score"],
                mode="lines",
                fill="tozeroy",
                line=dict(color=ACCENT, width=2),
                fillcolor="rgba(56,189,248,0.08)",
                hovertemplate="Cycle %{x}<br>Health: %{y:.1f}<extra></extra>",
            )
        )
        # Risk band threshold lines
        fig_health.add_hline(y=33, line_dash="dot", line_color="#ef4444",
                             annotation_text="Critical threshold", annotation_font_size=9,
                             annotation_font_color="#ef4444")
        fig_health.add_hline(y=66, line_dash="dot", line_color="#f59e0b",
                             annotation_text="Warning threshold", annotation_font_size=9,
                             annotation_font_color="#f59e0b")
        fig_health.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=230,
            margin=dict(l=10, r=10, t=10, b=30),
            xaxis=dict(title="Cycle", color="#64748b", tickfont=dict(size=9)),
            yaxis=dict(title="Health Score (0–100)", color="#64748b", tickfont=dict(size=9),
                       range=[0, 105]),
            showlegend=False,
        )
        st.plotly_chart(fig_health, use_container_width=True)

    with col_drivers:
        st.markdown('<div class="section-header">Top Contributing Signals</div>', unsafe_allow_html=True)
        d1 = eng_latest["top_driver_1"]
        d2 = eng_latest["top_driver_2"]
        s1 = float(eng_latest["top_driver_1_score"])
        s2 = float(eng_latest["top_driver_2_score"])

        fig_drivers = go.Figure(
            go.Bar(
                x=[s1, s2],
                y=[d1, d2],
                orientation="h",
                marker=dict(color=[RISK_COLOR[rb], ACCENT2]),
                hovertemplate="%{y}: %{x:.2f} σ<extra></extra>",
                text=[f"{s1:.2f} σ", f"{s2:.2f} σ"],
                textposition="inside",
                textfont=dict(size=10, color="#fff"),
            )
        )
        fig_drivers.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=200,
            margin=dict(l=10, r=10, t=10, b=30),
            xaxis=dict(title="Abs. Z-Score (σ)", color="#64748b", tickfont=dict(size=9)),
            yaxis=dict(color="#94a3b8", tickfont=dict(size=10)),
            showlegend=False,
        )
        st.plotly_chart(fig_drivers, use_container_width=True)

    # ---- Recommended action ----
    action = eng_latest["recommended_action"]
    st.markdown(
        f'<div class="action-card action-card-{rb}">'
        f'<div class="action-title">Recommended Maintenance Action</div>'
        f'<div class="action-text">{action}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# ══════════════════════  TAB 3 — SCENARIO PLANNER  ════════════════════════
# ---------------------------------------------------------------------------
elif tab_sel == "Scenario Planner":
    st.markdown("## Scenario Planner")
    st.markdown(
        '<div style="color:#64748b;font-size:0.85rem;margin-bottom:20px;">'
        'Adjust cost and alert parameters to explore intervention scenarios live.</div>',
        unsafe_allow_html=True,
    )

    # ---- Control sliders ----
    ctl1, ctl2 = st.columns(2)
    with ctl1:
        cost_per_failure_input = st.slider(
            "Cost per Failure ($)",
            min_value=50_000,
            max_value=1_000_000,
            value=250_000,
            step=10_000,
            format="$%d",
        )
    with ctl2:
        alert_threshold_pct = st.slider(
            "Alert Threshold — Failure Probability (%)",
            min_value=10,
            max_value=90,
            value=33,
            step=1,
            format="%d%%",
        )

    alert_threshold = alert_threshold_pct / 100.0

    # ---- Live recomputation ----
    triggered = latest[latest["failure_probability"] >= alert_threshold].copy()
    triggered["expected_loss"] = triggered["failure_probability"] * cost_per_failure_input
    total_expected_loss = triggered["expected_loss"].sum()

    # Baseline: no action → all critical + warning engines fail
    baseline_triggered = latest[latest["failure_probability"] >= HEALTHY_MAX].copy()
    baseline_loss = (baseline_triggered["failure_probability"] * cost_per_failure_input).sum()

    cost_savings = baseline_loss - total_expected_loss
    n_triggered = len(triggered)

    # ---- KPI row ----
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            kpi_card("Engines Triggered", str(n_triggered),
                     f"Above {alert_threshold_pct}% threshold", "kpi-warn"),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            kpi_card("Total Expected Loss", f"${total_expected_loss:,.0f}",
                     "At current threshold", "kpi-crit"),
            unsafe_allow_html=True,
        )
    with k3:
        cls3 = "kpi-ok" if cost_savings > 0 else "kpi-crit"
        st.markdown(
            kpi_card("Cost Savings vs. No Action", f"${cost_savings:,.0f}",
                     "vs. 33% baseline threshold", cls3),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            kpi_card("Cost per Failure (Slider)", f"${cost_per_failure_input:,.0f}",
                     "User-defined scenario value", "kpi-accent"),
            unsafe_allow_html=True,
        )

    st.markdown("")

    # ---- Scenario chart ----
    st.markdown('<div class="section-header">Expected Loss Distribution — Triggered Engines</div>', unsafe_allow_html=True)

    if n_triggered > 0:
        trig_plot = triggered.sort_values("expected_loss", ascending=False).head(30)
        fig_scenario = go.Figure()

        # Colour bars by risk band
        bar_colors = [RISK_COLOR.get(r, ACCENT) for r in trig_plot["risk_band"]]
        fig_scenario.add_trace(
            go.Bar(
                x=trig_plot["engine_id"].astype(str),
                y=trig_plot["expected_loss"],
                marker_color=bar_colors,
                hovertemplate="Engine %{x}<br>Expected Loss: $%{y:,.0f}<extra></extra>",
            )
        )
        fig_scenario.add_hline(
            y=total_expected_loss / max(n_triggered, 1),
            line_dash="dot", line_color="#38bdf8",
            annotation_text="Avg per engine",
            annotation_font_color="#38bdf8",
            annotation_font_size=10,
        )
        fig_scenario.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=320,
            margin=dict(l=10, r=10, t=10, b=40),
            xaxis=dict(title="Engine ID", color="#64748b", tickfont=dict(size=9)),
            yaxis=dict(title="Expected Loss ($)", tickformat="$,.0f",
                       color="#64748b", tickfont=dict(size=9)),
            showlegend=False,
        )
        st.plotly_chart(fig_scenario, use_container_width=True)
    else:
        st.info("No engines triggered at the current threshold. Lower the alert threshold to see results.")

    # ---- Affected engines table ----
    st.markdown('<div class="section-header">Affected Engines — Detail</div>', unsafe_allow_html=True)

    if n_triggered > 0:
        disp = triggered[
            ["engine_id", "cycle", "RUL", "health_score",
             "failure_probability", "risk_band", "expected_loss", "recommended_action"]
        ].copy()
        disp = disp.sort_values("failure_probability", ascending=False).reset_index(drop=True)
        disp["failure_probability"] = disp["failure_probability"].map("{:.1%}".format)
        disp["health_score"] = disp["health_score"].map("{:.1f}".format)
        disp["expected_loss"] = disp["expected_loss"].map("${:,.0f}".format)
        disp["RUL"] = disp["RUL"].astype(int)

        table_rows = []
        for _, row in disp.iterrows():
            badge = risk_badge(row["risk_band"])
            table_rows.append(
                f"<tr style='border-bottom:1px solid #1e293b;'>"
                f"<td style='padding:7px 10px;color:#f1f5f9;font-weight:600;'>Engine {int(row['engine_id'])}</td>"
                f"<td style='padding:7px 10px;color:#94a3b8;'>{int(row['cycle'])}</td>"
                f"<td style='padding:7px 10px;color:#94a3b8;'>{row['RUL']}</td>"
                f"<td style='padding:7px 10px;color:#94a3b8;'>{row['health_score']}</td>"
                f"<td style='padding:7px 10px;color:#94a3b8;'>{row['failure_probability']}</td>"
                f"<td style='padding:7px 10px;'>{badge}</td>"
                f"<td style='padding:7px 10px;color:#22c55e;font-weight:600;'>{row['expected_loss']}</td>"
                f"<td style='padding:7px 10px;color:#94a3b8;font-size:0.78rem;'>{row['recommended_action']}</td>"
                f"</tr>"
            )

        table_html = (
            "<div style='overflow-x:auto;'>"
            "<table style='width:100%;border-collapse:collapse;font-size:0.82rem;'>"
            "<thead><tr style='border-bottom:1px solid #334155;'>"
            + "".join(
                f"<th style='padding:7px 10px;text-align:left;color:#475569;font-weight:500;'>{h}</th>"
                for h in ["Engine", "Cycle", "RUL", "Health", "Fail Prob", "Risk", "Exp. Loss", "Action"]
            )
            + "</tr></thead><tbody>"
            + "".join(table_rows)
            + "</tbody></table></div>"
        )
        st.markdown(table_html, unsafe_allow_html=True)
    else:
        st.info("Adjust the threshold slider to trigger engines.")
