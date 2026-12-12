import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from fraudae.explain import error_contributions, top_reasons

RES = Path("results")

st.set_page_config(
    page_title="FraudAE · Overview",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        color-scheme: light;
    }
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: #111827;
    }
    .stApp {
        background-color: #f4f5f7 !important;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2.25rem !important;
    }
    [data-testid="stHeaderActionElements"] {
        display: none !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e5e7eb !important;
        min-width: 295px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
        height: 2.25rem !important;
        min-height: 2.25rem !important;
        padding: 0.4rem 1rem 0 1rem !important;
        margin-bottom: 0 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        padding-top: 0.25rem !important;
        padding-left: 1.25rem !important;
        padding-right: 1.25rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] h3:first-child {
        margin-top: 0 !important;
        padding-top: 0 !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #111827 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #6b7280 !important;
        font-size: 0.78rem !important;
        line-height: 1.4 !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="input"],
    section[data-testid="stSidebar"] div[data-baseweb="base-input"] {
        background-color: #f9fafb !important;
        border: 1px solid #d1d5db !important;
        border-radius: 10px !important;
    }
    section[data-testid="stSidebar"] input {
        color: #111827 !important;
        -webkit-text-fill-color: #111827 !important;
        background-color: transparent !important;
    }
    section[data-testid="stSidebar"] input::placeholder {
        color: #9ca3af !important;
        -webkit-text-fill-color: #9ca3af !important;
    }
    section[data-testid="stSidebar"] [data-testid="stNumberInputStepDown"],
    section[data-testid="stSidebar"] [data-testid="stNumberInputStepUp"] {
        background-color: #f3f4f6 !important;
        color: #111827 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label,
    section[data-testid="stSidebar"] [data-testid="stRadio"] label * {
        padding: 0.12rem 0 !important;
        opacity: 1 !important;
        color: #1f2937 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] p {
        color: #1f2937 !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButtonGroup"] {
        display: grid !important;
        grid-template-columns: repeat(4, minmax(0, 1fr)) !important;
        gap: 0.3rem !important;
        width: 100% !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button {
        padding: 0.32rem 0.2rem !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        border: 1px solid #d1d5db !important;
        background: #ffffff !important;
        color: #374151 !important;
        min-height: 32px !important;
        min-width: 0 !important;
        white-space: nowrap !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-checked="true"],
    section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[data-selected="true"] {
        background: #18181b !important;
        border-color: #18181b !important;
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-checked="true"] *,
    section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[data-selected="true"] * {
        color: #ffffff !important;
    }
    [data-testid="stMainBlockContainer"],
    .main .block-container {
        padding-top: 1.9rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2.2rem !important;
        padding-right: 2.2rem !important;
        max-width: 1380px;
    }
    .mono {
        font-family: 'JetBrains Mono', ui-monospace, monospace !important;
        font-variant-numeric: tabular-nums;
    }
    .topbar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: 1rem;
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        font-weight: 700;
        font-size: 1.1rem;
        color: #111827;
        letter-spacing: -0.02em;
    }
    .brand-mark {
        width: 28px;
        height: 28px;
        border-radius: 8px;
        background: linear-gradient(135deg, #2563eb, #60a5fa);
        color: #ffffff;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.88rem;
        font-weight: 700;
        box-shadow: 0 2px 6px rgba(37, 99, 235, 0.25);
    }
    .meta-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
    }
    .z-pill {
        font-size: 0.76rem;
        font-weight: 500;
        padding: 0.3rem 0.72rem;
        border-radius: 999px;
        background: #ffffff;
        border: 1px solid #e5e7eb;
        color: #374151;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .page-head {
        margin-bottom: 1.15rem;
    }
    .z-title {
        font-size: 2.05rem;
        font-weight: 700;
        color: #111827;
        letter-spacing: -0.03em;
        line-height: 1.12;
        margin: 0;
    }
    .z-sub {
        color: #6b7280;
        font-size: 0.9rem;
        margin-top: 0.3rem;
    }
    .kpi-bento {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr)) 1.38fr;
        gap: 1rem;
        align-items: stretch;
        margin-bottom: 1.25rem;
    }
    @media (max-width: 1050px) {
        .kpi-bento { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .z-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 18px;
        padding: 1.15rem 1.3rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 146px;
    }
    .z-card-label {
        font-size: 0.84rem;
        font-weight: 600;
        color: #4b5563;
    }
    .z-card-row {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        flex-wrap: wrap;
        margin: 0.45rem 0;
    }
    .z-card-big {
        font-size: 2.1rem;
        font-weight: 700;
        color: #111827;
        letter-spacing: -0.03em;
        line-height: 1.05;
        font-variant-numeric: tabular-nums;
    }
    .z-badge-green {
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.2rem 0.56rem;
        border-radius: 999px;
        background: #dcfce7;
        color: #15803d;
        white-space: nowrap;
    }
    .z-badge-rose {
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.2rem 0.56rem;
        border-radius: 999px;
        background: #ffe4e6;
        color: #be123c;
        white-space: nowrap;
    }
    .z-badge-blue {
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.2rem 0.56rem;
        border-radius: 999px;
        background: #dbeafe;
        color: #1d4ed8;
        white-space: nowrap;
    }
    .z-card-foot {
        font-size: 0.8rem;
        color: #6b7280;
    }
    .z-insight {
        background: linear-gradient(135deg, #2563eb 0%, #5b8fd9 45%, #d6a48e 80%, #e07a5f 100%);
        border-radius: 18px;
        padding: 1.15rem 1.35rem;
        color: #ffffff;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.14);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 146px;
    }
    .z-insight-tag {
        display: inline-block;
        width: fit-content;
        font-size: 0.73rem;
        font-weight: 600;
        padding: 0.22rem 0.62rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.22);
        color: #ffffff;
    }
    .z-insight-num {
        font-size: 2.05rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        line-height: 1.08;
        color: #ffffff;
        margin: 0.35rem 0 0.25rem 0;
        font-variant-numeric: tabular-nums;
    }
    .z-insight-text {
        font-size: 0.82rem;
        line-height: 1.42;
        color: rgba(255, 255, 255, 0.94);
    }
    .z-section-title {
        font-size: 1.22rem;
        font-weight: 700;
        color: #111827;
        letter-spacing: -0.02em;
        margin: 1.1rem 0 0.45rem 0;
    }
    .tx-banner {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 1rem 1.25rem;
        margin: 0.6rem 0 1rem 0;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .tx-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 1.75rem;
        align-items: center;
    }
    .tx-stat-label {
        font-size: 0.7rem;
        font-weight: 600;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.15rem;
    }
    .tx-stat-val {
        font-size: 1.02rem;
        font-weight: 700;
        color: #111827;
        font-variant-numeric: tabular-nums;
    }
    .prog-row {
        margin-top: 0.75rem;
    }
    .prog-head {
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        color: #374151;
        margin-bottom: 0.28rem;
        font-weight: 600;
    }
    .prog-track {
        height: 8px;
        border-radius: 999px;
        background: #f1f5f9;
        overflow: hidden;
    }
    .prog-fill {
        height: 100%;
        border-radius: 999px;
    }
    div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
        background: #ffffff !important;
        border: 1px solid #e5e7eb !important;
        border-radius: 999px !important;
        padding: 4px !important;
        gap: 0.25rem !important;
        width: fit-content !important;
        margin-bottom: 0.9rem !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
    }
    div[data-testid="stTabs"] div[data-baseweb="tab-highlight"],
    div[data-testid="stTabs"] div[data-baseweb="tab-border"] {
        display: none !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        border-radius: 999px !important;
        padding: 0.42rem 1rem !important;
        border: none !important;
        background: transparent !important;
        height: auto !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"] p {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 0.86rem !important;
        font-weight: 600 !important;
        color: #4b5563 !important;
        margin: 0 !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
        background: #18181b !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] p {
        color: #ffffff !important;
    }
    [data-testid="stSelectbox"] label p {
        color: #374151 !important;
        font-weight: 600 !important;
        font-size: 0.84rem !important;
    }
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        border: 1px solid #d1d5db !important;
        border-radius: 12px !important;
        color: #111827 !important;
    }
    [data-testid="stSelectbox"] div[data-baseweb="select"] span {
        color: #111827 !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff !important;
        border-color: #e5e7eb !important;
        border-radius: 16px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load():
    meta = json.loads((RES / "metrics.json").read_text())
    z = np.load(RES / "dashboard_data.npz")
    return meta, {k: z[k] for k in z.files}


def format_clock(sec: float) -> str:
    day = int(sec // 86400) + 1
    rem = int(sec % 86400)
    return f"D{day} {rem // 3600:02d}:{(rem % 3600) // 60:02d}:{rem % 60:02d}"


def compact_reason(reasons: list[dict]) -> str:
    return " · ".join(
        f"{r['feature']} {'↑' if r['direction'] == 'higher' else '↓'} {r['share']:.0%}"
        for r in reasons
    )


def _style_ratio(v: object) -> str:
    val_num = float(v) if isinstance(v, (int, float, np.number)) else 0.0
    if val_num >= 20:
        return "color: #be123c; background-color: #fff1f2;"
    if val_num >= 10:
        return "color: #b45309;"
    return "color: #475569;"


def on_preset_change():
    choice = st.session_state.get("preset_choice")
    mapping = {"99.9": 99.9, "99.5": 99.5, "98.5": 98.5, "95.0": 95.0}
    if choice in mapping:
        st.session_state["pct_slider"] = mapping[choice]


if not (RES / "metrics.json").exists():
    st.error("No results found. Run `python run_pipeline.py --data data/creditcard.csv` first.")
    st.stop()

meta, z = load()
feats, y = meta["features"], z["y"]
val, test = z["val_Autoencoder"], z["test_Autoencoder"]

if "pct_slider" not in st.session_state:
    st.session_state["pct_slider"] = float(meta["percentile"])

with st.sidebar:
    st.markdown("### Alert Budget")
    pct = st.slider(
        "Validation percentile cutoff",
        90.0,
        99.99,
        step=0.01,
        key="pct_slider",
        help="Flags transactions above this percentile of unlabeled validation errors.",
    )
    st.caption(f"Expected alert rate: ~{100 - pct:.2f}% ({(100 - pct) * 100:.0f} per 10k txns)")

    st.markdown(
        '<div style="font-size:0.82rem;font-weight:600;color:#374151;margin:0.25rem 0 0.3rem 0;">Quick presets (%)</div>',
        unsafe_allow_html=True,
    )
    st.segmented_control(
        "Quick presets (%)",
        ["99.9", "99.5", "98.5", "95.0"],
        key="preset_choice",
        on_change=on_preset_change,
        label_visibility="collapsed",
        width="stretch",
    )

    st.divider()
    st.markdown("### Queue Filters")
    label_filter = st.radio(
        "Evaluation label",
        ["All flagged", "FRAUD only", "Normal only"],
    )
    min_amount = st.number_input("Minimum amount ($)", min_value=0.0, value=0.0, step=50.0)
    feature_query = st.text_input("Search driver or row", placeholder="e.g. V14, V28, 46926")

thr = float(np.percentile(val, pct))
flag = test > thr
tp = int((flag & (y == 1)).sum())
fp = int((flag & (y == 0)).sum())
fn = int((~flag & (y == 1)).sum())
prec = tp / (tp + fp) if tp + fp else 0.0
rec = tp / (tp + fn) if tp + fn else 0.0
f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

if meta["data"] == "synthetic":
    st.warning("Displaying results from synthetic stand-in data rather than Kaggle creditcard.csv.")

train_scope = "Normal-only train" if meta["train_on"] == "normal" else "Label-free train"
ae_rep = meta["report"]["Autoencoder"]

st.markdown(
    f"""
    <div class="topbar">
        <div class="brand">
            <span class="brand-mark">◈</span>
            <span>fraudae</span>
        </div>
        <div class="meta-pills">
            <span class="z-pill">{meta['data']}</span>
            <span class="z-pill">{meta['backend']} backend</span>
            <span class="z-pill">{train_scope}</span>
            <span class="z-pill">{len(test):,} test txns</span>
        </div>
    </div>
    <div class="page-head">
        <div class="z-title">Overview</div>
        <div class="z-sub">Unsupervised autoencoder anomaly scoring with label-free validation thresholding.</div>
    </div>
    <div class="kpi-bento">
        <div class="z-card">
            <div class="z-card-label">Flagged Queue</div>
            <div class="z-card-row">
                <div class="z-card-big" style="color:#1e40af;">{int(flag.sum()):,}</div>
                <span class="z-badge-blue">{flag.mean():.2%}</span>
            </div>
            <div class="z-card-foot">of {len(test):,} test transactions</div>
        </div>
        <div class="z-card">
            <div class="z-card-label">Fraud Caught</div>
            <div class="z-card-row">
                <div class="z-card-big" style="color:#047857;">{tp}<span style="color:#94a3b8;font-weight:500;font-size:1.5rem;">/{int(y.sum())}</span></div>
                <span class="z-badge-green">{rec:.1%} recall</span>
            </div>
            <div class="z-card-foot">{fn} missed at p{pct:.2f}</div>
        </div>
        <div class="z-card">
            <div class="z-card-label">Precision</div>
            <div class="z-card-row">
                <div class="z-card-big" style="color:#b45309;">{prec:.1%}</div>
                <span class="z-badge-rose">{fp:,} FP</span>
            </div>
            <div class="z-card-foot">Cutoff {thr:.3f} · F1 {f1:.3f}</div>
        </div>
        <div class="z-insight">
            <div class="z-insight-tag">Model Insight</div>
            <div class="z-insight-num">{ae_rep['roc_auc']:.3f} ROC-AUC</div>
            <div class="z-insight-text">
                Catches {tp} of {int(y.sum())} frauds while limiting review to {flag.mean():.2%} of volume.
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_queue, tab_models, tab_budget = st.tabs(
    ["Flagged Queue", "Model Comparison", "Threshold Trade-off"]
)

with tab_queue:
    idx = np.where(flag)[0]
    idx = idx[np.argsort(test[idx])[::-1]]

    if len(idx) == 0:
        st.info("No transactions exceed the current error cutoff. Lower the percentile slider to inspect alerts.")
    else:
        reasons_all = top_reasons(z["x_scaled"][idx], z["x_recon"][idx], feats, k=3)
        summary_strings = [compact_reason(r) for r in reasons_all]

        mask = np.ones(len(idx), dtype=bool)
        if label_filter == "FRAUD only":
            mask &= y[idx] == 1
        elif label_filter == "Normal only":
            mask &= y[idx] == 0
        if min_amount > 0:
            mask &= z["amount"][idx] >= min_amount
        if feature_query.strip():
            q = feature_query.strip().lower()
            mask &= np.array([q in s.lower() or q in str(i) for i, s in zip(idx, summary_strings)])

        filtered_idx = [int(i) for i in idx[mask]]
        filtered_reasons = [s for s, keep in zip(summary_strings, mask) if keep]

        st.caption(
            f"Showing {len(filtered_idx):,} of {len(idx):,} flagged rows · Click a row or search below (type FRAUD, normal, row ID, or amount)."
        )

        if not filtered_idx:
            st.warning("No flagged transactions match the active sidebar filters.")
        else:
            table = pd.DataFrame(
                {
                    "row": filtered_idx,
                    "clock": [format_clock(z["time"][i]) for i in filtered_idx],
                    "amount": z["amount"][filtered_idx].round(2),
                    "error": test[filtered_idx].round(3),
                    "ratio": (test[filtered_idx] / thr).round(1),
                    "why": filtered_reasons,
                    "label": np.where(y[filtered_idx] == 1, "FRAUD", "normal"),
                }
            )

            styled_table = (
                table.style
                .map(lambda _: "color: #64748b;", subset=["row", "clock"])
                .map(lambda _: "color: #0f766e;", subset=["amount"])
                .map(lambda _: "color: #1d4ed8;", subset=["error"])
                .map(_style_ratio, subset=["ratio"])
                .map(lambda _: "color: #334155;", subset=["why"])
                .map(
                    lambda v: (
                        "color: #be123c; background-color: #ffe4e6;"
                        if v == "FRAUD"
                        else "color: #64748b;"
                    ),
                    subset=["label"],
                )
            )

            table_event = st.dataframe(
                styled_table,
                width="stretch",
                hide_index=True,
                height=340,
                key="queue_table",
                on_select="rerun",
                selection_mode="single-row",
                column_config={
                    "row": st.column_config.NumberColumn("Row", width="small", format="%d"),
                    "clock": st.column_config.TextColumn("Time", width="small"),
                    "amount": st.column_config.NumberColumn("Amount", width="small", format="$%,.2f"),
                    "error": st.column_config.NumberColumn("Error", width="small", format="%.2f"),
                    "ratio": st.column_config.NumberColumn("× Cutoff", width="small", format="%.1f×"),
                    "why": st.column_config.TextColumn("Top Anomaly Drivers", width="large"),
                    "label": st.column_config.TextColumn("Eval Label", width="small"),
                },
            )

            sel_rows = (
                list(table_event.selection.rows)
                if table_event is not None and hasattr(table_event, "selection")
                else []
            )
            if sel_rows and sel_rows != st.session_state.get("_last_table_sel"):
                st.session_state["_last_table_sel"] = sel_rows
                if sel_rows[0] < len(filtered_idx):
                    st.session_state["row_picker"] = filtered_idx[sel_rows[0]]

            if st.session_state.get("row_picker") not in filtered_idx:
                st.session_state["row_picker"] = filtered_idx[0]

            st.markdown('<div class="z-section-title">Inspect Transaction</div>', unsafe_allow_html=True)
            pick = st.selectbox(
                "Select row (type FRAUD, normal, row ID, or amount)",
                filtered_idx,
                key="row_picker",
                format_func=lambda i: (
                    f"Row {i} | {'FRAUD' if y[i] == 1 else 'normal'} | "
                    f"${z['amount'][i]:,.2f} | err {test[i]:.2f} ({test[i] / thr:.1f}×)"
                ),
            )

            xs = z["x_scaled"][pick : pick + 1]
            xr = z["x_recon"][pick : pick + 1]
            share = error_contributions(xs, xr)[0]
            is_fraud = y[pick] == 1
            badge = (
                '<span class="z-badge-rose">EVAL: FRAUD</span>'
                if is_fraud
                else '<span class="z-badge-green">EVAL: NORMAL</span>'
            )

            st.markdown(
                f"""
                <div class="tx-banner">
                    <div class="tx-meta">
                        <div><div class="tx-stat-label">Row ID</div><div class="tx-stat-val">#{pick}</div></div>
                        <div><div class="tx-stat-label">Timestamp</div><div class="tx-stat-val">{format_clock(z['time'][pick])}</div></div>
                        <div><div class="tx-stat-label">Amount</div><div class="tx-stat-val">${z['amount'][pick]:,.2f}</div></div>
                        <div><div class="tx-stat-label">Recon Error</div><div class="tx-stat-val">{test[pick]:.3f}</div></div>
                        <div><div class="tx-stat-label">Severity</div><div class="tx-stat-val">{test[pick] / thr:.1f}× cutoff</div></div>
                    </div>
                    <div>{badge}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            top10 = np.argsort(share)[::-1][:10]
            attr_df = pd.DataFrame(
                {
                    "feature": [feats[j] for j in top10],
                    "share_pct": share[top10] * 100.0,
                    "observed": xs[0, top10],
                    "expected": xr[0, top10],
                    "direction": [
                        "Higher than expected" if xs[0, j] > xr[0, j] else "Lower than expected"
                        for j in top10
                    ],
                }
            )

            left_col, right_col = st.columns([1.05, 1.0], gap="large")
            with left_col:
                with st.container(border=True):
                    st.markdown("**Reconstruction error share (top 10 features)**")
                    bar = (
                        alt.Chart(attr_df)
                        .mark_bar(cornerRadiusEnd=5)
                        .encode(
                            x=alt.X("share_pct:Q", title="Share of squared error (%)"),
                            y=alt.Y("feature:N", sort="-x", title=None),
                            color=alt.Color(
                                "direction:N",
                                scale=alt.Scale(
                                    domain=["Higher than expected", "Lower than expected"],
                                    range=["#f43f5e", "#2563eb"],
                                ),
                                legend=alt.Legend(orient="bottom", title=None),
                            ),
                            tooltip=[
                                alt.Tooltip("feature:N", title="Feature"),
                                alt.Tooltip("share_pct:Q", title="Error Share %", format=".1f"),
                                alt.Tooltip("observed:Q", title="Observed (z)", format=".2f"),
                                alt.Tooltip("expected:Q", title="Expected (z)", format=".2f"),
                                alt.Tooltip("direction:N", title="Direction"),
                            ],
                        )
                        .properties(height=290)
                        .configure_view(stroke=None)
                        .configure_axis(gridColor="#f1f5f9", labelColor="#4b5563", titleColor="#6b7280")
                    )
                    st.altair_chart(bar, width="stretch")

            with right_col:
                with st.container(border=True):
                    st.markdown("**Observed vs. expected profile (standardized units)**")
                    top8_df = attr_df.head(8)
                    rule = (
                        alt.Chart(top8_df)
                        .mark_rule(strokeWidth=2.5, color="#cbd5e1")
                        .encode(
                            y=alt.Y("feature:N", sort=list(top8_df["feature"]), title=None),
                            x=alt.X("expected:Q", title="Standardized value (z-score)"),
                            x2="observed:Q",
                        )
                    )
                    melted = top8_df.melt(
                        id_vars=["feature", "share_pct"],
                        value_vars=["expected", "observed"],
                        var_name="series",
                        value_name="value",
                    )
                    pts = (
                        alt.Chart(melted)
                        .mark_circle(size=95)
                        .encode(
                            y=alt.Y("feature:N", sort=list(top8_df["feature"]), title=None),
                            x="value:Q",
                            color=alt.Color(
                                "series:N",
                                scale=alt.Scale(
                                    domain=["expected", "observed"],
                                    range=["#94a3b8", "#f43f5e"],
                                ),
                                legend=alt.Legend(orient="bottom", title=None),
                            ),
                            tooltip=[
                                alt.Tooltip("feature:N", title="Feature"),
                                alt.Tooltip("series:N", title="Series"),
                                alt.Tooltip("value:Q", title="Value (z)", format=".2f"),
                                alt.Tooltip("share_pct:Q", title="Error Share %", format=".1f"),
                            ],
                        )
                    )
                    st.altair_chart(
                        (rule + pts)
                        .properties(height=290)
                        .configure_view(stroke=None)
                        .configure_axis(gridColor="#f1f5f9", labelColor="#4b5563", titleColor="#6b7280"),
                        width="stretch",
                    )

            attr_styled = (
                attr_df.head(6)[["feature", "observed", "expected", "share_pct", "direction"]]
                .style
                .map(lambda _: "color: #111827;", subset=["feature"])
                .map(lambda _: "color: #be123c;", subset=["observed"])
                .map(lambda _: "color: #64748b;", subset=["expected"])
                .map(lambda _: "color: #1d4ed8;", subset=["share_pct"])
                .map(
                    lambda v: "color: #be123c;" if "Higher" in str(v) else "color: #2563eb;",
                    subset=["direction"],
                )
            )

            st.dataframe(
                attr_styled,
                hide_index=True,
                width="stretch",
                column_config={
                    "feature": st.column_config.TextColumn("Feature"),
                    "observed": st.column_config.NumberColumn("Observed (z)", format="%.2f"),
                    "expected": st.column_config.NumberColumn("Expected (z)", format="%.2f"),
                    "share_pct": st.column_config.NumberColumn("Error Share", format="%.1f%%"),
                    "direction": st.column_config.TextColumn("Deviation"),
                },
            )

with tab_models:
    st.caption(
        f"All detectors calibrated identically: threshold = {meta['percentile']}th percentile of unlabeled validation scores."
    )
    rep = pd.DataFrame(
        {
            k: {m: v[m] for m in ("precision", "recall", "f1", "caught", "flagged", "pr_auc", "roc_auc")}
            for k, v in meta["report"].items()
        }
    ).T.reset_index(names="model")

    col_m1, col_m2 = st.columns([1.45, 1.0], gap="large")
    with col_m1:
        with st.container(border=True):
            st.markdown("**Detector Benchmark**")
            melt_rep = rep.melt(
                id_vars="model",
                value_vars=["roc_auc", "pr_auc", "f1", "recall", "precision"],
                var_name="metric",
                value_name="score",
            )
            metric_labels = {
                "roc_auc": "ROC-AUC",
                "pr_auc": "PR-AUC",
                "f1": "F1",
                "recall": "Recall",
                "precision": "Precision",
            }
            melt_rep["metric"] = melt_rep["metric"].map(metric_labels)

            arena_chart = (
                alt.Chart(melt_rep)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("metric:N", title=None, sort=["ROC-AUC", "PR-AUC", "F1", "Recall", "Precision"]),
                    y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
                    xOffset="model:N",
                    color=alt.Color(
                        "model:N",
                        scale=alt.Scale(range=["#2563eb", "#10b981", "#f43f5e"]),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=[
                        alt.Tooltip("model:N", title="Model"),
                        alt.Tooltip("metric:N", title="Metric"),
                        alt.Tooltip("score:Q", title="Score", format=".3f"),
                    ],
                )
                .properties(height=270)
                .configure_view(stroke=None)
                .configure_axis(gridColor="#f1f5f9", labelColor="#4b5563", titleColor="#6b7280")
            )
            st.altair_chart(arena_chart, width="stretch")

    with col_m2:
        bars_html = ""
        bar_colors = {"Autoencoder": "#2563eb", "One-Class SVM": "#10b981", "Isolation Forest": "#f43f5e"}
        for _, row in rep.iterrows():
            pct_w = min(100, max(0, float(row["roc_auc"]) * 100))
            col = bar_colors.get(row["model"], "#2563eb")
            bars_html += f"""
            <div class="prog-row">
                <div class="prog-head">
                    <span>{row['model']}</span>
                    <span class="mono">{row['roc_auc']:.3f} ROC-AUC · {row['caught']}</span>
                </div>
                <div class="prog-track">
                    <div class="prog-fill" style="width:{pct_w:.1f}%; background:{col};"></div>
                </div>
            </div>
            """
        st.markdown(
            f"""
            <div class="z-card" style="height:100%;">
                <div>
                    <div class="z-card-label">ROC-AUC & Fraud Capture</div>
                    <div class="z-card-big" style="margin-top:0.4rem;">{rep['roc_auc'].max():.3f}</div>
                    <div class="z-card-foot">Best ranking separation across test window</div>
                </div>
                <div style="margin-top:0.8rem;">{bars_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.dataframe(
        rep,
        hide_index=True,
        width="stretch",
        column_config={
            "model": st.column_config.TextColumn("Model"),
            "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
            "recall": st.column_config.NumberColumn("Recall", format="%.3f"),
            "f1": st.column_config.NumberColumn("F1", format="%.3f"),
            "caught": st.column_config.TextColumn("Caught"),
            "flagged": st.column_config.NumberColumn("Flagged", format="%d"),
            "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
            "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
        },
    )

    if (RES / "evaluation.png").exists():
        with st.container(border=True):
            st.markdown("**Diagnostic curves & score separation**")
            st.image(str(RES / "evaluation.png"), width="stretch")

with tab_budget:
    tdf = pd.DataFrame(meta["tradeoff"])[
        ["percentile", "threshold", "precision", "recall", "f1", "caught", "flagged"]
    ]
    tdf_melt = tdf.melt(
        id_vars=["percentile", "flagged"],
        value_vars=["recall", "precision", "f1"],
        var_name="metric",
        value_name="score",
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("**Precision, recall & F1 across alert budgets**")
            curve = (
                alt.Chart(tdf_melt)
                .mark_line(point=True, strokeWidth=2.5)
                .encode(
                    x=alt.X("percentile:O", title="Validation percentile cutoff"),
                    y=alt.Y("score:Q", title="Rate", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color(
                        "metric:N",
                        scale=alt.Scale(
                            domain=["recall", "precision", "f1"],
                            range=["#10b981", "#f43f5e", "#2563eb"],
                        ),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=[
                        alt.Tooltip("percentile:O", title="Percentile"),
                        alt.Tooltip("metric:N", title="Metric"),
                        alt.Tooltip("score:Q", title="Value", format=".3f"),
                        alt.Tooltip("flagged:Q", title="Flagged Txns", format=","),
                    ],
                )
                .properties(height=270)
                .configure_view(stroke=None)
                .configure_axis(gridColor="#f1f5f9", labelColor="#4b5563", titleColor="#6b7280")
            )
            st.altair_chart(curve, width="stretch")
    with c2:
        with st.container(border=True):
            st.markdown("**Analyst review volume by percentile**")
            vol_bar = (
                alt.Chart(tdf)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color="#2563eb", opacity=0.85)
                .encode(
                    x=alt.X("percentile:O", title="Validation percentile cutoff"),
                    y=alt.Y("flagged:Q", title="Alerts generated"),
                    tooltip=[
                        alt.Tooltip("percentile:O", title="Percentile"),
                        alt.Tooltip("flagged:Q", title="Alerts", format=","),
                        alt.Tooltip("caught:N", title="Fraud Caught"),
                    ],
                )
                .properties(height=270)
                .configure_view(stroke=None)
                .configure_axis(gridColor="#f1f5f9", labelColor="#4b5563", titleColor="#6b7280")
            )
            st.altair_chart(vol_bar, width="stretch")

    st.dataframe(
        tdf,
        hide_index=True,
        width="stretch",
        column_config={
            "percentile": st.column_config.NumberColumn("Percentile", format="%.1f"),
            "threshold": st.column_config.NumberColumn("Error Cutoff", format="%.3f"),
            "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
            "recall": st.column_config.NumberColumn("Recall", format="%.3f"),
            "f1": st.column_config.NumberColumn("F1", format="%.3f"),
            "caught": st.column_config.TextColumn("Caught"),
            "flagged": st.column_config.NumberColumn("Flagged", format="%d"),
        },
    )
    st.info(
        "Lowering the percentile catches more fraud at the cost of rapidly expanding analyst review volume. "
        "Choose the budget that balances investigation capacity against missed-fraud loss."
    )
