import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import rcParams
from model import generate_data_ad, train_model, train_all_models
from agent import generate_marketing_strategy

C60_BG          = "#E3DCD2"   
C60_BG_SOFT     = "#EDE8E2"   
C60_BG_DEEP     = "#D4CCC2"   
C60_TEXT        = "#100C0D"   
C60_TEXT_MUTED  = "#5A5350"   

C30_BASE        = "#013328"   
C30_MID         = "#02512F"   
C30_LIGHT       = "#E6EFEB"   
C30_TEXT        = "#E3DCD2"  

C10_ACCENT      = "#CC8B65"   
C10_HOVER       = "#B87A55"  
C10_LIGHT       = "#F5EAE0"   

# chart palette
CHART_COLORS = {
    "Linear Regression": C10_ACCENT,
    "Ridge Regression":  "#A0785A",
    "Lasso Regression":  "#7A5C48",
    "Random Forest":     C30_BASE,
    "XGBoost":           C30_MID,
    "Decision Tree":     "#4A7A62",
}
CHART_MARKERS = {
    "Linear Regression": "o", "Ridge Regression": "s",
    "Lasso Regression":  "^", "Random Forest":    "D",
    "XGBoost":           "P", "Decision Tree":    "X",
}

rcParams.update({
    "figure.facecolor":  C60_BG,
    "axes.facecolor":    C60_BG_SOFT,
    "axes.edgecolor":    C60_BG_DEEP,
    "axes.labelcolor":   C60_TEXT,
    "axes.titlecolor":   C30_BASE,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "axes.grid":         True,
    "grid.color":        C60_BG_DEEP,
    "grid.linewidth":    0.7,
    "xtick.color":       C60_TEXT_MUTED,
    "ytick.color":       C60_TEXT_MUTED,
    "legend.facecolor":  C60_BG,
    "legend.edgecolor":  C60_BG_DEEP,
    "legend.labelcolor": C60_TEXT,
    "legend.fontsize":   9,
    "text.color":        C60_TEXT,
    "font.family":       "sans-serif",
    "font.sans-serif":   ["DejaVu Sans"],
})

#  PAGE CONFIG
st.set_page_config(
    page_title="Advertisement Budget Optimizer",
    page_icon=None,
    layout="wide",
)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    background-color: {C60_BG} !important;
    color: {C60_TEXT} !important;
}}
.main  {{ background-color: {C60_BG} !important; }}
.block-container {{
    padding: 2rem 2.5rem 4rem 2.5rem;
    max-width: 1300px;
    background-color: {C60_BG} !important;
}}

[data-testid="stSidebar"] {{
    background-color: {C30_BASE} !important;
    border-right: none;
}}
[data-testid="stSidebar"] * {{
    color: {C30_TEXT} !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}}
[data-testid="stSidebar"] [data-testid="stSlider"] div[role="slider"] {{
    background: {C10_ACCENT} !important;
    border-color: {C10_ACCENT} !important;
}}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stTickBarMin"],
[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stTickBarMax"] {{
    color: rgba(227,220,210,0.5) !important;
    font-size: 0.7rem !important;
}}
[data-testid="stSidebar"] [data-baseweb="slider"] > div > div > div:first-child {{
    background: {C30_MID} !important;
}}
[data-testid="stSidebar"] [data-baseweb="slider"] > div > div > div:nth-child(2) {{
    background: {C10_ACCENT} !important;
}}

[data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] {{
    background: {C10_ACCENT} !important;
    border-color: {C10_ACCENT} !important;
    box-shadow: 0 0 0 4px rgba(204,139,101,0.25) !important;
    width: 18px !important;
    height: 18px !important;
}}
[data-testid="stSidebar"] [data-testid="stCheckbox"] label span {{
    border-color: rgba(227,220,210,0.3) !important;
}}

h1 {{
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 2.4rem !important;
    font-weight: 700 !important;
    color: {C30_BASE} !important;
    letter-spacing: -0.02em;
    line-height: 1.15;
}}
h2 {{
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1.35rem !important;
    font-weight: 600 !important;
    color: {C30_BASE} !important;
}}
h3 {{
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    color: {C30_BASE} !important;
}}
p, li {{ color: {C60_TEXT}; line-height: 1.7; }}

[data-testid="stTabs"] [data-baseweb="tab-list"] {{
    background: {C60_BG_DEEP} !important;
    border-radius: 10px;
    padding: 4px;
    border: 1px solid {C60_BG_DEEP};
    gap: 2px;
}}
[data-testid="stTabs"] [data-baseweb="tab"] {{
    background: transparent !important;
    color: {C60_TEXT_MUTED} !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.68rem !important;
    letter-spacing: 0.06em;
    border-radius: 7px !important;
    padding: 8px 14px !important;
    transition: all 0.18s ease;
    text-transform: uppercase;
}}
[data-testid="stTabs"] [data-baseweb="tab"]:hover {{
    background: {C30_LIGHT} !important;
    color: {C30_BASE} !important;
}}
/* 10% accent — active tab */
[data-testid="stTabs"] [aria-selected="true"] {{
    background: {C10_ACCENT} !important;
    color: white !important;
    font-weight: 700 !important;
}}

[data-testid="metric-container"] {{
    background: {C30_BASE} !important;
    border-radius: 12px !important;
    padding: 20px 22px !important;
    border: none !important;
    box-shadow: 0 2px 12px rgba(1,51,40,0.12);
}}
[data-testid="metric-container"] label {{
    color: rgba(227,220,210,0.7) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.6rem !important;
    letter-spacing: 0.14em;
    text-transform: uppercase;
}}
[data-testid="metric-container"] [data-testid="stMetricValue"] {{
    color: {C30_TEXT} !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1.85rem !important;
    font-weight: 700 !important;
}}

.stButton > button {{
    background-color: {C10_ACCENT} !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 13px 30px !important;
    box-shadow: 0 3px 14px rgba(204,139,101,0.35);
    transition: all 0.18s ease;
    width: auto;
}}
.stButton > button:hover {{
    background-color: {C10_HOVER} !important;
    box-shadow: 0 5px 22px rgba(204,139,101,0.48);
    transform: translateY(-2px);
}}
.stButton > button:active {{
    background-color: {C10_HOVER} !important;
    transform: translateY(0);
}}

[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {{
    background: {C60_BG_SOFT} !important;
    border: 1.5px solid {C60_BG_DEEP} !important;
    color: {C60_TEXT} !important;
    border-radius: 8px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.9rem !important;
}}
[data-testid="stSelectbox"] > div > div:focus-within,
[data-testid="stNumberInput"] input:focus {{
    border-color: {C30_BASE} !important;
    box-shadow: 0 0 0 3px rgba(1,51,40,0.1) !important;
}}

[data-testid="stDataFrame"] {{
    border: 1.5px solid {C60_BG_DEEP} !important;
    border-radius: 10px !important;
    overflow: hidden;
    background: {C60_BG_SOFT};
}}

/*DIVIDER */
hr {{ border-color: {C60_BG_DEEP} !important; margin: 1.5rem 0; }}

/*  ALERTS */
[data-testid="stAlert"] {{
    border-radius: 10px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.88rem !important;
}}

/*  CHECKBOX  */
[data-testid="stCheckbox"] label {{
    color: {C30_TEXT} !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.88rem !important;
}}

/* Page header bar */
.page-header-bar {{
    background: {C30_BASE};
    border-radius: 14px;
    padding: 28px 36px;
    margin-bottom: 2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}}
.page-header-bar .title-block .eyebrow {{
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.24em;
    text-transform: uppercase;
    color: {C10_ACCENT};
    margin-bottom: 6px;
}}
.page-header-bar .title-block h1 {{
    color: {C30_TEXT} !important;
    font-size: 2rem !important;
    margin: 0;
}}
.page-header-bar .badge-block {{
    display: flex; gap: 10px;
}}
.header-badge {{
    background: rgba(204,139,101,0.15);
    border: 1px solid rgba(204,139,101,0.35);
    border-radius: 20px;
    padding: 7px 16px;
    font-family: 'Space Mono', monospace;
    font-size: 0.62rem;
    color: {C10_ACCENT};
    letter-spacing: 0.06em;
    white-space: nowrap;
}}

/* Section label */
.section-label {{
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: {C30_BASE};
    font-weight: 700;
    margin-bottom: 10px;
    margin-top: 6px;
    padding-left: 10px;
    border-left: 3px solid {C10_ACCENT};
}}

/* Forest card — 30% */
.forest-card {{
    background: {C30_BASE};
    border-radius: 14px;
    padding: 28px 32px;
    margin-bottom: 20px;
    position: relative;
    overflow: hidden;
}}
.forest-card::after {{
    content: '';
    position: absolute;
    bottom: -30px; right: -30px;
    width: 120px; height: 120px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(204,139,101,0.15) 0%, transparent 70%);
    pointer-events: none;
}}
.forest-card .fc-eyebrow {{
    font-family: 'Space Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: {C10_ACCENT};
    margin-bottom: 8px;
}}
.forest-card h2 {{
    color: {C30_TEXT} !important;
    font-size: 1.7rem !important;
    font-weight: 700 !important;
    margin: 0 0 8px 0 !important;
}}
.forest-card p {{
    color: rgba(227,220,210,0.78);
    font-size: 0.93rem;
    margin: 0 0 16px 0;
    line-height: 1.65;
}}

/* Pill — 10% accent */
.pill {{
    display: inline-block;
    background: rgba(204,139,101,0.14);
    border: 1px solid rgba(204,139,101,0.3);
    border-radius: 20px;
    padding: 5px 14px;
    margin: 4px 4px 0 0;
    font-family: 'Space Mono', monospace;
    font-size: 0.66rem;
    color: {C10_ACCENT};
    font-weight: 700;
    letter-spacing: 0.04em;
}}
/* Pill on forest bg */
.pill-light {{
    display: inline-block;
    background: rgba(227,220,210,0.12);
    border: 1px solid rgba(227,220,210,0.25);
    border-radius: 20px;
    padding: 5px 14px;
    margin: 4px 4px 0 0;
    font-family: 'Space Mono', monospace;
    font-size: 0.66rem;
    color: {C30_TEXT};
    letter-spacing: 0.04em;
}}

/* Cream info card */
.cream-card {{
    background: {C60_BG_SOFT};
    border: 1.5px solid {C60_BG_DEEP};
    border-left: 4px solid {C30_BASE};
    border-radius: 12px;
    padding: 22px 26px;
    margin-top: 14px;
}}
.cream-card .cc-label {{
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: {C30_BASE};
    font-weight: 700;
    margin-bottom: 12px;
}}
.cream-card ul {{ margin: 0; padding-left: 20px; }}
.cream-card li {{
    color: {C60_TEXT};
    margin-bottom: 7px;
    font-size: 0.94rem;
    line-height: 1.6;
}}

/* Warning card  */
.warn-card {{
    background: {C10_LIGHT};
    border: 1.5px solid rgba(204,139,101,0.25);
    border-left: 4px solid {C10_ACCENT};
    border-radius: 12px;
    padding: 22px 26px;
    margin-top: 14px;
}}
.warn-card .wc-label {{
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: {C10_HOVER};
    font-weight: 700;
    margin-bottom: 12px;
}}
.warn-card ul {{ margin: 0; padding-left: 20px; }}
.warn-card li {{
    color: {C60_TEXT};
    margin-bottom: 7px;
    font-size: 0.94rem;
    line-height: 1.6;
}}

/* Result stat cards */
.stat-card {{
    background: {C60_BG_SOFT};
    border: 1.5px solid {C60_BG_DEEP};
    border-radius: 12px;
    padding: 22px 18px;
    text-align: center;
}}
.stat-card .sc-label {{
    font-family: 'Space Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: {C60_TEXT_MUTED};
    margin-bottom: 8px;
}}
.stat-card .sc-value {{
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.65rem;
    font-weight: 700;
    color: {C30_BASE};
}}

.stat-card .sc-value.accent {{ color: {C10_ACCENT}; }}
.stat-card .sc-value.positive {{ color: #1a6b45; }}

/* Intro text */
.intro-text {{
    font-size: 1rem;
    color: {C60_TEXT_MUTED};
    line-height: 1.8;
    max-width: 780px;
    margin-bottom: 2rem;
}}

/* Sidebar branding block */
.sb-brand {{
    padding: 6px 0 20px 0;
    border-bottom: 1px solid rgba(255,255,255,0.1);
    margin-bottom: 20px;
}}
.sb-eyebrow {{
    font-family: 'Space Mono', monospace;
    font-size: 0.55rem;
    letter-spacing: 0.26em;
    text-transform: uppercase;
    color: {C10_ACCENT};
    margin-bottom: 5px;
}}
.sb-title {{
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: {C30_TEXT};
    line-height: 1.3;
}}
.sb-meta {{
    font-family: 'Space Mono', monospace;
    font-size: 0.62rem;
    color: rgba(227,220,210,0.55);
    line-height: 1.75;
    margin-top: 20px;
    padding-top: 16px;
    border-top: 1px solid rgba(255,255,255,0.08);
}}
.sb-meta .sb-meta-accent {{ color: {C10_ACCENT}; }}
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown(f"""
<div class="sb-brand">
    <div class="sb-title">Ad Budget<br>Optimizer</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown(
    f'<div style="font-family:Space Mono,monospace;font-size:0.58rem;'
    f'letter-spacing:0.22em;text-transform:uppercase;color:{C10_ACCENT};'
    f'margin-bottom:8px;">Controls</div>',
    unsafe_allow_html=True
)
show_data = st.sidebar.checkbox("Show Raw Dataset")
alpha = st.sidebar.slider("Regularization α (Alpha)", min_value=0.1, max_value=20.0, value=1.0, step=0.1)

#  DATA & MODELS
df = generate_data_ad()

if show_data:
    st.markdown('<div class="section-label">Raw Dataset</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True)

lasso_model, ridge_model, X_test, y_test, features     = train_model(df, alpha)
all_models, metrics_df, X_test_all, y_test_all, all_features = train_all_models(df, alpha)

lasso_coefs       = pd.DataFrame({"Channel": features, "Weight": lasso_model.coef_})
ridge_coefs       = pd.DataFrame({"Channel": features, "Weight": ridge_model.coef_})
best_channel      = lasso_coefs.loc[lasso_coefs['Weight'].idxmax()]['Channel']
worst_channel     = lasso_coefs.loc[lasso_coefs['Weight'].idxmin()]['Channel']
active_feat_count = len(lasso_coefs[lasso_coefs['Weight'] != 0])
best_model_row    = metrics_df.iloc[0]
best_model_name   = best_model_row["Model"]

#  PAGE HEADER 
st.markdown(f"""
<div class="page-header-bar">
    <div class="title-block">
        <div class="eyebrow">Machine Learning  /  Marketing Intelligence</div>
        <h1>Predictive Advertisement Budget Optimization Using Multi-Model Machine Learning</h1>
    </div>
</div>
""", unsafe_allow_html=True)

#  TABS
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Dashboard", "Simulator", "Model Analysis",
    "Comparison", "Visualizations", "AI Insights",
])
#  TAB 1 — DASHBOARD
with tab1:
    st.markdown('<div class="section-label">Who am I?</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="intro-text">
        A research-grade platform benchmarking <strong>six machine learning algorithms</strong>
        against your advertisement data by identifying channel strength, predicting revenue,
        and surfacing the optimal investment strategy.
    </div>
    """, unsafe_allow_html=True)

    # KPIs
    k1, k2, k3, k4 = st.columns(4)
    with k1: st.metric("Best Channel",    best_channel)
    with k2: st.metric("Weakest Channel", worst_channel)
    with k3: st.metric("Active Features", active_feat_count)
    with k4: st.metric("Alpha (α)",       alpha)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Dataset</div>', unsafe_allow_html=True)
    d1, d2, d3 = st.columns(3)
    with d1: st.metric("Records",         df.shape[0])
    with d2: st.metric("Features",        len(features))
    with d3: st.metric("Target Variable", "Revenue")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Top Performing Model</div>', unsafe_allow_html=True)

    # Best model hero
    st.markdown(f"""
    <div class="forest-card">
        <div class="fc-eyebrow">Auto-Selected  /  Highest R² Score</div>
        <h2>{best_model_name}</h2>
        <p>Ranked first across all four evaluation metrics from a field of six algorithms.</p>
        <span class="pill-light">Accuracy {best_model_row['Accuracy (%)']:.2f}%</span>
        <span class="pill-light">MAE {best_model_row['MAE']:.4f}</span>
        <span class="pill-light">RMSE {best_model_row['RMSE']:.4f}</span>
        <span class="pill-light">R² {best_model_row['R² Score']:.4f}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">What This Platform Does</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    for col, title, desc in [
        (f1, "Channel Analysis",   "Scores each ad channel by its true contribution to revenue using regularised regression."),
        (f2, "Revenue Prediction", "Lets you simulate budgets and see forecasted revenue, profit, and ROI instantly."),
        (f3, "Model Benchmarking", "Trains 6 ML models, evaluates on 4 metrics, and auto-selects the best for deployment."),
    ]:
        with col:
            st.markdown(f"""
            <div class="cream-card">
                <div class="cc-label">{title}</div>
                <ul><li>{desc}</li></ul>
            </div>
            """, unsafe_allow_html=True)

#  TAB 2 — SIMULATOR
with tab2:
    st.markdown('<div class="section-label">Revenue Simulator</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="intro-text">
        Set your ad budget across channels. The selected ML model returns predicted revenue,
        estimated profit, and marketing ROI instantly.
    </div>
    """, unsafe_allow_html=True)

    c_left, c_right = st.columns(2)
    with c_left:
        scenario = st.selectbox("Marketing Strategy", [
            "Custom", "Conservative Marketing", "Aggressive Campaign", "Social Media Focus"
        ])
    with c_right:
        sim_model_name = st.selectbox(
            "Prediction Model", list(all_models.keys()),
            index=list(all_models.keys()).index(best_model_name)
        )
    sim_model = all_models[sim_model_name]

    default_budget = {
        "Custom": 500, "Conservative Marketing": 200,
        "Aggressive Campaign": 1000, "Social Media Focus": 700,
    }

    st.markdown('<div class="section-label" style="margin-top:1.5rem;">Channel Budgets (₹)</div>', unsafe_allow_html=True)
    input_data = {}
    cols = st.columns(2)
    for i, feat in enumerate(all_features):
        with cols[i % 2]:
            input_data[feat] = st.number_input(
                feat.replace("_", " "), value=default_budget[scenario],
                min_value=0, step=50
            )

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Run Revenue Prediction"):
        input_df    = pd.DataFrame([input_data])
        prediction  = sim_model.predict(input_df)[0]
        total_spend = sum(input_data.values())
        est_profit  = prediction - total_spend
        roi         = (est_profit / total_spend) * 100

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Campaign Results</div>', unsafe_allow_html=True)

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.markdown(f"""<div class="stat-card">
                <div class="sc-label">Total Ad Spend</div>
                <div class="sc-value">₹{total_spend:,.0f}</div></div>""",
                unsafe_allow_html=True)
        with r2:
            st.markdown(f"""<div class="stat-card">
                <div class="sc-label">Predicted Revenue</div>
                <div class="sc-value accent">₹{prediction:,.0f}</div></div>""",
                unsafe_allow_html=True)
        with r3:
            cls = "positive" if est_profit >= 0 else "accent"
            st.markdown(f"""<div class="stat-card">
                <div class="sc-label">Estimated Profit</div>
                <div class="sc-value {cls}">₹{est_profit:,.0f}</div></div>""",
                unsafe_allow_html=True)
        with r4:
            cls = "positive" if roi >= 0 else "accent"
            st.markdown(f"""<div class="stat-card">
                <div class="sc-label">Marketing ROI</div>
                <div class="sc-value {cls}">{roi:.1f}%</div></div>""",
                unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="cream-card">
            <div class="cc-label">Prediction Summary</div>
            <ul>
                <li>Model used: <strong>{sim_model_name}</strong></li>
                <li>Predicted revenue of <strong>₹{prediction:,.2f}</strong>
                    against a total spend of ₹{total_spend:,.2f}</li>
                <li>Marketing ROI: <strong>{roi:.2f}%</strong></li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        #AI Marketing Strategy Agent 
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">AI Marketing Strategy</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="intro-text">
            Based on your simulation results, the AI agent has produced
            the following strategy recommendations.
        </div>
        """, unsafe_allow_html=True)

        with st.spinner("Generating strategy..."):
            try:
                ai_response = generate_marketing_strategy(
                    revenue=prediction,
                    roi=roi,
                    best_channel=best_channel,
                    worst_channel=worst_channel,
                )
                # Render the response inside a styled card
                st.markdown(f"""
                <div class="cream-card">
                    <div class="cc-label">AI Marketing Strategist</div>
                    <div style="white-space: pre-wrap; font-size: 0.95rem;
                                line-height: 1.75; color: {C60_TEXT};">
                        {ai_response}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"AI agent error: {e}")

#  TAB 3 — MODEL ANALYSIS
with tab3:
    st.markdown('<div class="section-label">Regularization Analysis</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="intro-text">
        Lasso (L1) penalty drives weak channel coefficients to exactly zero, eliminating noise.
        Ridge (L2) shrinks all coefficients smoothly without elimination, stabilising predictions.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-label">Lasso L1 Regularization</div>', unsafe_allow_html=True)
        st.dataframe(lasso_coefs.style.background_gradient(cmap="YlOrBr"), use_container_width=True)
        active     = lasso_coefs[lasso_coefs['Weight'] != 0]
        eliminated = lasso_coefs[lasso_coefs['Weight'] == 0]
        st.success(f"Active Channels: {', '.join(active['Channel'].tolist())}")
        if len(eliminated) > 0:
            st.error(f"Eliminated: {', '.join(eliminated['Channel'].tolist())}")
        else:
            st.warning("No channels eliminated at current α.")

    with col2:
        st.markdown('<div class="section-label">Ridge L2 Regularization</div>', unsafe_allow_html=True)
        st.dataframe(ridge_coefs.style.background_gradient(cmap="YlOrBr"), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    # st.markdown('<div class="section-label">Coefficient Comparison Table</div>', unsafe_allow_html=True)
    # comp_df = pd.DataFrame({
    #     "Channel": features, "Lasso": lasso_model.coef_, "Ridge": ridge_model.coef_,
    # })
    # st.dataframe(
    #     comp_df.style.background_gradient(cmap="YlOrBr", subset=["Lasso", "Ridge"]),
    #     use_container_width=True
    # )

#  TAB 4 - MULTI-MODEL COMPARISON
with tab4:
    st.markdown('<div class="section-label">Multi-Model Benchmark</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="intro-text">
        Six regression algorithms trained on identical data splits and evaluated against
        <strong>Accuracy, MAE, RMSE, and R²</strong>.
        The best performer is auto-selected for production use.
    </div>
    """, unsafe_allow_html=True)

    # Best model 
    st.markdown(f"""
    <div class="forest-card">
        <div class="fc-eyebrow">Best Model  /  Auto-Selected by R² Score</div>
        <h2>{best_model_name}</h2>
        <p>Ranked #1 across all evaluation criteria from a six-model benchmark.</p>
        <span class="pill-light">Accuracy {best_model_row['Accuracy (%)']:.2f}%</span>
        <span class="pill-light">MAE {best_model_row['MAE']:.4f}</span>
        <span class="pill-light">RMSE {best_model_row['RMSE']:.4f}</span>
        <span class="pill-light">R² {best_model_row['R² Score']:.4f}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-label">Performance Metrics Table</div>', unsafe_allow_html=True)

    def highlight_best(row):
        if row["Model"] == best_model_name:
            return [f'background-color:{C30_LIGHT};color:{C30_BASE};font-weight:700;'
                    f'border-left:3px solid {C10_ACCENT}'] * len(row)
        return [''] * len(row)

    st.dataframe(
        metrics_df.style.apply(highlight_best, axis=1).format({
            "Accuracy (%)": "{:.2f}", "MAE": "{:.4f}",
            "RMSE": "{:.4f}",        "R² Score": "{:.4f}",
        }),
        use_container_width=True
    )
    st.caption(f"↑ Highlighted row = best model  ·  Sorted by R² Score descending")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Visual Metric Comparison</div>', unsafe_allow_html=True)

    model_names = metrics_df["Model"].tolist()
    best_idx    = model_names.index(best_model_name)

    def make_bar(ax, values, title, xlabel, b_idx, reverse=False):
        bar_colors = [C30_LIGHT] * len(values)
        bar_colors[b_idx] = C10_ACCENT
        bars = ax.barh(model_names, values, color=bar_colors,
                       edgecolor=C60_BG_DEEP, linewidth=0.8, height=0.58)
        ax.set_title(title, color=C30_BASE)
        ax.set_xlabel(xlabel, color=C60_TEXT_MUTED, fontsize=9)
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        for bar, val, name in zip(bars, values, model_names):
            txt_color = "white" if name == best_model_name else C60_TEXT_MUTED
            ax.text(bar.get_width() + max(values) * 0.015,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va='center', fontsize=8,
                    color=txt_color if not reverse else C60_TEXT_MUTED,
                    fontfamily='monospace')
        if reverse:
            ax.invert_xaxis()
        ax.invert_yaxis()

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Six-Model Performance Benchmark", fontsize=15, fontweight='bold', color=C30_BASE, y=1.01)    
    make_bar(axes[0,0], metrics_df["Accuracy (%)"].tolist(), "Accuracy (%)",              "Accuracy (%)", best_idx)
    make_bar(axes[0,1], metrics_df["R² Score"].tolist(),     "R² Score",                  "R²",           best_idx)
    make_bar(axes[1,0], metrics_df["MAE"].tolist(),          "MAE  (lower is better)",    "MAE",          best_idx, reverse=True)
    make_bar(axes[1,1], metrics_df["RMSE"].tolist(),         "RMSE  (lower is better)",   "RMSE",         best_idx, reverse=True)

    fig.legend(
        handles=[mpatches.Patch(color=C10_ACCENT,  label=f"Best: {best_model_name}"),
                 mpatches.Patch(color=C30_LIGHT,   label="Other models")],
        loc='lower center', ncol=2, frameon=False,
        fontsize=10, bbox_to_anchor=(0.5, -0.03)
    )
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Radar: Normalised Model Strengths</div>', unsafe_allow_html=True)

    norm = metrics_df.copy()
    norm["Acc_n"]  = norm["Accuracy (%)"] / 100
    norm["R2_n"]   = norm["R² Score"].clip(0, 1)
    norm["MAE_n"]  = 1 - (norm["MAE"]  - norm["MAE"].min())  / (norm["MAE"].max()  - norm["MAE"].min()  + 1e-9)
    norm["RMSE_n"] = 1 - (norm["RMSE"] - norm["RMSE"].min()) / (norm["RMSE"].max() - norm["RMSE"].min() + 1e-9)

    radar_labels = ["Accuracy", "R²", "Low MAE", "Low RMSE"]
    N      = len(radar_labels)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    radar_cols    = ["Acc_n", "R2_n", "MAE_n", "RMSE_n"]
    radar_palette = [C10_ACCENT, "#A0785A", "#7A5C48", C30_BASE, C30_MID, "#4A7A62"]

    fig2, ax2 = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax2.set_facecolor(C60_BG_SOFT)
    fig2.patch.set_facecolor(C60_BG)

    for i, row in norm.iterrows():
        vals_r  = [row[c] for c in radar_cols] + [row[radar_cols[0]]]
        is_best = row["Model"] == best_model_name
        color   = C10_ACCENT if is_best else radar_palette[i % len(radar_palette)]
        lw      = 3 if is_best else 1.3
        alpha_v = 0.18 if is_best else 0.06
        ax2.plot(angles, vals_r, "o-", linewidth=lw, color=color, label=row["Model"])
        ax2.fill(angles, vals_r, alpha=alpha_v, color=color)

    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(radar_labels, fontsize=11, color=C60_TEXT)
    ax2.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax2.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8, color=C60_TEXT_MUTED)
    ax2.spines['polar'].set_color(C60_BG_DEEP)
    ax2.set_title("Model Strengths (Normalised)", fontsize=13, pad=22, color=C30_BASE)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.42, 1.18), fontsize=9)
    st.pyplot(fig2)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label"> Therefore, we got to know</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="cream-card">
        <ul>
            <li>Benchmarked: <strong>Linear · Ridge · Lasso · Random Forest · XGBoost · Decision Tree</strong></li>
            <li>Winner: <strong>{best_model_name}</strong> - R² {best_model_row['R² Score']:.4f},
                Accuracy {best_model_row['Accuracy (%)']:.2f}%, MAE {best_model_row['MAE']:.4f}</li>
            <li>Recommendation: deploy <strong>{best_model_name}</strong> for live revenue prediction.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

#  TAB 5 — VISUALIZATIONS
with tab5:
    st.markdown('<div class="section-label">Feature Impact </div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="intro-text">
        Tree-based models expose feature importances; linear models expose coefficients.
        All plotted on a unified scale for honest cross-model comparison.
    </div>
    """, unsafe_allow_html=True)

    def get_importances(name, model, feats):
        if hasattr(model, "coef_"):
            return model.coef_, "Coefficient Weight"
        return model.feature_importances_, "Feature Importance"

    # ① Line chart
    st.markdown('<div class="section-label">All-Model Line Chart</div>', unsafe_allow_html=True)
    fig_line, ax_line = plt.subplots(figsize=(13, 6))
    for name, model in all_models.items():
        vals, _ = get_importances(name, model, all_features)
        ax_line.plot(all_features, vals, marker=CHART_MARKERS[name],
                     linewidth=2.5, markersize=8,
                     color=CHART_COLORS[name], label=name)
    ax_line.axhline(0, linestyle='--', color=C60_BG_DEEP, linewidth=1.2, alpha=0.8)
    ax_line.set_title("Feature Weights and Importances Across All 6 Models", color=C30_BASE)
    ax_line.set_ylabel("Weight / Importance")
    ax_line.set_xlabel("Advertisement Channel")
    ax_line.legend()
    for spine in ['top', 'right']:
        ax_line.spines[spine].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig_line)

    st.markdown("<br>", unsafe_allow_html=True)

    # ② Individual bars
    st.markdown('<div class="section-label">Per-Model Importance Charts</div>', unsafe_allow_html=True)
    model_items = list(all_models.items())
    for i in range(0, len(model_items), 2):
        c_vis = st.columns(2)
        for j, (name, model) in enumerate(model_items[i:i+2]):
            vals, ylabel = get_importances(name, model, all_features)
            with c_vis[j]:
                fig_b, ax_b = plt.subplots(figsize=(6, 4))
                bar_c = [CHART_COLORS[name] if v >= 0 else "#9E3B2C" for v in vals]
                ax_b.barh(all_features, vals, color=bar_c,
                          edgecolor=C60_BG_DEEP, linewidth=0.6, height=0.55)
                ax_b.axvline(0, color=C60_BG_DEEP, linewidth=1, linestyle='--')
                ax_b.set_title(name, color=CHART_COLORS[name])
                ax_b.set_xlabel(ylabel, fontsize=9, color=C60_TEXT_MUTED)
                ax_b.invert_yaxis()
                for spine in ['top', 'right']:
                    ax_b.spines[spine].set_visible(False)
                max_abs = abs(max(vals, key=abs)) if len(vals) else 1
                for bar, val in zip(ax_b.patches, vals):
                    ax_b.text(
                        bar.get_width() + max_abs * 0.03,
                        bar.get_y() + bar.get_height() / 2,
                        f"{val:.3f}", va='center', fontsize=7.5,
                        color=C60_TEXT_MUTED, fontfamily='monospace'
                    )
                plt.tight_layout()
                st.pyplot(fig_b)

    st.markdown("<br>", unsafe_allow_html=True)

    # ③ Grouped bar
    st.markdown('<div class="section-label">Side-by-Side Channel Impact</div>', unsafe_allow_html=True)
    x       = np.arange(len(all_features))
    n_mdls  = len(all_models)
    width   = 0.13
    offsets = np.linspace(-(n_mdls-1)/2*width, (n_mdls-1)/2*width, n_mdls)
    fig_grp, ax_grp = plt.subplots(figsize=(14, 6))
    for idx, (name, model) in enumerate(all_models.items()):
        vals, _ = get_importances(name, model, all_features)
        ax_grp.bar(x + offsets[idx], vals, width,
                   label=name, color=CHART_COLORS[name],
                   edgecolor=C60_BG_DEEP, linewidth=0.4)
    ax_grp.set_xticks(x)
    ax_grp.set_xticklabels(all_features, fontsize=10)
    ax_grp.axhline(0, color=C60_BG_DEEP, linewidth=1, linestyle='--')
    ax_grp.set_title("All Models: Channel Impact Side by Side", color=C30_BASE)
    ax_grp.set_ylabel("Weight / Importance")
    ax_grp.set_xlabel("Advertisement Channel")
    ax_grp.legend()
    for spine in ['top', 'right']:
        ax_grp.spines[spine].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig_grp)

    st.markdown("<br>", unsafe_allow_html=True)

    # ④ Actual vs Predicted
    st.markdown('<div class="section-label">Actual vs Predicted Revenue</div>', unsafe_allow_html=True)
    sel_model_name = st.selectbox(
        "Select model to visualise", list(all_models.keys()),
        index=list(all_models.keys()).index(best_model_name), key="avp_sel"
    )
    sel_model  = all_models[sel_model_name]
    y_pred_sel = sel_model.predict(X_test_all)

    fig_av, ax_av = plt.subplots(figsize=(10, 5))
    ax_av.scatter(y_test_all, y_pred_sel,
                  color=CHART_COLORS[sel_model_name], alpha=0.78,
                  edgecolors=C60_BG_DEEP, linewidth=0.5, s=65)
    lims = [min(y_test_all.min(), y_pred_sel.min()),
            max(y_test_all.max(), y_pred_sel.max())]
    ax_av.plot(lims, lims, '--', color=C10_ACCENT, linewidth=2, label="Perfect Fit")
    ax_av.set_title(f"Actual vs Predicted  |  {sel_model_name}", color=C30_BASE)
    ax_av.set_xlabel("Actual Revenue")
    ax_av.set_ylabel("Predicted Revenue")
    ax_av.legend()
    for spine in ['top', 'right']:
        ax_av.spines[spine].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig_av)

    st.markdown("<br>", unsafe_allow_html=True)

#  TAB 6 — AI INSIGHTS
with tab6:
    st.markdown('<div class="section-label">AI Business Recommendations</div>', unsafe_allow_html=True)
    positive_channels = lasso_coefs[lasso_coefs['Weight'] >  0]['Channel'].tolist()
    negative_channels = lasso_coefs[lasso_coefs['Weight'] < 0]['Channel'].tolist()

    # Growth 
    st.markdown(f"""
    <div class="cream-card">
        <div class="cc-label">Growth Channels / Increase Investment</div>
        <ul>
            <li>Priority channels: <strong>{', '.join(positive_channels)}</strong></li>
            <li>These carry positive Lasso coefficients, each rupee spent here
                generates measurable revenue lift.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # Warning
    if negative_channels:
        st.markdown(f"""
        <div class="warn-card">
            <div class="wc-label">Underperforming Channels / Reduce Spend</div>
            <ul>
                <li>Consider cutting: <strong>{', '.join(negative_channels)}</strong></li>
                <li>These show negative or negligible revenue contribution.</li>
                <li>Reallocation to growth channels will improve overall ROI.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Model Recommendation</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="forest-card">
        <div class="fc-eyebrow">Production Recommendation</div>
        <h2>{best_model_name}</h2>
        <p>After benchmarking six algorithms, <strong>{best_model_name}</strong> delivered
        the highest predictive accuracy and lowest error margins — recommended for all
        live revenue forecasting.</p>
        <span class="pill-light">R² {best_model_row['R² Score']:.4f}</span>
        <span class="pill-light">Accuracy {best_model_row['Accuracy (%)']:.2f}%</span>
        <span class="pill-light">MAE {best_model_row['MAE']:.4f}</span>
        <span class="pill-light">RMSE {best_model_row['RMSE']:.4f}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Full Model Ranking</div>', unsafe_allow_html=True)
    st.dataframe(
        metrics_df.style
            .background_gradient(cmap="YlOrBr",   subset=["Accuracy (%)", "R² Score"])
            .background_gradient(cmap="YlOrBr_r", subset=["MAE", "RMSE"]),
        use_container_width=True
    )

    st.markdown("<br>", unsafe_allow_html=True)
   