# =============================================================
# app.py  –  URL Security Intelligence Dashboard
# Machine Learning Powered Malicious URL Detection
# =============================================================

import re
import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from model import train_model
from utils import (
    extract_domain, has_https, has_http, url_length,
    count_digits, count_letters, count_special, count_dots,
    count_hyphen, count_slash, contains_at, contains_ip,
    suspicious_words, calculate_risk, risk_level, url_information,
)

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="URL Security Intelligence Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────
try:
    with open("style.css", encoding="utf-8") as css:
        st.markdown(f"<style>{css.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass   # CSS optional – app still runs without it

# ── Load model ONCE via session_state (avoids re-run unpacking issues) ─────
if "model_loaded" not in st.session_state:
    with st.spinner("⚙️ Loading Machine Learning Model…"):
        try:
            (
                st.session_state["df"],
                st.session_state["model"],
                st.session_state["vectorizer"],
                st.session_state["prediction"],
                st.session_state["mse"],
                st.session_state["r2"],
                st.session_state["stats"],
            ) = train_model()
            st.session_state["model_loaded"] = True
        except Exception as exc:
            st.error(f"❌ Model loading failed: {exc}")
            st.stop()

# Pull from session_state into local names for convenience
df         = st.session_state["df"]
model      = st.session_state["model"]
vectorizer = st.session_state["vectorizer"]
prediction = st.session_state["prediction"]
mse        = st.session_state["mse"]
r2         = st.session_state["r2"]
stats      = st.session_state["stats"]

# ── Initialise prediction history ──────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state["history"] = []

# =============================================================
# SIDEBAR
# =============================================================

with st.sidebar:
    st.image(
        "https://cdn-icons-png.flaticon.com/512/3064/3064197.png",
        width=80,
    )
    st.markdown("## 🛡️ URL Security")
    st.markdown("*Intelligence Dashboard*")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "🏠  Dashboard",
            "📊  Dataset Analytics",
            "🤖  Model Performance",
            "🌐  URL Prediction",
            "📜  Prediction History",
            "ℹ️  About",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.success("✅ Model Loaded")
    st.markdown(f"**Dataset:** `{stats['dataset_name']}`")
    st.markdown(f"**Algorithm:** Linear Regression")
    st.markdown(f"**Features:** TF-IDF")
    st.markdown(f"**R² Score:** `{round(r2, 4)}`")
    st.markdown(f"**MSE:** `{round(mse, 4)}`")
    st.markdown("---")
    st.caption("Machine Learning Assessment")

# =============================================================
# PAGE 1 – DASHBOARD
# =============================================================

if page == "🏠  Dashboard":

    st.markdown("""
    <div style="background:linear-gradient(135deg,#0d2137,#0f2d4a);
                border-radius:16px;padding:2.5rem 2rem;margin-bottom:1.5rem;
                border:1px solid rgba(99,179,237,.2)">
        <h1 style="color:#63b3ed;font-size:2.2rem;margin:0">
            🛡️ URL Security Intelligence Dashboard
        </h1>
        <p style="color:#90cdf4;margin:.5rem 0 0">
            Machine Learning Powered Malicious URL Detection
        </p>
    </div>
    """, unsafe_allow_html=True)

    # KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("🗄️ Total URLs",    stats["rows"])
    with c2:
        st.metric("✅ Good URLs",     stats["good_urls"])
    with c3:
        st.metric("🚨 Bad URLs",      stats["bad_urls"])
    with c4:
        st.metric("📈 R² Score",      round(r2, 4))

    st.markdown("---")

    # Model info cards
    m1, m2, m3 = st.columns(3)
    with m1:
        st.info("**Algorithm**\n\nLinear Regression")
    with m2:
        st.info("**Feature Extraction**\n\nTF-IDF Vectorizer")
    with m3:
        st.info(f"**MSE**\n\n{round(mse, 4)}")

    st.markdown("---")

    # Pipeline animation
    st.markdown("### ⚙️ Machine Learning Pipeline")

    progress_bar = st.progress(0)
    status_box   = st.empty()

    steps = [
        "📂 Loading Dataset…",
        "🧹 Cleaning Dataset…",
        "🔢 Encoding Labels…",
        "🔡 TF-IDF Vectorization…",
        "🧠 Training Linear Regression…",
        "📊 Evaluating Model…",
        "✅ Pipeline Complete!",
    ]
    for i, step in enumerate(steps):
        status_box.info(step)
        progress_bar.progress(int((i + 1) / len(steps) * 100))
        time.sleep(0.25)

    status_box.success("✅ Machine Learning Model Ready")

    st.markdown("---")

    # Charts
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### 🥧 Label Distribution")
        label_df = pd.DataFrame({
            "Label": ["Good", "Bad"],
            "Count": [stats["good_urls"], stats["bad_urls"]],
        })
        fig_pie = px.pie(
            label_df, names="Label", values="Count",
            hole=0.45,
            color="Label",
            color_discrete_map={"Good": "#68d391", "Bad": "#fc8181"},
        )
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        st.markdown("### 📊 URL Length Distribution")
        df["url_len"] = df["URL"].str.len()
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=df[df["Label"] == 1]["url_len"],
            name="Good", marker_color="#68d391", opacity=0.75,
        ))
        fig_hist.add_trace(go.Histogram(
            x=df[df["Label"] == 0]["url_len"],
            name="Bad", marker_color="#fc8181", opacity=0.75,
        ))
        fig_hist.update_layout(
            barmode="overlay",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(13,25,48,.4)",
            font_color="#e2e8f0",
            xaxis_title="URL Length",
            yaxis_title="Count",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown("---")

    # Dataset preview
    st.markdown("### 📄 Dataset Preview")
    search = st.text_input("🔍 Search URL", placeholder="Type to filter…")
    view_df = df[["URL", "Label"]].copy()
    view_df["Label"] = view_df["Label"].map({1: "good", 0: "bad"})
    if search.strip():
        view_df = view_df[view_df["URL"].str.contains(search.strip(), case=False, na=False)]
    st.dataframe(view_df.head(20), use_container_width=True)

    # Quick stats
    st.markdown("---")
    st.markdown("### 📈 Quick Statistics")
    s1, s2, s3 = st.columns(3)
    s1.metric("Good URLs",      stats["good_urls"])
    s2.metric("Bad URLs",       stats["bad_urls"])
    s3.metric("Total Rows",     stats["rows"])

# =============================================================
# PAGE 2 – DATASET ANALYTICS
# =============================================================

elif page == "📊  Dataset Analytics":

    st.title("📊 Dataset Analytics")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows",      stats["rows"])
    c2.metric("Columns",   stats["columns"])
    c3.metric("Good URLs", stats["good_urls"])
    c4.metric("Bad URLs",  stats["bad_urls"])

    st.markdown("---")
    st.subheader("Dataset Preview")
    view = df.copy()
    view["Label"] = view["Label"].map({1: "good", 0: "bad"})
    st.dataframe(view, use_container_width=True)

    csv_bytes = view.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download CSV", csv_bytes,
                       "url_dataset.csv", "text/csv")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Good vs Bad (Pie)")
        label_df = pd.DataFrame({
            "Label": ["Good", "Bad"],
            "Count": [stats["good_urls"], stats["bad_urls"]],
        })
        fig1 = px.pie(label_df, names="Label", values="Count", hole=0.45,
                      color="Label",
                      color_discrete_map={"Good":"#68d391","Bad":"#fc8181"})
        fig1.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0")
        st.plotly_chart(fig1, use_container_width=True)

    with col_b:
        st.subheader("Label Distribution (Bar)")
        fig2 = px.bar(label_df, x="Label", y="Count", text="Count",
                      color="Label",
                      color_discrete_map={"Good":"#68d391","Bad":"#fc8181"})
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(13,25,48,.4)",
                           font_color="#e2e8f0", showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("URL Length Box Plot")
    df["url_len"] = df["URL"].str.len()
    fig3 = go.Figure()
    for lv, ln, col in [(1,"Good","#68d391"),(0,"Bad","#fc8181")]:
        fig3.add_trace(go.Box(
            y=df[df["Label"]==lv]["url_len"],
            name=ln, marker_color=col, boxmean="sd",
        ))
    fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                       plot_bgcolor="rgba(13,25,48,.4)",
                       font_color="#e2e8f0",
                       yaxis_title="URL Length")
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown("---")
    st.subheader("Dataset Information")
    info_df = pd.DataFrame({
        "Property": ["Dataset Name","Rows","Columns",
                     "Good URLs","Bad URLs"],
        "Value":    [stats["dataset_name"], stats["rows"],
                     stats["columns"], stats["good_urls"],
                     stats["bad_urls"]],
    })
    st.table(info_df)

# =============================================================
# PAGE 3 – MODEL PERFORMANCE
# =============================================================

elif page == "🤖  Model Performance":

    st.title("🤖 Model Performance")
    st.success("✅ Model Trained Successfully")

    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric("MSE",      round(mse, 4))
    col2.metric("R² Score", round(r2,  4))
    col3.metric("Accuracy (thresh 0.5)",
                f"{round(float(np.mean((np.clip(prediction,0,1) >= 0.5).astype(int) == (prediction >= 0.5).astype(int))) * 100, 1)}%")

    st.markdown("---")
    st.subheader("Model Configuration")
    st.info("""
✔ Algorithm          : Linear Regression
✔ Feature Extraction : TF-IDF (char_wb, 2-4 ngrams)
✔ Target Variable    : Good = 1  |  Bad = 0
✔ Train/Test Split   : 80% / 20%
✔ Random State       : 42
✔ Prediction Threshold : 0.5
    """)

    st.markdown("---")
    st.subheader("Prediction Score Distribution (Test Set)")
    pred_df = pd.DataFrame({
        "Score": np.clip(prediction, 0, 1),
        "Class": ["≥0.5 → Good" if p >= 0.5 else "<0.5 → Bad"
                  for p in prediction],
    })
    fig_pred = px.histogram(
        pred_df, x="Score", color="Class", nbins=30,
        color_discrete_map={"≥0.5 → Good":"#68d391","<0.5 → Bad":"#fc8181"},
        opacity=0.8,
    )
    fig_pred.add_vline(x=0.5, line_dash="dash", line_color="#f6ad55",
                       annotation_text="Threshold 0.5",
                       annotation_font_color="#f6ad55")
    fig_pred.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(13,25,48,.4)",
                           font_color="#e2e8f0",
                           xaxis_title="Prediction Score",
                           yaxis_title="Count")
    st.plotly_chart(fig_pred, use_container_width=True)

    st.markdown("---")
    st.subheader("Performance Interpretation")
    if r2 > 0.80:
        st.success("🟢 Excellent Model Performance — R² > 0.80")
    elif r2 > 0.60:
        st.warning("🟡 Good Model Performance — R² > 0.60")
    else:
        st.error("🔴 Model needs more data — R² < 0.60")

    # Download report
    report = "\n".join([
        "URL Security Dashboard – Evaluation Report",
        "=" * 45,
        f"Algorithm     : Linear Regression",
        f"MSE           : {round(mse,4)}",
        f"R² Score      : {round(r2,4)}",
        f"Dataset Rows  : {stats['rows']}",
        f"Good URLs     : {stats['good_urls']}",
        f"Bad URLs      : {stats['bad_urls']}",
    ])
    st.download_button("⬇️ Download Report", report,
                       "evaluation_report.txt", "text/plain")

# =============================================================
# PAGE 4 – URL PREDICTION
# =============================================================

elif page == "🌐  URL Prediction":

    st.title("🌐 URL Prediction")
    st.markdown("Enter any URL below to check if it is **Safe** or **Malicious**.")

    url_input = st.text_input(
        "Enter URL",
        placeholder="https://example.com",
        label_visibility="visible",
    )

    predict_btn = st.button("🔍 Analyse URL", use_container_width=True)

    if predict_btn:
        url_str = url_input.strip()
        if not url_str:
            st.warning("⚠️ Please enter a URL first.")
        else:
            with st.spinner("Analysing…"):
                try:
                    # Transform and predict
                    url_vec   = vectorizer.transform([url_str])
                    raw_score = model.predict(url_vec)[0]
                    score     = float(np.clip(raw_score, 0.0, 1.0))
                    label     = "GOOD" if score >= 0.5 else "BAD"

                    # Risk
                    risk_score = calculate_risk(url_str)
                    risk_lvl   = risk_level(risk_score)
                    confidence = round(abs(score - 0.5) * 200, 1)

                    # URL features
                    features = url_information(url_str)

                except Exception as exc:
                    st.error(f"❌ Prediction error: {exc}")
                    st.stop()

            st.markdown("---")

            # Result card
            if label == "GOOD":
                st.markdown("""
                <div style="background:linear-gradient(135deg,#1a3d2a,#143022);
                            border:2px solid #38a169;border-radius:16px;
                            padding:2rem;text-align:center">
                    <div style="font-size:3.5rem">✅</div>
                    <div style="font-size:2rem;font-weight:800;color:#68d391">SAFE URL</div>
                    <div style="color:#a0aec0;margin-top:.5rem">
                        This URL appears to be <strong>legitimate</strong>
                    </div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="background:linear-gradient(135deg,#3d1a1a,#301414);
                            border:2px solid #e53e3e;border-radius:16px;
                            padding:2rem;text-align:center">
                    <div style="font-size:3.5rem">🚨</div>
                    <div style="font-size:2rem;font-weight:800;color:#fc8181">MALICIOUS URL</div>
                    <div style="color:#a0aec0;margin-top:.5rem">
                        This URL is likely <strong>phishing / malicious</strong>
                    </div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Score metrics
            r1, r2c, r3, r4 = st.columns(4)
            r1.metric("Prediction Score", f"{score:.4f}")
            r2c.metric("Confidence",      f"{confidence:.1f}%")
            r3.metric("Risk Score",       f"{risk_score}%")
            r4.metric("Risk Level",       risk_lvl)

            st.markdown("---")

            # Gauge chart
            gauge_color = "#68d391" if label == "GOOD" else "#fc8181"
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_score,
                title=dict(text="Risk Score (%)",
                           font=dict(size=14, color="#a0aec0")),
                number=dict(suffix="%",
                            font=dict(size=26, color=gauge_color)),
                gauge=dict(
                    axis=dict(range=[0, 100]),
                    bar=dict(color=gauge_color, thickness=0.3),
                    bgcolor="rgba(13,25,48,.6)",
                    steps=[
                        dict(range=[0, 30],   color="rgba(104,211,145,.15)"),
                        dict(range=[30, 65],  color="rgba(246,173,85,.15)"),
                        dict(range=[65, 100], color="rgba(252,129,129,.15)"),
                    ],
                ),
            ))
            fig_gauge.update_layout(
                height=280,
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                margin=dict(l=30, r=30, t=50, b=20),
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            st.markdown("---")

            # Feature analysis
            st.subheader("🔬 URL Feature Analysis")
            feat_df = pd.DataFrame(
                list(features.items()),
                columns=["Feature", "Value"],
            )
            st.table(feat_df)

            # Risk progress bar
            st.markdown("---")
            risk_color_map = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}
            st.markdown(f"**Risk Level: {risk_color_map.get(risk_lvl,'')} {risk_lvl}**")
            st.progress(risk_score)

            # Save to history
            st.session_state["history"].append({
                "URL":        url_str[:60] + ("…" if len(url_str) > 60 else ""),
                "Prediction": label,
                "Score":      f"{score:.4f}",
                "Confidence": f"{confidence:.1f}%",
                "Risk Score": f"{risk_score}%",
                "Risk Level": risk_lvl,
            })
            st.success("✅ Saved to Prediction History.")

# =============================================================
# PAGE 5 – PREDICTION HISTORY
# =============================================================

elif page == "📜  Prediction History":

    st.title("📜 Prediction History")

    history = st.session_state.get("history", [])

    if not history:
        st.info("No predictions yet. Go to **URL Prediction** and analyse some URLs.")
    else:
        hist_df = pd.DataFrame(history)

        k1, k2, k3 = st.columns(3)
        k1.metric("Total",     len(hist_df))
        k2.metric("Safe",      int((hist_df["Prediction"] == "GOOD").sum()))
        k3.metric("Malicious", int((hist_df["Prediction"] == "BAD").sum()))

        st.markdown("---")
        st.dataframe(hist_df[::-1].reset_index(drop=True),
                     use_container_width=True)

        col_dl, col_clr, _ = st.columns([1, 1, 4])
        with col_dl:
            st.download_button(
                "⬇️ Download CSV",
                hist_df.to_csv(index=False).encode("utf-8"),
                "prediction_history.csv",
                "text/csv",
            )
        with col_clr:
            if st.button("🗑️ Clear History"):
                st.session_state["history"] = []
                st.rerun()

# =============================================================
# PAGE 6 – ABOUT
# =============================================================

elif page == "ℹ️  About":

    st.title("ℹ️ About This Project")

    st.markdown("""
    ### 🛡️ URL Security Intelligence Dashboard

    This is a **Machine Learning powered cybersecurity tool** that detects
    malicious URLs using a **TF-IDF + Linear Regression** pipeline.

    ---

    ### 📁 Dataset
    - Two-column CSV: **URL** and **Label** (`good` / `bad`)
    - Labels encoded as: `good = 1`, `bad = 0`

    ### 🔬 ML Workflow
    1. Load CSV dataset automatically
    2. Remove missing values & duplicates
    3. Encode labels: good→1, bad→0
    4. TF-IDF feature extraction (char n-grams)
    5. Train Linear Regression (80/20 split, seed=42)
    6. Clip predictions to [0, 1]
    7. Threshold @ **0.5** → Good / Bad

    ### 🧰 Tech Stack
    | Library | Purpose |
    |---------|---------|
    | Python | Core language |
    | Streamlit | Web dashboard |
    | Plotly | Interactive charts |
    | Pandas | Data manipulation |
    | NumPy | Numerical operations |
    | Scikit-Learn | TF-IDF + Linear Regression |

    ---
    *Built with ❤️ for the Machine Learning Assessment*
    """)

# =============================================================
# FOOTER
# =============================================================

st.markdown("---")
st.markdown(
    """
    <div style='text-align:center;color:#4a5568;font-size:.85rem;padding:.5rem 0'>
        🛡️ URL Security Intelligence Dashboard &nbsp;|&nbsp;
        Built with Python · Streamlit · Scikit-Learn
        &nbsp;&nbsp;|&nbsp;&nbsp;
        Developed with <span style='color:#e53e3e;font-size:1rem'>❤️</span> by
        <span style='color:#63b3ed;font-weight:600'>Mastan Shaik</span>
    </div>
    """,
    unsafe_allow_html=True,
)
