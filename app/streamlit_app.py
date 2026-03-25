
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.config import PREDICTIONS_PATH, FEATURE_IMPORTANCE_PATH, METRICS_PATH

st.set_page_config(page_title="VisionBrain AI", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.8rem; padding-bottom: 2rem;}
div[data-testid="stMetricValue"] {font-size: 2rem;}
html, body, [class*="css"] {font-family: Inter, Arial, sans-serif;}
</style>
""", unsafe_allow_html=True)

st.title("VisionBrain AI")
st.subheader("Multimodal AI system for fused satellite-style, weather, and metadata risk inference")

if not PREDICTIONS_PATH.exists():
    st.warning("Run `python -m src.pipeline` first.")
    st.stop()

df = pd.read_csv(PREDICTIONS_PATH)
fi = pd.read_csv(FEATURE_IMPORTANCE_PATH)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Samples", len(df))
m2.metric("High Risk", int((df["predicted_risk_class"] == "High").sum()))
m3.metric("Medium Risk", int((df["predicted_risk_class"] == "Medium").sum()))
m4.metric("Low Risk", int((df["predicted_risk_class"] == "Low").sum()))

left, right = st.columns([1.2, 0.8])

with right:
    st.markdown("### System Summary")
    st.info(
        "VisionBrain AI fuses satellite-style image-derived signals, environmental conditions, "
        "and structured metadata to predict region-level risk."
    )
    st.markdown("### Top Fused Signals")
    st.dataframe(fi.head(12), use_container_width=True, hide_index=True)

with left:
    st.markdown("### Sample Explorer")
    sample_id = st.selectbox("Select sample", df["sample_id"].tolist())
    row = df[df["sample_id"] == sample_id].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted Risk", row["predicted_risk_class"])
    c2.metric("Rainfall", f"{row['rainfall']:.1f}")
    c3.metric("Urban Density", f"{row['urban_density']:.2f}")

    st.dataframe(
        pd.DataFrame({
            "signal": [
                "landcover", "region", "temperature", "elevation", "vegetation_index",
                "slope", "infrastructure_proximity", "img_mean", "texture_score", "bright_ratio"
            ],
            "value": [
                row["landcover"], row["region"], row["temperature"], row["elevation"], row["vegetation_index"],
                row["slope"], row["infrastructure_proximity"], row["img_mean"], row["texture_score"], row["bright_ratio"]
            ]
        }),
        use_container_width=True,
        hide_index=True
    )

st.markdown("### Risk Distribution")
a1, a2 = st.columns(2)

with a1:
    counts = df["predicted_risk_class"].value_counts()
    fig = plt.figure(figsize=(7, 4.5))
    plt.bar(counts.index, counts.values)
    plt.ylabel("Count")
    plt.title("Predicted Risk Class Distribution")
    st.pyplot(fig)

with a2:
    lc = df.groupby(["landcover", "predicted_risk_class"]).size().unstack(fill_value=0)
    fig2 = plt.figure(figsize=(8, 4.5))
    lc.plot(kind="bar", ax=plt.gca())
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Samples")
    plt.title("Risk by Landcover")
    st.pyplot(fig2)

st.markdown("### Priority Samples")
show_cols = [
    "sample_id", "predicted_risk_class", "risk_score", "landcover", "region",
    "rainfall", "urban_density", "vegetation_index", "pred_high_prob"
]
show_cols = [c for c in show_cols if c in df.columns]
top_df = df.sort_values(by="pred_high_prob" if "pred_high_prob" in df.columns else "risk_score", ascending=False).head(20)
st.dataframe(top_df[show_cols], use_container_width=True, hide_index=True)

if METRICS_PATH.exists():
    st.markdown("### Model Metrics")
    st.code(METRICS_PATH.read_text(encoding="utf-8"))
