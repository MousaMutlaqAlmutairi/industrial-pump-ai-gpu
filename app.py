import os
import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Configure Streamlit page layout for wide industrial monitoring view
st.set_page_config(
    page_title="Industrial AI - Pump Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

# Header section
st.title("⚙️ Industrial AI: Pump Predictive Maintenance & Anomaly Detection")
st.markdown("**Real-Time Rotating Equipment Monitoring (`cuDF`), Unsupervised Anomaly Detection (`cuML PCA`), and Failure Forecasting (`XGBoost CUDA`)**")
st.divider()

# Define artifact paths matching the repository directory structure
DATA_PATH = os.path.join("data", "pump_processed_gpu.parquet")
MODEL_PATH = os.path.join("models", "pump_xgb_gpu.json")

# Load processed telemetry and trained XGBoost model using Streamlit caching for low latency
@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        st.error(f"Processed data not found at '{DATA_PATH}'. Please run 'gpu_telemetry_pipeline.py' first.")
        st.stop()
    df = pd.read_parquet(DATA_PATH)
    # Downsample every 5 minutes for responsive browser rendering while keeping all actual failure events
    df_sampled = df[(df.index % 5 == 0) | (df['is_broken'] == 1)].copy()
    return df, df_sampled

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Trained model not found at '{MODEL_PATH}'. Please run 'gpu_telemetry_pipeline.py' first.")
        st.stop()
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    return model

df_full, df_plot = load_data()
model = load_model()

sensor_cols = [c for c in df_full.columns if c.startswith('sensor_')]
features = sensor_cols + ['anomaly_score']

# Sidebar controls for interactive timeline exploration
st.sidebar.header("🎛️ Telemetry Controls")
selected_window = st.sidebar.slider(
    "Timeline Display Window (Data Points):",
    min_value=1000,
    max_value=len(df_plot),
    value=min(15000, len(df_plot)),
    step=1000
)

view_df = df_plot.iloc[:selected_window]

# Top KPI metrics row summarizing system health and model detections
col1, col2, col3, col4 = st.columns(4)
total_records = len(df_full)
total_anomalies = int(df_full['is_anomaly'].sum())
total_failures = int(df_full['is_broken'].sum())
high_risk_alerts = int((df_full['failure_probability'] > 0.75).sum())

col1.metric("Telemetry Processed (cuDF)", f"{total_records:,}")
col2.metric("Anomalies Detected (cuML PCA)", f"{total_anomalies:,}")
col3.metric("Recorded Breakdowns (BROKEN)", f"{total_failures}")
col4.metric("Early Warning Alerts (>75%)", f"{high_risk_alerts:,}", delta="120-Min Horizon", delta_color="inverse")

st.divider()

# Time-series dual subplot: Predicted Failure Probability & Unsupervised Anomaly Score
st.subheader("📈 Trend Analysis: Failure Probability & Anomaly Score Over Time")

fig = make_subplots(
    rows=2, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.1,
    subplot_titles=(
        "Predicted Failure Probability within 120 Mins (XGBoost GPU)",
        "Unsupervised Behavioral Deviation - Anomaly Score (cuML PCA)"
    )
)

# Trace 1: Predicted failure probability
fig.add_trace(
    go.Scatter(
        x=view_df['timestamp'], y=view_df['failure_probability'],
        name="Failure Probability", line=dict(color='#EF553B', width=1.5)
    ),
    row=1, col=1
)

# Overlay ground-truth failure timestamps
broken_points = view_df[view_df['is_broken'] == 1]
fig.add_trace(
    go.Scatter(
        x=broken_points['timestamp'], y=broken_points['failure_probability'],
        mode='markers', name="Actual Breakdown (BROKEN)",
        marker=dict(color='black', size=10, symbol='x')
    ),
    row=1, col=1
)

# Trace 2: Unsupervised PCA reconstruction error
fig.add_trace(
    go.Scatter(
        x=view_df['timestamp'], y=view_df['anomaly_score'],
        name="Anomaly Score", line=dict(color='#636EFA', width=1.2)
    ),
    row=2, col=1
)

fig.update_layout(height=550, template="plotly_white", hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)

# Bottom section: Root Cause Feature Importance & Real-Time What-If Simulator
col_left, col_right = st.columns([1.2, 1])

with col_left:
    st.subheader("🔍 Root-Cause Diagnostics: Top Contributing Sensors")
    importances = pd.DataFrame({
        'Feature': features,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False).head(10)

    fig_imp = px.bar(
        importances.iloc[::-1],
        x='Importance', y='Feature',
        orientation='h',
        color='Importance',
        color_continuous_scale='Reds',
        title="Top 10 Features Driving Failure Risk"
    )
    fig_imp.update_layout(height=400, template="plotly_white")
    st.plotly_chart(fig_imp, use_container_width=True)

with col_right:
    st.subheader("🧪 Live What-If Risk Simulator")
    st.markdown("Adjust the top 3 critical sensor readings to evaluate real-time **XGBoost** risk inference:")

    top_3_sensors = importances['Feature'].head(3).tolist()
    sample_row = df_full[features].median().to_frame().T

    for sensor in top_3_sensors:
        min_val = float(df_full[sensor].min())
        max_val = float(df_full[sensor].max())
        med_val = float(df_full[sensor].median())
        sample_row[sensor] = st.slider(f"{sensor} Reading", min_val, max_val, med_val)

    # Execute real-time inference on simulated sensor inputs
    pred_prob = float(model.predict_proba(sample_row)[0][1])

    st.markdown("### Real-Time Assessment:")
    if pred_prob > 0.7:
        st.error(f"🚨 CRITICAL RISK! Impending Failure Probability: {pred_prob*100:.1f}%")
    elif pred_prob > 0.3:
        st.warning(f"⚠️ WARNING: Unstable Behavior Detected. Failure Probability: {pred_prob*100:.1f}%")
    else:
        st.success(f"✅ NORMAL OPERATION: System Healthy. Failure Probability: {pred_prob*100:.1f}%")
