# ⚙️ Industrial AI: GPU-Accelerated Pump Predictive Maintenance

An end-to-end industrial telemetry pipeline and interactive Business Intelligence (BI) dashboard for **rotating equipment predictive maintenance** and **unsupervised anomaly detection**, accelerated end-to-end on **NVIDIA GPUs**.

---

## 🏗️ System Architecture

1. **GPU Data Ingestion & Cleaning (`cuDF`):**
   - Loads high-frequency SCADA sensor telemetry (`220,320` minute-level records across 52 sensors) directly into GPU VRAM.
   - Drops dead sensors (`sensor_15`) and applies causal time-series imputation (`ffill` -> `bfill`).
2. **Proactive Target Engineering:**
   - Engineers a **120-minute (2-hour) early warning horizon** prior to catastrophic `BROKEN` events, transforming reactive alerts into actionable maintenance lead time.
3. **Unsupervised Anomaly Detection (`cuML PCA`):**
   - Trains Principal Component Analysis strictly on healthy baseline operations to learn normal multi-sensor correlations.
   - Computes Mean Squared Reconstruction Error (`anomaly_score`) to detect unseen behavioral deviations.
4. **Supervised Failure Forecasting (`XGBoost CUDA`):**
   - Fuses raw sensor telemetry with the unsupervised `anomaly_score`.
   - Trains a GPU-accelerated histogram gradient boosted classifier (`tree_method="hist"`, `device="cuda"`) weighted for severe industrial class imbalance.
5. **Interactive Operations Dashboard (`Streamlit` + `Plotly`):**
   - Real-time KPI monitoring, failure probability timeline, root-cause sensor ranking, and an interactive **What-If Risk Simulator**.

---

## 📂 Repository Structure

```text
industrial-pump-ai-gpu/
├── gpu_telemetry_pipeline.py   # End-to-end GPU pipeline (cuDF, cuML PCA, XGBoost CUDA)
├── app.py                      # Interactive Industrial BI Dashboard (Streamlit + Plotly)
├── models/
│   └── pump_xgb_gpu.json       # Trained XGBoost GPU model artifact
├── data/
│   └── pump_processed_gpu.parquet # Processed telemetry & predictions
├── requirements.txt            # Project dependencies
└── README.md                   # Technical documentation & architecture
```

---

## 🚀 Quickstart

### 1. Run the GPU Training & Telemetry Pipeline
```bash
python gpu_telemetry_pipeline.py
```

### 2. Launch the Interactive Dashboard
```bash
streamlit run app.py
```
