import os
import cudf
import cupy as cp
import numpy as np
import xgboost as xgb
from cuml.decomposition import PCA
from cuml.model_selection import train_test_split
from cuml.metrics import roc_auc_score

# ==============================================================================
# 1. GPU DATA INGESTION & CLEANING (cuDF)
# ==============================================================================
import kagglehub

# Load raw SCADA sensor data directly into GPU VRAM to avoid CPU-GPU memory transfer bottlenecks
# downloads the dataset
path = kagglehub.dataset_download("nphantawee/pump-sensor-data")
gdf = cudf.read_csv(os.path.join(path, "sensor.csv"))



# Drop non-informative index column and sensor_15 (100% null across the entire timeline)
cols_to_drop = ['Unnamed: 0', 'sensor_15']
gdf = gdf.drop(columns=[c for c in cols_to_drop if c in gdf.columns])

# Convert timestamp strings to datetime objects and sort chronologically to preserve temporal order
gdf['timestamp'] = cudf.to_datetime(gdf['timestamp'])
gdf = gdf.sort_values('timestamp').reset_index(drop=True)

# Identify sensor columns and apply a 3-step GPU imputation strategy for time-series continuity:
# 1. ffill(): Propagates the last valid sensor reading forward during brief signal drops (prevents future data leakage).
# 2. bfill(): Fills missing values at the very beginning of the timeline where no prior reading exists.
# 3. fillna(0): Acts as a final safety fallback if an entire sensor column is completely null (100% NaN), preventing GPU math/PCA errors.
sensor_cols = [c for c in gdf.columns if c.startswith('sensor_')]
gdf[sensor_cols] = gdf[sensor_cols].ffill().bfill().fillna(0)

# ==============================================================================
# 2. PREDICTIVE TARGET ENGINEERING (EARLY WARNING HORIZON)
# ==============================================================================
# Identify exact timestamps where the pump entered a catastrophic 'BROKEN' state
gdf['is_broken'] = (gdf['machine_status'] == 'BROKEN').astype('int32')

# Create a 120-minute (2-hour) predictive horizon prior to each failure event:
# Predicting the exact moment of failure is reactive; flagging the 2-hour window before failure
# transforms the model into a proactive tool, giving maintenance teams actionable lead time.
broken_indices = gdf[gdf['is_broken'] == 1].index.to_numpy()
early_warning = np.zeros(len(gdf), dtype=np.int32)

for idx in broken_indices:
    start_window = max(0, idx - 120)
    early_warning[start_window:idx] = 1

gdf['early_warning'] = early_warning

# Exclude 'RECOVERING' (active maintenance/startup) and 'BROKEN' states from training:
# Training exclusively on 'NORMAL' operational states ensures the model learns subtle pre-failure
# degradation signatures rather than trivial post-breakdown sensor shutdown patterns.
train_gdf = gdf[gdf['machine_status'] == 'NORMAL'].copy()

# ==============================================================================
# 3. UNSUPERVISED ANOMALY DETECTION (cuML PCA RECONSTRUCTION ERROR)
# ==============================================================================
# Standardize sensor readings (Z-score normalization) on GPU:
# PCA is variance-sensitive; scaling ensures high-magnitude sensors (e.g., pressure) do not dominate
# low-magnitude sensors (e.g., vibration). replace(0, 1) prevents NaN from constant/dead sensors.
mean_vals = train_gdf[sensor_cols].mean()
std_vals = train_gdf[sensor_cols].std().replace(0, 1)

gdf_norm = (gdf[sensor_cols] - mean_vals) / std_vals
train_norm = (train_gdf[sensor_cols] - mean_vals) / std_vals

# Fit cuML PCA strictly on healthy baseline data (NORMAL state & outside the 2-hour pre-failure window):
# The top 5 principal components capture the normal operational subspace (correlations between healthy sensors).
healthy_norm = train_norm[train_gdf['early_warning'] == 0]
pca = PCA(n_components=5)
pca.fit(healthy_norm)

# Project all data into the healthy subspace and reconstruct it back:
# High Mean Squared Reconstruction Error indicates that sensor correlations have broken down,
# serving as a robust, unsupervised 'Anomaly Score' even for unseen failure modes.
reconstructed = pca.inverse_transform(pca.transform(gdf_norm))
gdf['anomaly_score'] = ((gdf_norm - reconstructed) ** 2).mean(axis=1)

# Flag the top 5% highest reconstruction errors (95th percentile) as operational anomalies
threshold = gdf['anomaly_score'].quantile(0.95)
gdf['is_anomaly'] = (gdf['anomaly_score'] > threshold).astype('int32')

# ==============================================================================
# 4. SUPERVISED FAILURE PREDICTION (XGBOOST ON NVIDIA CUDA)
# ==============================================================================
# Feature Fusion: Combine raw sensor telemetry with the unsupervised 'anomaly_score'
# to give the gradient boosted trees both local sensor values and global system health context.
features = sensor_cols + ['anomaly_score']
clean_data = gdf[gdf['machine_status'] == 'NORMAL']

X = clean_data[features]
y = clean_data['early_warning']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Address severe industrial class imbalance (rare failures vs. abundant normal operation):
# scale_pos_weight penalizes false negatives heavily so the model prioritizes catching impending failures.
pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))

# Train XGBoost using GPU-accelerated histogram binning (tree_method="hist", device="cuda")
model = xgb.XGBClassifier(
    n_estimators=250,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=pos_weight,
    tree_method="hist",
    device="cuda",
    eval_metric="auc",
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate discriminative power using ROC-AUC directly on GPU memory
preds_proba = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, preds_proba)
print(f"Early Warning Model ROC-AUC Score: {auc:.4f}")

# Generate continuous failure risk probabilities across the entire timeline and export artifacts
gdf['failure_probability'] = model.predict_proba(gdf[features])[:, 1]

model.save_model("pump_xgb_gpu.json")
gdf.to_parquet("pump_processed_gpu.parquet")
print("GPU pipeline completed: Model and processed telemetry saved successfully.")
