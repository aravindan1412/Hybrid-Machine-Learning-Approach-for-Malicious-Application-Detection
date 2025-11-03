## Hybrid Malware Detector

This project implements a hybrid machine learning approach for malicious application detection by combining:

- LSTM sequence model over behavioral time-series signals
- XGBoost classifier over aggregated sequence statistics and static features

The two models are fused into a dynamic malware risk score with calibration and a sensitivity control to reduce false positives in IT/OT environments.

### Features
- Data preprocessing for sequences and static features
- Feature ranking (mutual information, permutation importance)
- LSTM (Keras/TensorFlow) and XGBoost models
- Hybrid probability fusion with isotonic calibration
- Training and prediction CLIs
- Synthetic dataset generator

### Setup
```bash
pip install -r requirements_hybrid.txt
```

### Generate Synthetic Data
```bash
python -m hybrid_malware_detector.examples.generate_synthetic --out data.npz --n 6000
```

### Train
```bash
python -m hybrid_malware_detector.train --npz data.npz
```
Artifacts are saved to `artifacts/`.

### Predict
```bash
python -m hybrid_malware_detector.predict --npz data.npz --artifacts artifacts
```

### Inputs
- `X_seq`: float32 array of shape `[n_samples, sequence_length, n_seq_features]`
- `X_static`: float32 array of shape `[n_samples, n_static_features]`
- `y`: int array of shape `[n_samples]` with 0/1 labels (train only)

### Notes on False-Positive Reduction
- Adjust sensitivity in `hybrid_malware_detector/config.py` (`InferenceConfig.sensitivity`) to bias risk conservatively.
- Calibration (`IsotonicRegression`) aligns combined probabilities with observed frequencies.

### Efficiency Options (config.py)
- `use_gru`: swap LSTM for GRU (faster, similar accuracy)
- `use_lightgbm`: swap XGBoost for LightGBM (faster on many datasets)
- `sequence_stats`: `basic` (mean/std/min/max) or `rich` (adds skew/kurtosis + FFT energy)
- `use_platt_scaling`: use Platt scaling instead of isotonic for calibration

Example: enable GRU + LightGBM and rich stats
```python
from hybrid_malware_detector.config import TrainingConfig
cfg = TrainingConfig(use_gru=True, use_lightgbm=True, sequence_stats="rich", use_platt_scaling=True)
```

## ONNX Export and Runtime
- Training now attempts to export ONNX:
  - `artifacts/sequence_model.onnx`
  - `artifacts/tree_model.onnx`
- Predict with ONNX Runtime (CPU):
```bash
python -m hybrid_malware_detector.predict_onnx --npz data.npz --artifacts artifacts
```

Install extras if missing:
```bash
pip install tf2onnx skl2onnx onnxruntime onnxmltools
```

## Rust-Accelerated Sequence Stats (optional)
Build the `seqstats` Python extension (requires Rust toolchain):
```bash
cd rust_seqstats
cargo build --release
# Copy built .pyd/.so into Python path or set PYTHONPATH to target dir
```
If found, training/prediction will use the Rust fast path automatically when `sequence_stats="rich"`.

## Minimal Rust Serving (optional)
Build and run the Actix service that loads ONNX models and serves predictions:
```bash
cd serving
cargo run --release
# POST JSON with X_seq and X_static to http://127.0.0.1:8080/predict
```

## Tech Stack
- Languages
  - Python (training, preprocessing, CLIs, hybrid scoring)
  - Rust (optional: fast seq stats via pyo3; Actix-web serving)
- Python ML/DS Libraries
  - TensorFlow/Keras (LSTM/GRU sequence model)
  - XGBoost and LightGBM (tree-based classifier)
  - scikit-learn (scalers, feature ranking, calibration)
  - NumPy, SciPy (vectorized math, FFT)
  - ONNX ecosystem: tf2onnx, skl2onnx, onnxmltools, onnxruntime (export + runtime)
- Build & Interop
  - pip (requirements), Cargo (Rust), pyo3 (Python ↔ Rust)
- Optional Serving
  - Actix-web (Rust) + onnxruntime for low-latency inference

## Troubleshooting (Windows)
- If `pip` warns about scripts not on PATH, add `%AppData%\Python\Python312\Scripts` to PATH or ignore if not needed.
- TensorFlow / tf2onnx / protobuf versions can conflict. If ONNX export fails, use the Python predictor or create a dedicated venv for export with pinned versions.
- For Rust pyo3 module, ensure Rust toolchain is installed (rustup) and copy the built `.pyd` into a directory on `PYTHONPATH`.

### License
MIT



