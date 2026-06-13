# Epilepsy Detection from EEG (Hybrid CNN-LSTM-Transformer)

This repository contains an EEG-based epilepsy (seizure) detection system: a FastAPI backend that loads a hybrid CNN → BiLSTM → Transformer model and a React frontend for uploading EDF files and visualizing predictions and explainability outputs.

**Key features:**

- End-to-end pipeline for inference on EDF recordings (sliding window inference, seizure-interval aggregation).
- Hybrid model combining 1D-CNN, bidirectional LSTM and Transformer encoder for temporal and spatial EEG features.
- Integrated Gradients explainability for channel- and time-wise importance.

---

**Repository Structure**

- `backend/` : Python FastAPI server, model definition, and utilities.
  - `main.py` : FastAPI app and EDF processing pipeline.
  - `model.py` : Model definition (`CNN_LSTM_Transformer`) and Integrated Gradients helper.
  - `requirements.txt` : Python dependencies.
- `frontend/` : React + Vite frontend to upload EDF files and display results.
- `epilepsy-for-reserach-paper.ipynb` : Notebook in the repo root (notes / experiments).

---

**Quick Start (Local)**

Prerequisites:

- Python 3.8+ (virtualenv recommended)
- Node.js 18+ and npm
- GPU recommended for training, but CPU works for inference (slower).

Backend setup:

1. Create and activate virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # PowerShell
# or: .\.venv\Scripts\activate  # cmd.exe
```

2. Install Python dependencies:

```bash
pip install -r backend/requirements.txt
```

3. Place model weights at project root as `best_hybrid_model.pt` (exported via `torch.save(model.state_dict())`).

4. Start the API:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

The API endpoints:

- `GET /` — health check
- `POST /run_full_edf` — upload an EDF file (`multipart/form-data`) and receive:
  - `text_output` : human-readable summary and detected intervals
  - `graphs` : base64 PNG images for seizure probability, sustained seizure view, channel importance, temporal importance

Frontend setup:

1. Install and run frontend:

```bash
cd frontend
npm install
npm run dev
```

2. Open the Vite dev URL (usually `http://localhost:5173`) and upload EDF files. Ensure the frontend points to your backend URL (default assumes `http://localhost:8000`).

---

**Data / Expected Inputs**

- The API reads EDF files via `mne` and selects a canonical set of channels (see `backend.main.CH_LABELS`). If exact matches are not found, the endpoint attempts best-effort mapping; if fewer than 18 channels are available the call may return an error.
- Internally the model receives windows of shape `(B, C, T)` where `C=18` channels and `T=WIN_SAMPLES` (by default 8s @ 256Hz = 2048 samples). Inference uses sliding windows with `STEP_SEC=4` seconds.

---

**Model Architecture (Detailed)**

Model class: `CNN_LSTM_Transformer` (see `backend/model.py`). Key hyperparameters (defaults in code):

- `CHANNELS = 18` — input channels
- `TIMESTEPS = 2048` — default samples per window (8s @ 256Hz)
- `CNN_OUT = 64` — output channels from CNN stack
- `LSTM_HID = 128` — LSTM hidden size (bidirectional)
- `TRANS_DIM = 128` — Transformer embedding/projection dim
- `N_HEADS = 4`, `N_LAYERS = 2`, `DROPOUT = 0.2`

Forward pass overview:

1. Input: tensor shape `(B, C, T)` where `C=18` and `T` is the window length.
2. CNN stage: `Conv1d` stack applied over the time-axis (per-channel convolution), with BatchNorm, ReLU and MaxPool; produces shape `(B, C', T')` where `C' = CNN_OUT`.
3. Permute to `(B, T', C')` and feed into a bidirectional LSTM (`hidden_size=LSTM_HID`, `bidirectional=True`) → output `(B, T', 2*LSTM_HID)`.
4. Linear projection `proj` reduces `2*LSTM_HID` to `TRANS_DIM` per time-step → `(B, T', TRANS_DIM)`.
5. Transformer encoder (stack of `N_LAYERS` `TransformerEncoderLayer`) models longer-range temporal attention across the window.
6. Global average pooling over time: `(B, TRANS_DIM)` then fully-connected classifier → single logit per example.
7. At inference the code applies a sigmoid to get per-window seizure probability.

Loss & training notes (recommended):

- Use `BCEWithLogitsLoss` (if training from logits) or `BCELoss` with pre-sigmoid outputs.
- Optimizer: `Adam` with learning rate ~1e-4 (see `LR` constant in `model.py`).
- Typical minibatch `BATCH_SIZE = 32`, `EPOCHS = 30` (adjust per dataset size / compute).

Interpretability:

- The repo implements an `integrated_gradients()` helper in `model.py`. Given an input window and a baseline (zero signal), it approximates attributions per-channel and per-timepoint by integrating gradients. The API aggregates per-window IG to produce channel importance and temporal importance plots.

---

**Inference Pipeline (as implemented in `backend/main.py`)**

1. Read EDF with `mne.io.read_raw_edf()` and map channel names to `CH_LABELS`.
2. Rescale signals (the code multiplies by 1e6 to convert volts → microvolts if necessary).
3. Slide a window of `WIN_SEC=8`s across the recording with `STEP_SEC=4`s and compute `p = sigmoid(model(x))` per window.
4. Threshold per-window probabilities at `0.5` to obtain binary detections.
5. Merge contiguous detections into intervals and keep only those ≥ `MIN_SEIZURE_DURATION` (default 20s).
6. For positively detected windows, compute Integrated Gradients and aggregate channel/time importance across detections.

---

**How to Train (recommended workflow)**

1. Prepare training arrays: `X` of shape `(N, C, T)` and `y` of shape `(N,)` with binary labels. `C` must match `CH_LABELS` ordering.
2. Use a PyTorch Dataset / DataLoader (an example `EEGDataset` is included in `backend/model.py`).
3. Training skeleton (example):

```python
from backend.model import CNN_LSTM_Transformer, EEGDataset
import torch

model = CNN_LSTM_Transformer().to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = torch.nn.BCEWithLogitsLoss()

for epoch in range(epochs):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        opt.zero_grad(); loss.backward(); opt.step()

    # validate, compute ROC AUC / accuracy, save best model
    torch.save(model.state_dict(), 'best_hybrid_model.pt')
```

Notes:

- If your dataset is imbalanced (seizure vs non-seizure), use weighted sampling, class weights, or focal loss.
- Consider augmentations: additive noise, slight channel dropout, random cropping, or frequency-domain augmentations.

---

**Evaluation**

- Recommended metrics: `ROC AUC`, `Accuracy`, `Precision`, `Recall`, `F1-score`, and per-recording sensitivity (detection of sustained seizure intervals).
- Use sliding-window aggregation (as implemented) to measure detection latency and false-positive rate per hour.

---

**Troubleshooting & Tips**

- Model fails to load: ensure `best_hybrid_model.pt` exists in the working directory and matches the `CNN_LSTM_Transformer` state dict (remove any `module.` prefixes if saved from DataParallel — `main.py` already tries to handle this).
- Channel mismatch: EDF channel names vary; check `backend.main.CH_LABELS` and adjust mapping if your EDF uses different channel labels.
- Integrated Gradients slow on CPU: IG (and Captum) are compute-heavy — limit the number of windows or run on GPU.

---

**Contributing & Extending**

- To add a training script, create `backend/train.py` that loads `.npy` arrays or EDF-derived windows and follows the skeleton above.
- Consider adding CLI args or config files to control hyperparameters, window size, thresholding, and model path.

---

**Acknowledgements & References**

- Portions of the pipeline use `mne`, `torch`, and `captum` for signal I/O, modeling, and interpretability.

---

**License**

- This project does not include an explicit license file. Add a `LICENSE` if you plan to share publicly; otherwise treat it as private by default.
