
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import matplotlib.pyplot as plt
from tqdm import tqdm
import mne
import re
import io
import base64

# ---------------- CONFIG ----------------
DATA_PATH  = "c:/Users/vatsa/OneDrive/Documents/aiml_project_epilepsy/backend/signal_samples.npy" # Adjusted path assumption
LABEL_PATH = "c:/Users/vatsa/OneDrive/Documents/aiml_project_epilepsy/backend/is_sz.npy" # Adjusted path assumption

BATCH_SIZE = 32
EPOCHS     = 30
LR         = 1e-4

TIMESTEPS  = 2048
CHANNELS   = 18

CNN_OUT    = 64
LSTM_HID   = 128
TRANS_DIM  = 128
N_HEADS    = 4
N_LAYERS   = 2
DROPOUT    = 0.2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= CHANNEL ORDER =================
CH_LABELS = [
    'FP1-F7','F7-T7','T7-P7','P7-O1',
    'FP1-F3','F3-C3','C3-P3','P3-O1',
    'FP2-F4','F4-C4','C4-P4','P4-O2',
    'FP2-F8','F8-T8','T8-P8','P8-O2',
    'FZ-CZ','CZ-PZ'
]

# ---------------- DATASET ----------------
class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ---------------- MODEL ----------------
class CNN_LSTM_Transformer(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(CHANNELS, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, CNN_OUT, kernel_size=5, padding=2),
            nn.BatchNorm1d(CNN_OUT),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )

        self.lstm = nn.LSTM(
            input_size=CNN_OUT,
            hidden_size=LSTM_HID,
            batch_first=True,
            bidirectional=True
        )

        self.proj = nn.Linear(LSTM_HID * 2, TRANS_DIM)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=TRANS_DIM,
            nhead=N_HEADS,
            dropout=DROPOUT,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, N_LAYERS)

        self.classifier = nn.Sequential(
            nn.Linear(TRANS_DIM, 64),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        x = self.cnn(x)           # (B, C, T')
        x = x.permute(0, 2, 1)    # (B, T', C)

        x, _ = self.lstm(x)       # (B, T', 2H)
        x = self.proj(x)          # (B, T', D)

        x = self.transformer(x)  # (B, T', D)
        x = x.mean(dim=1)         # Global average pooling

        return self.classifier(x).squeeze(1)

def integrated_gradients(model, x, baseline, steps=30):
    """
    Integrated Gradients for one EEG window
    x        : (1, C, T)
    baseline : (1, C, T)
    """

    # --- cuDNN RNN backward FIX ---
    model.train()  # required for cuDNN LSTM backward

    # Freeze BatchNorm and Dropout (deterministic)
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            m.eval()
        if isinstance(m, torch.nn.Dropout):
            m.eval()

    grads = []

    for alpha in np.linspace(0, 1, steps):
        interpolated = baseline + alpha * (x - baseline)
        interpolated.requires_grad_(True)

        output = model(interpolated)

        grad = torch.autograd.grad(
            outputs=output,
            inputs=interpolated,
            grad_outputs=torch.ones_like(output),
            retain_graph=False,
            create_graph=False
        )[0]

        grads.append(grad.detach().cpu().numpy())

    avg_grads = np.mean(grads, axis=0)

    ig = (x.detach().cpu().numpy() - baseline.cpu().numpy()) * avg_grads

    model.eval()  # restore inference mode
    return ig

