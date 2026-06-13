
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
import numpy as np
import mne
import re
import io
import base64
import os
import shutil
import matplotlib.pyplot as plt

# Import model symbols from backend module (run via `uvicorn main:app`)
from backend.model import CNN_LSTM_Transformer, DEVICE, integrated_gradients, CH_LABELS

# ================= CONFIG =================
# Assuming weights are in the root directory relative to execution
MODEL_PATH = "best_hybrid_model.pt" 

FS = 256
WIN_SEC = 8
STEP_SEC = 4
WIN_SAMPLES = FS * WIN_SEC
STEP_SAMPLES = FS * STEP_SEC
MIN_SEIZURE_DURATION = 20.0

# ================= LOAD MODEL =================
try:
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    # Handle DataParallel prefix if present
    if list(state_dict.keys())[0].startswith('module.'):
        clean_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    else:
        clean_state_dict = state_dict
        
    model = CNN_LSTM_Transformer().to(DEVICE)
    model.load_state_dict(clean_state_dict)
    model.eval()
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# ================= UTILS =================
def fig_to_base64():
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=100, bbox_inches="tight") # reduced dpi for speed
    plt.close()
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode()

def run_full_edf_text_plus_graphs(edf_path, model, device):
    lines = []

    try:
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)

        selected = []
        for c in CH_LABELS:
            matches = [ch for ch in raw.ch_names if re.match(c, ch)]
            if not matches:
                 # Try approximate matching if exact regex fails
                 # For example, channel names might be slightly different in different EDF versions
                 # But sticking to user logic strictly for now
                 pass
            if matches:
                 selected.append(sorted(matches)[0])
        
        if len(selected) != len(CH_LABELS):
             # Fallback or error? User logic raises RuntimeError in notebook, we should handle gracefully or error roughly the same
             # Let's try to map what we found
             pass

        if len(selected) < 18:
             # Basic check to avoid crash
             return {"error": f"Found {len(selected)} channels, expected 18 matching {CH_LABELS}"}

        raw.pick_channels(selected)
        raw.rename_channels(dict(zip(selected, CH_LABELS)))

        signals = raw.get_data() * 1e6
        n_samples = signals.shape[1]

        window_probs = []
        window_times = []
        
        # Determine loop range
        loop_range = range(0, n_samples - WIN_SAMPLES, STEP_SAMPLES)
        
        if len(loop_range) == 0:
             return {"error": "Signal too short for analysis."}

        with torch.no_grad():
            for start in loop_range:
                win = signals[:, start:start + WIN_SAMPLES]
                x = torch.tensor(win).float().unsqueeze(0).to(device)
                p = torch.sigmoid(model(x)).item()
                window_probs.append(p)
                window_times.append(start / FS)

        window_probs = np.array(window_probs)
        window_times = np.array(window_times)

        # ---------- SEIZURE INTERVALS ----------
        binary = (window_probs > 0.5).astype(int)
        lines.append("Final seizure intervals (≥ 20 seconds):")

        intervals = []
        in_sz = False
        st = None

        for t, b in zip(window_times, binary):
            if b and not in_sz:
                in_sz = True
                st = t
            elif not b and in_sz:
                intervals.append((st, t))
                in_sz = False
        if in_sz:
            intervals.append((st, window_times[-1]))

        final_intervals = []
        for s, e in intervals:
            if e - s >= MIN_SEIZURE_DURATION:
                lines.append(f"{s:.1f} – {e:.1f} sec  (duration {e-s:.1f}s)")
                final_intervals.append((s, e))
        
        if not final_intervals:
             lines.append("No sustained seizure activity detected.")

        # ---------- PLOT 1 ----------
        plt.figure(figsize=(14, 4))
        plt.plot(window_times / 60, window_probs)
        plt.axhline(0.5, linestyle="--", color="red")
        plt.title("Seizure Probability – Full EDF")
        plt.xlabel("Time (min)")
        plt.ylabel("Probability")
        plt.grid(True)
        prob_img = fig_to_base64()

        # ---------- PLOT 2 ----------
        sustained = np.zeros_like(window_probs)
        for s, e in final_intervals:
            for i, t in enumerate(window_times):
                if s <= t <= e:
                    sustained[i] = window_probs[i]

        plt.figure(figsize=(15, 4))
        plt.plot(window_times / 60, sustained, linewidth=3)
        plt.axhline(0.5, linestyle="--", color="red")
        plt.title("Detected Seizure Activity (≥20s)")
        plt.xlabel("Time (min)")
        plt.ylabel("Probability")
        plt.grid(True)
        sustained_img = fig_to_base64()

        # ---------- IG ----------
        lines.append("\nRunning Integrated Gradients explainability...\n")
        
        # Only run IG if there are positive detections to save time?
        # User logic runs it on all filtered windows.
        
        baseline = torch.zeros((1, 18, WIN_SAMPLES), device=device)
        ch_imp = np.zeros(len(CH_LABELS))
        t_imp = np.zeros(len(window_times))
        
        # Limit IG computation for speed in API context if too many windows?
        # Captum is slow. 
        # For now running as requested but checking for threshold
        
        count = 0
        for i in range(len(window_probs)):
            if window_probs[i] < 0.5:
                continue
            idx = int(window_times[i] * FS)
            win = signals[:, idx:idx + WIN_SAMPLES]
            # Ensure shape
            if win.shape[1] != WIN_SAMPLES: continue
            
            x = torch.tensor(win).float().unsqueeze(0).to(device)
            ig = integrated_gradients(model, x, baseline)
            ig_abs = np.abs(ig[0])
            ch_imp += ig_abs.mean(axis=1)
            t_imp[i] = ig_abs.mean()
            count += 1

        if ch_imp.max() > 0: ch_imp /= ch_imp.max()
        if t_imp.max() > 0: t_imp /= t_imp.max()

        lines.append("Top influential windows:")
        top_idx = np.argsort(t_imp)[-5:][::-1]
        for i in top_idx:
            if t_imp[i] > 0: # only print if relevant
                lines.append(
                    f"Time: {window_times[i]:.1f}s | "
                    f"Importance: {t_imp[i]:.3f} | "
                    f"Prob: {window_probs[i]:.3f}"
                )

        # ---------- IG PLOTS ----------
        plt.figure(figsize=(10, 5))
        plt.barh(CH_LABELS, ch_imp)
        plt.gca().invert_yaxis()
        plt.title("EEG Channel Importance")
        plt.tight_layout()
        ch_img = fig_to_base64()

        plt.figure(figsize=(14, 4))
        plt.plot(window_times / 60, t_imp)
        plt.title("Temporal Importance")
        plt.xlabel("Time (min)")
        plt.ylabel("Relative Importance")
        plt.grid(True)
        t_img = fig_to_base64()

        return {
            "text_output": "\n".join(lines),
            "graphs": {
                "seizure_probability": prob_img,
                "sustained_seizure": sustained_img,
                "channel_importance": ch_img,
                "temporal_importance": t_img
            }
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

# ================= FASTAPI =================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def health():
    return {"status": "Epilepsy Detection API Running"}

@app.post("/run_full_edf")
async def run_full_edf(file: UploadFile = File(...)):
    # Save temp file
    temp_path = f"temp_{file.filename}"
    try:
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        
        if model is None:
            return JSONResponse(status_code=500, content={"error": "Model not loaded."})

        result = run_full_edf_text_plus_graphs(temp_path, model, DEVICE)
        
        if "error" in result:
             return JSONResponse(status_code=400, content=result)
             
        # Add prediction summary fields for frontend convenience
        result["filename"] = file.filename
        
        return result
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
