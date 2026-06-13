
import mne
import numpy as np
import torch
import matplotlib.pyplot as plt
import io
import base64
from captum.attr import IntegratedGradients

# Define logical channel order if possible, otherwise just take first 18
# Based on CHB-MIT dataset common channels (often 23, we need 18).
# We'll just take the first 18 for now to support generic inputs.
REQUIRED_CHANNELS = 18
TIMESTEPS = 2048

def read_and_process_edf(file_path):
    """
    Reads an EDF file, resamples if necessary, and extracts windows.
    Returns:
        windows (np.ndarray): Shape (N_windows, 18, 2048)
        raw (mne.io.Raw): Request object
    """
    try:
        raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    except Exception as e:
        raise ValueError(f"Error reading EDF file: {e}")

    # Select channels
    if len(raw.ch_names) < REQUIRED_CHANNELS:
        raise ValueError(f"EDF file has {len(raw.ch_names)} channels, but model requires {REQUIRED_CHANNELS}.")
    
    # Just take first 18 channels for simplicity
    # In a real scenario, we would map by name
    raw.pick_channels(raw.ch_names[:REQUIRED_CHANNELS])
    
    # Resample to match 2048 samples per window ~ we assume a certain duration.
    # The CHB-MIT signals are usually 256 Hz. 2048 samples = 8 seconds.
    # We will slice the signal into 2048-sample non-overlapping windows.
    
    data = raw.get_data() # (18, Time)
    n_channels, n_samples = data.shape
    
    # Extract windows
    windows = []
    for i in range(0, n_samples - TIMESTEPS + 1, TIMESTEPS):
        window = data[:, i:i+TIMESTEPS]
        windows.append(window)
        
    if not windows:
        # If signal is too short, pad it
        if n_samples < TIMESTEPS:
            padded = np.zeros((REQUIRED_CHANNELS, TIMESTEPS))
            padded[:, :n_samples] = data
            windows.append(padded)
            
    return np.array(windows), raw

def explain_prediction(model, input_tensor, device):
    """
    Computes Integrated Gradients for the input.
    input_tensor: (1, 18, 2048)
    """
    ig = IntegratedGradients(model)
    # Target is 0 because output is (B,) from model forward, usually for binary classification it's single logit.
    # We don't have a target class index for binary output (size 1). 
    # Captum expects a target index only for multi-class.
    
    model.eval()
    input_tensor = input_tensor.to(device)
    input_tensor.requires_grad_()
    
    # Attributions
    attributions, delta = ig.attribute(input_tensor, n_steps=50, return_convergence_delta=True)
    
    return attributions.detach().cpu().numpy()

def plot_attributions(attributions, sample_data):
    """
    Generates a plot of the signal and its attributions.
    Returns base64 encoded image.
    attributions: (18, 2048)
    sample_data: (18, 2048)
    """
    fig, axs = plt.subplots(REQUIRED_CHANNELS, 1, figsize=(10, 20), sharex=True)
    # Sum attributions across channels for a global view or plot each?
    # Plotting all 18 is tall. Let's plot average attribution or top 3 channels.
    
    # Let's calculate total attribution per channel
    attr_sum = np.sum(np.abs(attributions), axis=1)
    top_channels = np.argsort(attr_sum)[-3:][::-1] # indices of top 3
    
    plt.close(fig)
    fig, axs = plt.subplots(3, 1, figsize=(12, 6))
    
    for i, ch_idx in enumerate(top_channels):
        ax = axs[i]
        ax.plot(sample_data[ch_idx], label='Signal', color='blue', alpha=0.5)
        # Overlay attribution magnitude
        ax.plot(attributions[ch_idx] * 10, label='Attribution (x10)', color='red', alpha=0.7)
        ax.set_title(f"Channel {ch_idx} (Top {i+1} Importance)")
        ax.legend(loc='upper right')
        
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    image_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close(fig)
    return image_base64
