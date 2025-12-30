import torch
import numpy as np
import random
import os
import json
import matplotlib.pyplot as plt

def set_seed(seed=42):
    """
    Sets the seed for reproducibility across all libraries.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[INFO] Random Seed set to: {seed}")

def save_training_logs(history, save_path="output/training_logs.json"):
    """
    Saves a dictionary of loss history to a JSON file.
    Args:
        history (dict): e.g., {'d_loss': [...], 'g_loss': [...]}
        save_path (str): File path.
    """
    # Convert numpy/tensor values to float for JSON serialization
    clean_history = {}
    for key, val_list in history.items():
        clean_history[key] = [float(v) for v in val_list]
        
    with open(save_path, 'w') as f:
        json.dump(clean_history, f, indent=4)
    print(f"[INFO] Training logs saved to {save_path}")

def complex_to_channels(signal_complex):
    """
    Converts a complex numpy array (Length,) into a 2-channel tensor (2, Length).
    """
    real = torch.tensor(signal_complex.real).float()
    imag = torch.tensor(signal_complex.imag).float()
    return torch.stack([real, imag], dim=0)

def channels_to_complex(signal_tensor):
    """
    Converts a 2-channel tensor (2, Length) back to a complex numpy array.
    """
    if signal_tensor.dim() == 3: # Handle batch dimension [1, 2, L]
        signal_tensor = signal_tensor.squeeze(0)
    
    # Detach from graph and move to cpu
    signal_tensor = signal_tensor.detach().cpu().numpy()
    return signal_tensor[0] + 1j * signal_tensor[1]