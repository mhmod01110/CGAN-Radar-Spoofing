import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

class RadarEvaluator:
    def __init__(self, generator, config):
        self.G = generator
        self.config = config
        self.G.to(config.DEVICE)
        self.G.eval()

    def generate_signal(self, rx_input):
        """
        rx_input: Numpy (Complex) or Tensor (2, L)
        Returns: Complex Numpy Array
        """
        # Prepare Tensor
        if isinstance(rx_input, np.ndarray):
            rx_real = torch.tensor(rx_input.real).float()
            rx_imag = torch.tensor(rx_input.imag).float()
            rx_tensor = torch.stack([rx_real, rx_imag], dim=0).unsqueeze(0).to(self.config.DEVICE)
        else:
            rx_tensor = rx_input.unsqueeze(0).to(self.config.DEVICE)

        # Noise
        noise = torch.randn(1, self.config.LATENT_DIM).to(self.config.DEVICE)

        # Inference
        with torch.no_grad():
            generated = self.G(rx_tensor, noise)
        
        # Convert back to Complex Numpy
        gen_i = generated[0, 0, :].cpu().numpy()
        gen_q = generated[0, 1, :].cpu().numpy()
        return gen_i + 1j * gen_q

    def plot_comparison(self, real_sig, spoofed_sig, save_name="comparison.png"):
        """Generates Time Domain and Spectrogram Comparison"""
        plt.figure(figsize=(12, 10))
        
        # 1. Time Domain
        plt.subplot(2, 2, 1)
        plt.plot(real_sig.real, label='Real I')
        plt.plot(real_sig.imag, label='Real Q', alpha=0.7)
        plt.title("Target Reflected Signal (Ground Truth)")
        plt.legend()
        
        plt.subplot(2, 2, 2)
        plt.plot(spoofed_sig.real, label='Spoof I', color='r')
        plt.plot(spoofed_sig.imag, label='Spoof Q', color='orange', alpha=0.7)
        plt.title("Generated Spoofed Signal")
        plt.legend()

        # 2. Spectrograms (Doppler Analysis)
        f_real, t_real, Sxx_real = signal.spectrogram(real_sig, fs=1.0)
        f_fake, t_fake, Sxx_fake = signal.spectrogram(spoofed_sig, fs=1.0)

        plt.subplot(2, 2, 3)
        plt.pcolormesh(t_real, f_real, np.abs(Sxx_real), shading='gouraud')
        plt.title("Spectrogram: Real")

        plt.subplot(2, 2, 4)
        plt.pcolormesh(t_fake, f_fake, np.abs(Sxx_fake), shading='gouraud')
        plt.title("Spectrogram: Generated")
        
        plt.tight_layout()
        plt.savefig(f"output/plots/{save_name}")
        plt.close()
        print(f"[INFO] Plot saved to output/plots/{save_name}")