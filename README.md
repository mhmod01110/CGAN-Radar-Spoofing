# Radar Signal Spoofing with Conditional GANs

This project implements a Conditional Generative Adversarial Network (cGAN) in PyTorch to generate simulated reflected radar signals (spoofing).

## Description
The model takes a received radar pulse as a **condition** and generates a reflected signal that mimics specific distortions (Doppler effect, Amplitude modulation) learned from a target dataset.

## Setup
1. Install requirements: `pip install -r requirements.txt`
2. Place `.npy` data files in `data/raw/`.
3. Configure `.env` with your paths.

## Usage
- **Training:** Run `python main.py`
- **Inference:** Use `src/inference.py` to generate signals for specific inputs.