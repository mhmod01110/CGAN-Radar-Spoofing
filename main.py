import os
import sys

# Import everything from the src package directly
from src import (
    Config, 
    DataLoaderBuilder, 
    Generator, 
    Discriminator, 
    RadarGANTrainer, 
    RadarEvaluator, 
    set_seed
)

def main():
    # 1. Reproducibility
    set_seed(42)

    # 2. Load Configuration
    cfg = Config()
    print(f"\n[INIT] Configuration loaded.")
    print(f"[INIT] Device: {cfg.DEVICE}")
    print(f"[INIT] Signal Length: {cfg.SIGNAL_LENGTH}")

    # Check if data exists before proceeding
    if not os.path.exists(cfg.RX_PATH) or not os.path.exists(cfg.TX_PATH):
        print(f"[ERROR] Data files not found at {cfg.RX_PATH} or {cfg.TX_PATH}")
        print("Please place your .npy files in data/raw/ before running.")
        sys.exit(1)

    # 3. Prepare Data
    print("[INIT] Loading Data...")
    loader = DataLoaderBuilder.get_loader(cfg)
    print(f"[INIT] Data Loaded successfully. Total Batches: {len(loader)}")

    # 4. Initialize Models
    # Generator: input (2ch + noise) -> output (2ch)
    gen = Generator(signal_length=cfg.SIGNAL_LENGTH, latent_dim=cfg.LATENT_DIM)
    
    # Discriminator: input (Condition + Data) -> output (Real/Fake probability)
    disc = Discriminator(signal_length=cfg.SIGNAL_LENGTH)

    # 5. Initialize Trainer
    trainer = RadarGANTrainer(gen, disc, loader, cfg)

    # 6. Run Pipelines
    # Phase A: Warmup (Regression - MSE Loss)
    # This helps the generator learn the basic signal shape first
    trainer.train_warmup()
    
    # Phase B: GAN Training (Adversarial - BCE + L1 Loss)
    # This refines the signal to add realistic details and Doppler features
    trainer.train_gan()

    # 7. Evaluation
    print("\n[INFO] Running Final Evaluation...")
    evaluator = RadarEvaluator(gen, cfg)
    
    # Fetch a single real sample for comparison
    rx_sample, tx_sample = next(iter(loader))
    
    # Pick the first item in the batch
    # rx_sample is shape [Batch, 2, Signal_Length]
    rx_single_tensor = rx_sample[0] 
    
    # Reconstruct the ground truth complex signal for plotting
    tx_real_complex = tx_sample[0].numpy()[0] + 1j * tx_sample[0].numpy()[1]
    
    # Generate Spoof Signal
    spoofed_signal_complex = evaluator.generate_signal(rx_single_tensor)
    
    # Save Comparison Plot
    save_filename = "final_evaluation_result.png"
    evaluator.plot_comparison(tx_real_complex, spoofed_signal_complex, save_filename)
    
    print(f"[DONE] Project Workflow Complete. check 'output/plots/{save_filename}'")

if __name__ == "__main__":
    main()