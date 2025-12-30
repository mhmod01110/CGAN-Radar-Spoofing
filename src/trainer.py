import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os

class RadarGANTrainer:
    def __init__(self, generator, discriminator, dataloader, config):
        self.G = generator.to(config.DEVICE)
        self.D = discriminator.to(config.DEVICE)
        self.loader = dataloader
        self.config = config
        
        # Optimizers
        self.opt_G = optim.Adam(self.G.parameters(), lr=config.LR, betas=(0.5, 0.999))
        self.opt_D = optim.Adam(self.D.parameters(), lr=config.LR, betas=(0.5, 0.999))
        
        # Losses
        self.criterion_GAN = nn.BCELoss()
        self.criterion_Pixel = nn.L1Loss() # MAE for signal structure
        self.criterion_Warmup = nn.MSELoss()
        
        self.L1_LAMBDA = 100 # Weight for L1 regularization in GAN phase

    def train_warmup(self):
        """Phase 1: Generator Supervised Warmup"""
        print(f"\n[INFO] Starting Generator Warmup ({self.config.WARMUP_EPOCHS} Epochs)...")
        self.G.train()
        
        for epoch in range(self.config.WARMUP_EPOCHS):
            loop = tqdm(self.loader, desc=f"Warmup {epoch+1}/{self.config.WARMUP_EPOCHS}")
            
            for rx, tx_real in loop:
                rx, tx_real = rx.to(self.config.DEVICE), tx_real.to(self.config.DEVICE)
                batch_size = rx.size(0)
                
                # Forward
                noise = torch.randn(batch_size, self.config.LATENT_DIM).to(self.config.DEVICE)
                tx_fake = self.G(rx, noise)
                
                # Loss (MSE only)
                loss = self.criterion_Warmup(tx_fake, tx_real)
                
                # Backward
                self.opt_G.zero_grad()
                loss.backward()
                self.opt_G.step()
                
                loop.set_postfix(mse=loss.item())

    def train_gan(self):
        """Phase 2: Adversarial Training"""
        print(f"\n[INFO] Starting Adversarial Training ({self.config.EPOCHS} Epochs)...")
        
        for epoch in range(self.config.EPOCHS):
            loop = tqdm(self.loader, desc=f"GAN Epoch {epoch+1}/{self.config.EPOCHS}")
            
            for rx, tx_real in loop:
                rx, tx_real = rx.to(self.config.DEVICE), tx_real.to(self.config.DEVICE)
                batch_size = rx.size(0)
                
                # Labels
                valid = torch.ones(batch_size, 1).to(self.config.DEVICE)
                fake = torch.zeros(batch_size, 1).to(self.config.DEVICE)
                
                # -----------------
                #  Train Discriminator
                # -----------------
                self.opt_D.zero_grad()
                
                # Real Loss
                pred_real = self.D(rx, tx_real)
                loss_real = self.criterion_GAN(pred_real, valid)
                
                # Fake Loss
                noise = torch.randn(batch_size, self.config.LATENT_DIM).to(self.config.DEVICE)
                tx_fake = self.G(rx, noise)
                pred_fake = self.D(rx, tx_fake.detach()) # Detach G
                loss_fake = self.criterion_GAN(pred_fake, fake)
                
                # Total D Loss
                loss_D = (loss_real + loss_fake) / 2
                loss_D.backward()
                self.opt_D.step()

                # -----------------
                #  Train Generator
                # -----------------
                self.opt_G.zero_grad()
                
                # Adversarial Loss (Fool D)
                pred_fake_g = self.D(rx, tx_fake)
                loss_GAN = self.criterion_GAN(pred_fake_g, valid)
                
                # Content Loss (L1 distance to ground truth)
                loss_L1 = self.criterion_Pixel(tx_fake, tx_real)
                
                # Total G Loss
                loss_G = loss_GAN + (self.L1_LAMBDA * loss_L1)
                
                loss_G.backward()
                self.opt_G.step()
                
                loop.set_postfix(D_loss=loss_D.item(), G_loss=loss_G.item())

            # Save Checkpoints
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(epoch + 1)

    def save_checkpoint(self, epoch):
        path = f"output/models/generator_epoch_{epoch}.pth"
        torch.save(self.G.state_dict(), path)
        print(f" -> Checkpoint saved: {path}")

    def load_generator(self, path):
        self.G.load_state_dict(torch.load(path, map_location=self.config.DEVICE))
        self.G.eval()