import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, signal_length=1024, latent_dim=100):
        super(Generator, self).__init__()
        self.signal_length = signal_length
        
        # 1. Condition Encoder (Processes Received Signal)
        self.condition_enc = nn.Sequential(
            nn.Conv1d(2, 32, 7, 2, 3), nn.LeakyReLU(0.2),
            nn.Conv1d(32, 64, 7, 2, 3), nn.BatchNorm1d(64), nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(64 * (signal_length // 4), 256)
        )

        # 2. Noise Encoder
        self.noise_enc = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2)
        )

        # 3. Decoder
        self.decoder_fc = nn.Linear(512, 128 * (signal_length // 4))
        
        self.decoder_cnn = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv1d(128, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(64, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 2, 7, padding=3), 
            nn.Tanh() # Enforce [-1, 1] range
        )

    def forward(self, condition, noise):
        c = self.condition_enc(condition)
        z = self.noise_enc(noise)
        combined = torch.cat([c, z], dim=1)
        
        x = self.decoder_fc(combined)
        x = x.view(-1, 128, self.signal_length // 4)
        return self.decoder_cnn(x)

class Discriminator(nn.Module):
    def __init__(self, signal_length=1024):
        super(Discriminator, self).__init__()
        
        # Input: Condition (2ch) + Data (2ch) = 4 Channels
        self.model = nn.Sequential(
            nn.Conv1d(4, 64, 7, 2, 3), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Conv1d(64, 128, 7, 2, 3), nn.InstanceNorm1d(128), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Flatten(),
            nn.Linear(128 * (signal_length // 4), 1),
            nn.Sigmoid()
        )

    def forward(self, condition, signal):
        x = torch.cat([condition, signal], dim=1)
        return self.model(x)