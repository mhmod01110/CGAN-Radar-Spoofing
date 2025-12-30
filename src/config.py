import os
from dotenv import load_dotenv

class Config:
    def __init__(self):
        load_dotenv()
        self.RX_PATH = os.getenv("DATA_PATH_RX")
        self.TX_PATH = os.getenv("DATA_PATH_TX")
        self.BATCH_SIZE = int(os.getenv("BATCH_SIZE", 64))
        self.EPOCHS = int(os.getenv("EPOCHS", 100))
        self.WARMUP_EPOCHS = int(os.getenv("WARMUP_EPOCHS", 20))
        self.LR = float(os.getenv("LEARNING_RATE", 0.0002))
        self.SIGNAL_LENGTH = int(os.getenv("SIGNAL_LENGTH", 1024))
        self.LATENT_DIM = int(os.getenv("LATENT_DIM", 100))
        self.DEVICE = os.getenv("DEVICE", "cpu")
        
        # Ensure output directories exist
        os.makedirs("output/models", exist_ok=True)
        os.makedirs("output/plots", exist_ok=True)