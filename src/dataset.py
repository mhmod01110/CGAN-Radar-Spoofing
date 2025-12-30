import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

class RadarDataset(Dataset):
    def __init__(self, rx_path, tx_path, signal_length=1024):
        self.rx_signals = np.load(rx_path)
        self.tx_signals = np.load(tx_path)
        self.signal_length = signal_length
        
        # Validate data
        assert len(self.rx_signals) == len(self.tx_signals), "Data mismatch!"

    def _normalize(self, data):
        # Simple MinMax normalization to [-1, 1] range
        max_val = np.max(np.abs(data))
        return data / (max_val + 1e-8)

    def __len__(self):
        return len(self.rx_signals)

    def __getitem__(self, idx):
        # 1. Retrieve
        rx = self.rx_signals[idx]
        tx = self.tx_signals[idx]

        # 2. Normalize
        rx = self._normalize(rx)
        tx = self._normalize(tx)

        # 3. Complex -> 2-Channel Float Tensor (Real, Imag)
        rx_tensor = torch.stack([torch.tensor(rx.real), torch.tensor(rx.imag)], dim=0).float()
        tx_tensor = torch.stack([torch.tensor(tx.real), torch.tensor(tx.imag)], dim=0).float()

        return rx_tensor, tx_tensor

class DataLoaderBuilder:
    @staticmethod
    def get_loader(config, shuffle=True):
        dataset = RadarDataset(config.RX_PATH, config.TX_PATH, config.SIGNAL_LENGTH)
        return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=shuffle, num_workers=2)