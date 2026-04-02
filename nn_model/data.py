"""
Synthetic historical dataset for risk MLP training.
डमी डेटा — real production में आप labeled news features से replace कर सकते हैं।
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset


def make_dummy_tensors(
    n_samples: int = 2000,
    input_dim: int = 10,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate random features + risk label in [0, 1] with mild structure."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((n_samples, input_dim), generator=g)
    # Synthetic risk: higher when first few dims align positively (interpretable-ish)
    w = torch.linspace(0.15, 0.85, input_dim)
    raw = (x * w).sum(dim=1) / (input_dim**0.5)
    y = torch.sigmoid(raw)
    return x, y.unsqueeze(1)


class RiskDataset(Dataset):
    """PyTorch Dataset wrapper."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor):
        assert len(x) == len(y)
        self.x = x.float()
        self.y = y.float()

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]
