"""
3-layer MLP for geopolitical risk forecasting (0–1).
तीन परतों वाला neural network — features → hidden → risk score.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

import config


class RiskMLP(nn.Module):
    """Input → hidden → hidden → sigmoid risk."""

    def __init__(self, in_dim: int, h1: int = 128, h2: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(in_dim: int | None = None) -> RiskMLP:
    dim = in_dim if in_dim is not None else config.NN_INPUT_DIM
    return RiskMLP(dim)


def save_weights(model: nn.Module, path: Path | None = None) -> Path:
    p = path or config.NN_WEIGHTS_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), p)
    return p


def load_weights(model: nn.Module, path: Path | None = None) -> bool:
    p = path or config.NN_WEIGHTS_PATH
    if not p.is_file():
        return False
    try:
        state = torch.load(p, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(p, map_location="cpu")
    model.load_state_dict(state)
    return True


def train_quick(
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    in_dim: int | None = None,
) -> tuple[RiskMLP, float]:
    """Train on dummy data; returns model + final MSE."""
    from nn_model.data import RiskDataset, make_dummy_tensors

    dim = in_dim or config.NN_INPUT_DIM
    x, y = make_dummy_tensors(input_dim=dim)
    ds = RiskDataset(x, y)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
    model = build_model(dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    model.train()
    last_loss = 0.0
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
    save_weights(model)
    model.eval()
    return model, last_loss


def news_text_to_feature_vector(text: str, dim: int | None = None) -> torch.Tensor:
    """
    Deterministic hash-based embedding (no extra deps).
    Production में sentence-transformers से replace करें।
    """
    import hashlib

    d = dim or config.NN_INPUT_DIM
    vec = torch.zeros(d)
    if not text:
        return vec.unsqueeze(0)
    chunks = [text[i : i + max(8, len(text) // d)] for i in range(0, len(text), max(1, len(text) // d))]
    for i, c in enumerate(chunks[:d]):
        h = hashlib.sha256(c.encode("utf-8", errors="ignore")).digest()
        vec[i] = int.from_bytes(h[:2], "big") / 65535.0 - 0.5
    # pad / normalize
    vec = torch.tanh(vec)
    return vec.unsqueeze(0)
