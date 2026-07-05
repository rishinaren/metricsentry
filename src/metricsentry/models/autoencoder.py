"""Small feed-forward autoencoder over the feature vector.

Trained only on NORMAL windows (label 0). At inference the reconstruction
error (MSE per sample) is the anomaly score: normal windows reconstruct well,
anomalous ones do not. Deliberately tiny -- a few thousand params -- to stay
CPU- and RAM-friendly on the shared box.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..data.features import N_FEATURES


class AEConfig:
    hidden1 = 16
    hidden2 = 6
    epochs = 40
    batch_size = 128
    lr = 1e-3
    seed = 7


class Autoencoder(nn.Module):
    def __init__(self, n_in: int = N_FEATURES, h1: int = 16, h2: int = 6):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_in, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(h2, h1), nn.ReLU(),
            nn.Linear(h1, n_in),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class AEModel:
    """Wraps the net plus the feature StandardScaler stats it was fit on."""

    def __init__(self, cfg: AEConfig | None = None):
        self.cfg = cfg or AEConfig()
        self.net: Autoencoder | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def _scale(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit(self, X_normal: np.ndarray) -> "AEModel":
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        self.mean_ = X_normal.mean(axis=0)
        self.std_ = X_normal.std(axis=0) + 1e-9
        Xs = torch.tensor(self._scale(X_normal), dtype=torch.float32)
        self.net = Autoencoder(X_normal.shape[1], self.cfg.hidden1, self.cfg.hidden2)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)
        loss_fn = nn.MSELoss()
        n = Xs.shape[0]
        self.net.train()
        for _ in range(self.cfg.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, self.cfg.batch_size):
                idx = perm[i:i + self.cfg.batch_size]
                batch = Xs[idx]
                opt.zero_grad()
                out = self.net(batch)
                loss = loss_fn(out, batch)
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Per-sample reconstruction MSE (higher = more anomalous)."""
        assert self.net is not None, "model not fitted"
        Xs = torch.tensor(self._scale(X), dtype=torch.float32)
        with torch.no_grad():
            out = self.net(Xs)
            err = ((out - Xs) ** 2).mean(dim=1).numpy()
        return err

    # --- persistence (numpy + torch state, no pickle of the class) ---
    def state(self) -> dict:
        return {
            "cfg": {"hidden1": self.cfg.hidden1, "hidden2": self.cfg.hidden2},
            "mean_": self.mean_,
            "std_": self.std_,
            "net_state": {k: v.cpu().numpy() for k, v in self.net.state_dict().items()},
            "n_in": int(self.mean_.shape[0]),
        }

    @classmethod
    def load_state(cls, s: dict) -> "AEModel":
        m = cls()
        m.cfg.hidden1 = s["cfg"]["hidden1"]
        m.cfg.hidden2 = s["cfg"]["hidden2"]
        m.mean_ = np.asarray(s["mean_"])
        m.std_ = np.asarray(s["std_"])
        m.net = Autoencoder(s["n_in"], m.cfg.hidden1, m.cfg.hidden2)
        sd = {k: torch.tensor(v) for k, v in s["net_state"].items()}
        m.net.load_state_dict(sd)
        m.net.eval()
        return m
