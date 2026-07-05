"""Ensemble of the PyTorch autoencoder and the XGBoost classifier.

Combined anomaly score is a weighted average of two [0,1] signals:

    score = w_xgb * p_xgb  +  w_ae * p_ae

* p_xgb : XGBoost anomaly probability (already in [0,1]).
* p_ae  : autoencoder reconstruction error squashed to [0,1] with a logistic
          of its z-score, using the error mean/std measured on the training
          split (stored at fit time so the online scorer is stateless).

The decision threshold is fit on a validation split (max-F1 sweep) and then
frozen; the same threshold is applied to the held-out test split and in the
streaming scorer. The whole thing serialises to a directory so MLflow can log
it and the Spark job can load it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .autoencoder import AEModel
from .xgb_model import XGBModel


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class Ensemble:
    def __init__(self, w_xgb: float = 0.6, w_ae: float = 0.4):
        self.ae: AEModel | None = None
        self.xgb: XGBModel | None = None
        self.w_xgb = w_xgb
        self.w_ae = w_ae
        self.ae_err_mean_: float = 0.0
        self.ae_err_std_: float = 1.0
        self.threshold_: float = 0.5

    # --- AE error -> probability-like [0,1] ---
    def _ae_prob(self, X: np.ndarray) -> np.ndarray:
        err = self.ae.score(X)
        z = (err - self.ae_err_mean_) / (self.ae_err_std_ + 1e-9)
        return _sigmoid(z)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "Ensemble":
        normal = X_train[y_train == 0]
        self.ae = AEModel().fit(normal)
        # error distribution measured on the normal training data
        err = self.ae.score(normal)
        self.ae_err_mean_ = float(err.mean())
        self.ae_err_std_ = float(err.std())
        self.xgb = XGBModel().fit(X_train, y_train)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        p_xgb = self.xgb.score(X)
        p_ae = self._ae_prob(X)
        return self.w_xgb * p_xgb + self.w_ae * p_ae

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.score(X) >= self.threshold_).astype(int)

    def set_threshold(self, thr: float) -> None:
        self.threshold_ = float(thr)

    # --- persistence ---
    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.xgb.save(str(out / "xgb.json"))
        np.savez(
            out / "ae.npz",
            mean_=self.ae.mean_,
            std_=self.ae.std_,
            **{f"net__{k.replace('.', '__')}": v for k, v in self.ae.state()["net_state"].items()},
        )
        meta = {
            "w_xgb": self.w_xgb,
            "w_ae": self.w_ae,
            "ae_err_mean_": self.ae_err_mean_,
            "ae_err_std_": self.ae_err_std_,
            "threshold_": self.threshold_,
            "ae_cfg": {"hidden1": self.ae.cfg.hidden1, "hidden2": self.ae.cfg.hidden2},
            "n_in": int(self.ae.mean_.shape[0]),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        return out

    @classmethod
    def load(cls, in_dir: str | Path) -> "Ensemble":
        in_dir = Path(in_dir)
        meta = json.loads((in_dir / "meta.json").read_text())
        e = cls(w_xgb=meta["w_xgb"], w_ae=meta["w_ae"])
        e.ae_err_mean_ = meta["ae_err_mean_"]
        e.ae_err_std_ = meta["ae_err_std_"]
        e.threshold_ = meta["threshold_"]
        e.xgb = XGBModel.load(str(in_dir / "xgb.json"))
        npz = np.load(in_dir / "ae.npz")
        net_state = {}
        for k in npz.files:
            if k.startswith("net__"):
                orig = k[len("net__"):].replace("__", ".")
                net_state[orig] = npz[k]
        ae_state = {
            "cfg": meta["ae_cfg"],
            "mean_": npz["mean_"],
            "std_": npz["std_"],
            "net_state": net_state,
            "n_in": meta["n_in"],
        }
        e.ae = AEModel.load_state(ae_state)
        return e
