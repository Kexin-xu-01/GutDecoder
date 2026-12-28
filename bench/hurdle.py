"""Hurdle regression heads for expression with many zeros.

Each gene gets two models: whether it is detected (y > 0), and its level when detected.
``predict`` returns P(detected) * level, the expected expression, on the scale of the training
targets. ``predict_parts`` returns the two factors separately.
"""
import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from gutdecoder.bench.trainer import MLP, forward_in_batches


def _check_targets(y):
    y = np.asarray(y)
    if y.ndim != 2:
        raise ValueError(f"Hurdle targets must be (observations, genes), got shape {y.shape}")
    if not np.isfinite(y).all():
        raise ValueError("Hurdle targets contain NaN or infinite values")
    if (y < 0).any():
        raise ValueError("Hurdle targets must be non-negative, with zero meaning 'not detected'")
    if (y > 0).all():
        logger.warning("No zeros in the training targets: the hurdle has no effect")
    return y


class _HurdleBase:
    def predict_parts(self, X):
        """Return (P(detected), level when detected), each (observations, genes)."""
        raise NotImplementedError

    def predict(self, X):
        p_detect, level = self.predict_parts(X)
        return p_detect * level


class HurdleRidge(_HurdleBase):
    """Per gene: logistic regression for detection, ridge on detected rows for the level.

    ``alpha`` is the ridge penalty; None uses the same rule as the plain ridge head.
    """

    def __init__(self, alpha=None, random_state=0, max_iter=1000):
        self.alpha = alpha
        self.random_state = random_state
        self.max_iter = max_iter

    def fit(self, X, y, genes=None):
        X, y = np.asarray(X), _check_targets(y)
        n_features, n_genes = X.shape[1], y.shape[1]
        self.alpha_ = 100 / (n_features * n_genes) if self.alpha is None else self.alpha
        logger.info(f"Using alpha: {self.alpha_}")
        self.scaler_ = StandardScaler().fit(X)
        X_scaled = self.scaler_.transform(X)

        # Each entry is a fitted model, or a float when the value is the same for every row.
        self.detectors_, self.levels_ = [], []
        mean_level_genes = []
        for i in tqdm(range(n_genes)):
            detected = y[:, i] > 0
            n_detected = int(detected.sum())
            if n_detected in (0, len(y)):
                self.detectors_.append(float(n_detected > 0))
            else:
                self.detectors_.append(
                    LogisticRegression(C=1.0, solver="newton-cholesky", max_iter=self.max_iter)
                    .fit(X_scaled, detected))

            if n_detected == 0:
                self.levels_.append(0.0)
            elif n_detected <= n_features:
                # Ridge with a small alpha would fit this few rows exactly, noise included.
                self.levels_.append(float(y[detected, i].mean()))
                mean_level_genes.append(str(genes[i]) if genes is not None else f"target_{i}")
            else:
                self.levels_.append(
                    Ridge(solver="lsqr", alpha=self.alpha_, random_state=self.random_state,
                          fit_intercept=True, max_iter=self.max_iter)
                    .fit(X[detected], y[detected, i]))
        if mean_level_genes:
            logger.warning(
                f"{len(mean_level_genes)} of {n_genes} genes are detected in at most {n_features} training rows "
                f"(the number of features), so their mean level is used: {mean_level_genes[:20]}")
        return self

    def predict_parts(self, X):
        X = np.asarray(X)
        X_scaled = self.scaler_.transform(X)
        p_detect = np.empty((len(X), len(self.detectors_)))
        level = np.empty_like(p_detect)
        for i, (detector, regressor) in enumerate(zip(self.detectors_, self.levels_)):
            p_detect[:, i] = (detector if isinstance(detector, float)
                              else detector.predict_proba(X_scaled)[:, 1])
            level[:, i] = regressor if isinstance(regressor, float) else regressor.predict(X)
        return p_detect, np.clip(level, 0, None)


class HurdleMLP(_HurdleBase):
    """One network with two outputs per gene: a detection logit and a standardised level.

    Layers and optimiser settings match the ``mlp_torch`` head.
    """

    def __init__(self, random_state=0, epochs=40, batch_size=128, lr=1e-3):
        self.random_state = random_state
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr

    def fit(self, X, y):
        from torch.utils.data import DataLoader, TensorDataset

        X, y = np.asarray(X, dtype=np.float32), _check_targets(y)
        detected = y > 0
        n_detected = detected.sum(axis=0)
        count = np.maximum(n_detected, 1)
        self.level_mean_ = y.sum(axis=0) / count
        sd = np.sqrt((((y - self.level_mean_) ** 2) * detected).sum(axis=0) / count)
        self.level_sd_ = np.where(sd > 0, sd, 1.0)
        self.never_ = n_detected == 0
        self.always_ = n_detected == len(y)
        level = np.where(detected, (y - self.level_mean_) / self.level_sd_, 0.0)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda_devices = [torch.cuda.current_device()] if device.type == "cuda" else []
        # Seed here without changing the random state of the rest of the run.
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(self.random_state)
            net = MLP(in_dim=X.shape[1], out_dim=2 * y.shape[1]).to(device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr)
            bce = nn.BCEWithLogitsLoss()
            loader = DataLoader(
                TensorDataset(torch.tensor(X), torch.tensor(detected, dtype=torch.float32),
                              torch.tensor(level, dtype=torch.float32)),
                batch_size=self.batch_size, shuffle=True, drop_last=len(X) > self.batch_size,
            )
            net.train()
            for epoch in range(self.epochs):
                total_loss = 0.0
                for xb, db, lb in loader:
                    xb, db, lb = xb.to(device), db.to(device), lb.to(device)
                    optimizer.zero_grad()
                    logits, pred_level = net(xb).chunk(2, dim=1)
                    level_loss = (db * (pred_level - lb) ** 2).sum() / db.sum().clamp(min=1)
                    loss = bce(logits, db) + level_loss
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                logger.debug(f"Epoch {epoch+1}, Loss {total_loss:.4f}")
        # Kept on the CPU so that model.pkl can be loaded without a GPU.
        self.net_ = net.cpu().eval()
        return self

    def predict_parts(self, X):
        logits, level = forward_in_batches(self.net_, X).double().chunk(2, dim=1)
        p_detect = torch.sigmoid(logits).numpy()
        level = np.clip(level.numpy() * self.level_sd_ + self.level_mean_, 0, None)
        p_detect[:, self.always_] = 1.0
        p_detect[:, self.never_] = 0.0
        level[:, self.never_] = 0.0
        return p_detect, level


def hurdle_metrics(p_detect, level, y, genes):
    """Per-gene scores of each part; NaN where a score is undefined."""
    rows = []
    for i, gene in enumerate(genes):
        detected = y[:, i] > 0
        both = detected.any() and not detected.all()
        true, pred = y[detected, i], level[detected, i]
        varies = len(true) > 1 and np.ptp(true) > 0 and np.ptp(pred) > 0
        rows.append({
            "name": gene,
            "detection_rate": float(detected.mean()),
            "mean_p_detect": float(p_detect[:, i].mean()),
            "auroc": float(roc_auc_score(detected, p_detect[:, i])) if both else float("nan"),
            "average_precision": (float(average_precision_score(detected, p_detect[:, i]))
                                  if both else float("nan")),
            "level_pearson": float(pearsonr(true, pred)[0]) if varies else float("nan"),
        })
    return rows
