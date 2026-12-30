"""Hurdle regression heads for expression with many zeros.

Each gene gets two models: whether it is detected (y > 0), and its level when detected.
``predict`` returns P(detected) * level, the expected expression, on the scale of the training
targets. ``predict_parts`` returns the two factors separately.
"""
import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from scipy.special import expit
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


def _gene_batches(genes, n_rows, n_columns, bytes_per_value, max_bytes=2e9):
    """Split genes so that one (genes, rows, columns) array per batch stays below max_bytes."""
    size = max(1, min(256, int(max_bytes // (n_rows * n_columns * bytes_per_value))))
    return [genes[i:i + size] for i in range(0, len(genes), size)]


def _fit_logistic_batch(A, A32, detected, tol=1e-7, max_iter=100):
    """Logistic regression of each column of ``detected`` on A, whose last column is the intercept.

    Minimises the same objective as sklearn's LogisticRegression(C=1): summed log loss plus half the
    squared coefficients, intercept not penalised. Newton's method: the gradient is float64, so the
    solution is accurate, while the much more expensive Hessian is float32.
    Returns the (columns of A, genes) coefficients and which genes converged.
    """
    n_rows, n_columns = A.shape
    penalty = torch.ones(n_columns, 1, dtype=A.dtype, device=A.device)
    penalty[-1] = 0

    def objective(eta, target, coef):
        return (nn.functional.softplus(eta) - target * eta).sum(0) + 0.5 * (penalty * coef ** 2).sum(0)

    coef = torch.zeros(n_columns, detected.shape[1], dtype=A.dtype, device=A.device)
    coef[-1] = torch.logit(detected.mean(0))
    converged = torch.zeros(detected.shape[1], dtype=torch.bool, device=A.device)
    active = torch.arange(detected.shape[1], device=A.device)  # genes still being fitted
    for _ in range(max_iter):
        w, target = coef[:, active], detected[:, active]
        eta = A @ w
        prob = torch.sigmoid(eta)
        gradient = A.T @ (prob - target) + penalty * w
        done = gradient.abs().amax(0) <= tol * n_rows
        converged[active[done]] = True
        keep = ~done
        if not keep.any():
            break
        active, w, target, eta, prob, gradient = (
            active[keep], w[:, keep], target[:, keep], eta[:, keep], prob[:, keep], gradient[:, keep])

        weighted = A32[None] * (prob * (1 - prob)).sqrt().T.to(A32.dtype)[:, :, None]
        hessian = torch.bmm(weighted.transpose(1, 2), weighted).to(A.dtype)
        hessian.diagonal(dim1=1, dim2=2).add_(penalty[:, 0])
        factor, failed = torch.linalg.cholesky_ex(hessian)
        solvable = failed == 0
        if not solvable.all():  # leave these genes unconverged
            active, w, target, eta, gradient, factor = (
                active[solvable], w[:, solvable], target[:, solvable], eta[:, solvable],
                gradient[:, solvable], factor[solvable])
            if not len(active):
                break
        step = torch.cholesky_solve(gradient.T[:, :, None], factor)[:, :, 0].T

        # Halve the step of any gene whose objective would increase.
        eta_step = A @ step
        before = objective(eta, target, w)
        size = torch.ones(len(active), dtype=A.dtype, device=A.device)
        for _ in range(30):
            worse = ~(objective(eta - size * eta_step, target, w - size * step) <= before + 1e-10 * before.abs())
            if not worse.any():
                break
            size[worse] /= 2
        coef[:, active] = w - size * step
    return coef, converged


def _fit_ridge_batch(X, y, detected, alpha):
    """Ridge with intercept for each gene on its detected rows only. X should be roughly centred.

    Solves the normal equations exactly. ``y`` must be 0 where not detected.
    Returns (features, genes) coefficients, intercepts and which genes were solved.
    """
    n = detected.sum(0)
    x_mean, y_mean = X.T @ detected / n, y.sum(0) / n
    masked = X[None] * detected.T[:, :, None]
    gram = torch.bmm(masked.transpose(1, 2), masked)
    del masked
    gram -= n[:, None, None] * x_mean.T[:, :, None] * x_mean.T[:, None, :]
    gram.diagonal(dim1=1, dim2=2).add_(alpha)
    factor, failed = torch.linalg.cholesky_ex(gram)
    right = X.T @ y - n * x_mean * y_mean
    coef = torch.cholesky_solve(right.T[:, :, None], factor)[:, :, 0].T
    solved = (failed == 0) & torch.isfinite(coef).all(0)
    return coef, y_mean - (coef * x_mean).sum(0), solved


class HurdleRidge(_HurdleBase):
    """Per gene: logistic regression for detection, ridge on detected rows for the level.

    Many genes are fitted at once, on the GPU when there is one. ``alpha`` is the ridge penalty;
    None uses the same rule as the plain ridge head. The fitted model holds NumPy arrays only.
    """

    def __init__(self, alpha=None, device=None):
        self.alpha = alpha
        self.device = device

    def fit(self, X, y, genes=None):
        X, y = np.asarray(X, dtype=np.float64), _check_targets(y)
        n_rows, n_features = X.shape
        n_genes = y.shape[1]
        self.alpha_ = 100 / (n_features * n_genes) if self.alpha is None else self.alpha
        device = torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        logger.info(f"Using alpha: {self.alpha_}; fitting {n_genes} genes on {device}")
        names = np.array([f"target_{i}" for i in range(n_genes)] if genes is None else genes, dtype=str)
        self.scaler_ = StandardScaler().fit(X)
        X_scaled = self.scaler_.transform(X)
        detected = y > 0
        n_detected = detected.sum(axis=0)

        # Detection. An infinite intercept gives probability 0 or 1 for genes never or always detected.
        self.detect_coef_ = np.zeros((n_features, n_genes))
        self.detect_intercept_ = np.where(n_detected == 0, -np.inf, np.inf)
        A = torch.tensor(np.column_stack([X_scaled, np.ones(n_rows)]), device=device)
        A32 = A.float()
        retry = []
        varying = np.flatnonzero((n_detected > 0) & (n_detected < n_rows))
        with tqdm(total=len(varying), desc="detection") as progress:
            for batch in _gene_batches(varying, n_rows, n_features + 1, 4):
                coef, converged = _fit_logistic_batch(
                    A, A32, torch.tensor(detected[:, batch], dtype=torch.float64, device=device))
                coef = coef.cpu().numpy()
                self.detect_coef_[:, batch], self.detect_intercept_[batch] = coef[:-1], coef[-1]
                retry.extend(batch[~converged.cpu().numpy()])
                progress.update(len(batch))
        del A, A32
        for i in retry:
            model = LogisticRegression(C=1.0, max_iter=1000).fit(X_scaled, detected[:, i])
            self.detect_coef_[:, i], self.detect_intercept_[i] = model.coef_[0], model.intercept_[0]
        if retry:
            logger.warning(f"{len(retry)} detection models were refitted with sklearn: {list(names[retry][:20])}")

        # Level. With no more rows than features, ridge with a small alpha would fit the noise exactly.
        self.level_coef_ = np.zeros((n_features, n_genes))
        self.level_intercept_ = y.sum(axis=0, dtype=np.float64) / np.maximum(n_detected, 1)
        use_mean = np.flatnonzero((n_detected > 0) & (n_detected <= n_features))
        if len(use_mean):
            logger.warning(
                f"{len(use_mean)} of {n_genes} genes are detected in at most {n_features} training rows "
                f"(the number of features), so their mean level is used: {list(names[use_mean][:20])}")
        X_mean = X.mean(axis=0)
        X_centred = torch.tensor(X - X_mean, device=device)
        retry = []
        enough = np.flatnonzero(n_detected > n_features)
        with tqdm(total=len(enough), desc="level") as progress:
            for batch in _gene_batches(enough, n_rows, n_features, 8):
                coef, intercept, solved = _fit_ridge_batch(
                    X_centred, torch.tensor(y[:, batch], dtype=torch.float64, device=device),
                    torch.tensor(detected[:, batch], dtype=torch.float64, device=device), self.alpha_)
                coef = coef.cpu().numpy()
                self.level_coef_[:, batch] = coef
                self.level_intercept_[batch] = intercept.cpu().numpy() - X_mean @ coef
                retry.extend(batch[~solved.cpu().numpy()])
                progress.update(len(batch))
        for i in retry:
            model = Ridge(solver="lsqr", alpha=self.alpha_, max_iter=1000).fit(X[detected[:, i]], y[detected[:, i], i])
            self.level_coef_[:, i], self.level_intercept_[i] = model.coef_, model.intercept_
        if retry:
            logger.warning(f"{len(retry)} level models were refitted with sklearn: {list(names[retry][:20])}")
        return self

    def predict_parts(self, X):
        X = np.asarray(X, dtype=np.float64)
        p_detect = expit(self.scaler_.transform(X) @ self.detect_coef_ + self.detect_intercept_)
        return p_detect, np.clip(X @ self.level_coef_ + self.level_intercept_, 0, None)


class HurdleMLP(_HurdleBase):
    """One network with two outputs per gene: a detection logit and a standardised level.

    The default layers and optimiser settings match the ``mlp_torch`` head.

    scale_input: divide each input by its training SD (principal components have very different spreads).
    expression_weight: weight of an extra loss on the final prediction, P(detected) * level, in units of each gene's SD.
    n_nets: train this many networks from different seeds and average their two outputs.
    """

    def __init__(self, random_state=0, epochs=40, batch_size=128, lr=1e-3, hidden_dims=(1024, 512), dropout=0.2,
                 weight_decay=0.01, scale_input=False, expression_weight=0.0, n_nets=1):
        self.random_state = random_state
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.scale_input = scale_input
        self.expression_weight = expression_weight
        self.n_nets = n_nets

    def fit(self, X, y):
        from torch.utils.data import DataLoader, TensorDataset

        X, y = np.asarray(X, dtype=np.float32), _check_targets(y)
        self.x_mean_ = self.x_sd_ = None
        if self.scale_input:
            sd = X.std(axis=0)
            self.x_mean_, self.x_sd_ = X.mean(axis=0), np.where(sd > 0, sd, 1.0).astype(np.float32)
            X = self._scale(X)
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
        dataset = TensorDataset(torch.tensor(X), torch.tensor(detected, dtype=torch.float32),
                                torch.tensor(level, dtype=torch.float32))
        if self.expression_weight:
            y_sd = y.std(axis=0)
            mean, sd, y_sd = (torch.tensor(v, dtype=torch.float32, device=device)
                              for v in (self.level_mean_, self.level_sd_, np.where(y_sd > 0, y_sd, 1.0)))
        self.nets_ = []
        for i in range(self.n_nets):
            with torch.random.fork_rng(devices=cuda_devices):
                torch.manual_seed(self.random_state + 1000 * i)
                net = MLP(in_dim=X.shape[1], out_dim=2 * y.shape[1], hidden_dims=tuple(self.hidden_dims),
                          dropout=self.dropout).to(device)
                optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
                bce = nn.BCEWithLogitsLoss()
                loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True,
                                    drop_last=len(X) > self.batch_size)
                net.train()
                for epoch in range(self.epochs):
                    total_loss = 0.0
                    for xb, db, lb in loader:
                        xb, db, lb = xb.to(device), db.to(device), lb.to(device)
                        optimizer.zero_grad()
                        logits, pred_level = net(xb).chunk(2, dim=1)
                        level_loss = (db * (pred_level - lb) ** 2).sum() / db.sum().clamp(min=1)
                        loss = bce(logits, db) + level_loss
                        if self.expression_weight:
                            error = torch.sigmoid(logits) * (pred_level * sd + mean) - db * (lb * sd + mean)
                            loss = loss + self.expression_weight * ((error / y_sd) ** 2).mean()
                        loss.backward()
                        optimizer.step()
                        total_loss += loss.item()
                    logger.debug(f"Network {i+1}, epoch {epoch+1}, Loss {total_loss:.4f}")
            # Kept on the CPU so that model.pkl can be loaded without a GPU.
            self.nets_.append(net.cpu().eval())
        return self

    def _scale(self, X):
        return (np.asarray(X, dtype=np.float32) - self.x_mean_) / self.x_sd_

    def predict_parts(self, X):
        # Models saved before these options existed hold one network, `net_`, and no input scaling.
        nets = self.nets_ if hasattr(self, "nets_") else [self.net_]
        if getattr(self, "x_sd_", None) is not None:
            X = self._scale(X)
        p_detect = level = 0.0
        for net in nets:
            logits, z = forward_in_batches(net, X).double().chunk(2, dim=1)
            p_detect = p_detect + torch.sigmoid(logits).numpy() / len(nets)
            level = level + np.clip(z.numpy() * self.level_sd_ + self.level_mean_, 0, None) / len(nets)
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
