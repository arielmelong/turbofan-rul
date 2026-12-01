"""Models: a feature-based baseline, a 1D CNN and InceptionTime in PyTorch.

All models map a window of shape (window=30 cycles, n_features) to one RUL value
in cycles. The gradient-boosting baseline works on per-window summary statistics
(``window_features``); the two networks read the raw window. These are the
models compared in RQ1 (paper section 4); gradient boosting is the one served by
the API (section 7). MiniRocket and DrCIF come from the aeon library and are wired
in ``rul.benchmark``.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn


# ---------------------------------------------------------------- baseline
def window_features(X: np.ndarray) -> np.ndarray:
    """Summarise each window per sensor: last value, mean, std and slope.

    X has shape (n, window, n_features); the result has shape (n, 4 * n_features),
    blocks ordered [last | mean | std | slope]. The slope is per cycle.
    """
    n, t, f = X.shape
    # Centred time axis: with sum(time) = 0 the least-squares slope reduces to
    # sum(x * time) / sum(time**2), no intercept needed, vectorised over windows.
    time = np.arange(t, dtype=np.float32) - (t - 1) / 2
    slope = (X * time[None, :, None]).sum(axis=1) / (time ** 2).sum()
    return np.concatenate([X[:, -1, :], X.mean(axis=1), X.std(axis=1), slope], axis=1)


def make_baseline(seed: int = 42) -> HistGradientBoostingRegressor:
    """The gradient-boosting regressor used throughout (fixed hyper-parameters, no tuning on test)."""
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                         max_leaf_nodes=31, random_state=seed)


# ---------------------------------------------------------------- 1D CNN
class CNNRegressor(nn.Module):
    """Temporal CNN after Li et al. (2018): input (batch, window, features) -> RUL.

    The convolutions keep the time axis and the head flattens it, so the model
    knows *where* in the window a change happens. An earlier version averaged
    over time (global pooling); it lost exactly that information and overfitted
    badly (validation RMSE 15.6 vs 12.4).
    """

    def __init__(self, n_features: int, window: int = 30, channels: int = 32,
                 dropout: float = 0.5):
        super().__init__()
        layers: list[nn.Module] = []
        c_in = n_features
        for _ in range(3):
            layers += [nn.Conv1d(c_in, channels, kernel_size=10, padding="same"), nn.Tanh()]
            c_in = channels
        layers += [
            nn.Conv1d(channels, 1, kernel_size=3, padding="same"), nn.Tanh(),
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(window, 100), nn.Tanh(),
            nn.Linear(100, 1),
        ]
        self.net = nn.Sequential(*layers)
        # The network learns RUL on a 0..1 scale; the scale is stored with the
        # weights so a saved model predicts in cycles without extra config.
        self.register_buffer("y_scale", torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Conv1d expects (batch, channels, time): sensors become channels.
        return self.net(x.transpose(1, 2)).squeeze(-1) * self.y_scale


# ---------------------------------------------------------------- InceptionTime
class _InceptionModule(nn.Module):
    """One Inception block: parallel convolutions of several kernel sizes plus a max-pool branch.

    Input and output are (batch, channels, time); the output has
    ``filters * (len(kernel_sizes) + 1)`` channels.
    """

    def __init__(self, c_in: int, filters: int, kernel_sizes: tuple[int, ...], bottleneck: int = 32):
        super().__init__()
        # A 1x1 bottleneck cuts the channel count before the wide kernels; it is
        # pointless on a single-channel input, as in the original architecture.
        self.bottleneck = nn.Conv1d(c_in, bottleneck, 1, bias=False) if c_in > 1 else nn.Identity()
        c_b = bottleneck if c_in > 1 else c_in
        self.convs = nn.ModuleList(nn.Conv1d(c_b, filters, k, padding="same", bias=False)
                                   for k in kernel_sizes)
        self.pool = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1),
                                  nn.Conv1d(c_in, filters, 1, bias=False))
        self.bn = nn.BatchNorm1d(filters * (len(kernel_sizes) + 1))

    def forward(self, x):
        z = self.bottleneck(x)
        # The pooling branch reads the block input, not the bottleneck output.
        out = torch.cat([conv(z) for conv in self.convs] + [self.pool(x)], dim=1)
        return torch.relu(self.bn(out))


class InceptionTimeRegressor(nn.Module):
    """InceptionTime (Ismail Fawaz et al., 2020) for regression: input (batch, window, features) -> RUL.

    Six Inception modules with a residual connection every three, global average
    pooling and a linear output, as in the paper. Two deviations, both for a CPU
    budget: the kernel sizes are scaled to the 30-cycle window (paper: 10, 20, 40
    on long series), and one network is trained instead of an ensemble of five.
    """

    def __init__(self, n_features: int, window: int = 30, filters: int = 32, depth: int = 6,
                 kernel_sizes: tuple[int, ...] = (5, 11, 23)):
        super().__init__()
        c_out = filters * (len(kernel_sizes) + 1)
        self.modules_ = nn.ModuleList(_InceptionModule(n_features if i == 0 else c_out, filters, kernel_sizes)
                                      for i in range(depth))
        self.shortcuts = nn.ModuleList(
            nn.Sequential(nn.Conv1d(n_features if i == 0 else c_out, c_out, 1, bias=False),
                          nn.BatchNorm1d(c_out))
            for i in range(depth // 3))
        self.head = nn.Linear(c_out, 1)
        # Same RUL scaling convention as CNNRegressor (see fit_network).
        self.register_buffer("y_scale", torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        res = x
        for i, module in enumerate(self.modules_):
            x = module(x)
            # Residual connection over every group of three modules (after modules 3 and 6).
            if i % 3 == 2:
                x = torch.relu(x + self.shortcuts[i // 3](res))
                res = x
        return self.head(x.mean(dim=2)).squeeze(-1) * self.y_scale


# ---------------------------------------------------------------- training loop
def train_cnn(X_tr, y_tr, X_val, y_val, *, epochs: int = 100, batch_size: int = 256,
              lr: float = 1e-3, patience: int = 15, seed: int = 42, channels: int = 32,
              dropout: float = 0.5, weight_decay: float = 0.0, augment=None,
              log=None) -> tuple[CNNRegressor, list[dict]]:
    """Train the 1D CNN with AdamW and early stopping on validation RMSE (in cycles).

    X arrays have shape (n, window, n_features), y arrays hold RUL in cycles.
    The validation windows must come from engines not in the training set.
    Returns the model at its best validation epoch and the per-epoch history.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CNNRegressor(X_tr.shape[2], window=X_tr.shape[1], channels=channels, dropout=dropout)
    return fit_network(model, X_tr, y_tr, X_val, y_val, epochs=epochs, batch_size=batch_size, lr=lr,
                       patience=patience, seed=seed, weight_decay=weight_decay, augment=augment, log=log)


def fit_network(model: nn.Module, X_tr, y_tr, X_val, y_val, *, epochs: int = 100, batch_size: int = 256,
                lr: float = 1e-3, patience: int = 15, seed: int = 42, weight_decay: float = 0.0,
                augment=None, log=None) -> tuple[nn.Module, list[dict]]:
    """Train any network with a `y_scale` buffer; keep the epoch with the lowest validation RMSE.

    Seed torch before building the model: `seed` here only fixes the order of the mini-batches.
    `augment(x, y) -> (x, y)` (numpy, see `rul.augment`) transforms every training mini-batch,
    with fresh randomness at every epoch; validation windows are never augmented.
    """
    # Train on RUL / max(RUL), i.e. on 0..1, which suits the tanh activations;
    # y_scale multiplies the output back to cycles at inference.
    scale = float(np.max(y_tr)) or 1.0
    model.y_scale.fill_(scale)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    loss_fn = nn.MSELoss()

    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    Xv, yv = torch.from_numpy(X_val), torch.from_numpy(y_val)
    gen = torch.Generator().manual_seed(seed)

    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        total = 0.0
        for i in range(0, len(Xt), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xt[idx], yt[idx]
            if augment is not None:
                xa, ya = augment(xb.numpy(), yb.numpy())
                xb = torch.from_numpy(np.ascontiguousarray(xa, dtype=np.float32))
                yb = torch.from_numpy(np.ascontiguousarray(ya, dtype=np.float32))
            opt.zero_grad()
            loss = loss_fn(model(xb) / scale, yb / scale)
            loss.backward()
            opt.step()
            # Undo the scaling so the logged training RMSE is in cycles, weighted by batch size.
            total += loss.item() * scale ** 2 * len(idx)
        # predict_cnn switches to eval mode (dropout off); model.train() at the next epoch restores it.
        val_rmse = float(np.sqrt(np.mean((predict_cnn(model, Xv.numpy()) - yv.numpy()) ** 2)))
        train_rmse = (total / len(Xt)) ** 0.5
        sched.step(val_rmse)
        history.append({"epoch": epoch, "train_rmse": train_rmse, "val_rmse": val_rmse})
        if log:
            log(epoch, train_rmse, val_rmse)
        # Early stopping: an improvement must exceed 0.001 cycles to reset the patience counter.
        if val_rmse < best - 1e-3:
            best, wait = val_rmse, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def predict_cnn(model: nn.Module, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    """Predict in batches (works for any network trained with `fit_network`)."""
    model.eval()
    X = np.asarray(X, dtype=np.float32)
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(X[i:i + batch_size])).numpy()
                               for i in range(0, len(X), batch_size)]) if len(X) else np.empty(0, np.float32)
