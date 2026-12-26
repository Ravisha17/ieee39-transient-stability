"""Multi-task PyTorch MLP: shared trunk, one head per target (9 generators + ANY) and an
optional auxiliary TSI-regression head used only as a training-time teacher signal."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator


def _torch():
    import torch
    return torch


class MultiHeadMLP(BaseEstimator):
    def __init__(self, hidden=256, n_layers=2, dropout=0.1, lr=1e-3, weight_decay=1e-4,
                 epochs=120, batch_size=128, aux_weight=0.3, pos_weight=True, seed=42, n_threads=4):
        self.hidden = hidden
        self.n_layers = n_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.aux_weight = aux_weight
        self.pos_weight = pos_weight
        self.seed = seed
        self.n_threads = n_threads

    def _build(self, d_in, n_out, n_aux):
        torch = _torch()
        nn = torch.nn

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                layers, d = [], d_in
                for _ in range(self.n_layers):
                    layers += [nn.Linear(d, self.hidden), nn.BatchNorm1d(self.hidden), nn.ReLU(),
                               nn.Dropout(self.dropout)]
                    d = self.hidden
                s.trunk = nn.Sequential(*layers)
                s.heads = nn.ModuleList([nn.Linear(d, 1) for _ in range(n_out)])
                s.aux = nn.Linear(d, n_aux) if n_aux else None

            def forward(s, x):
                h = s.trunk(x)
                logits = torch.cat([hd(h) for hd in s.heads], dim=1)
                return logits, (s.aux(h) if s.aux is not None else None)

        return Net()

    def fit(self, X, Y, aux=None):
        torch = _torch()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        torch.set_num_threads(self.n_threads)
        X = torch.tensor(np.asarray(X, np.float32))
        Y = torch.tensor(np.asarray(Y, np.float32))
        use_aux = aux is not None and self.aux_weight > 0
        A = torch.tensor(np.asarray(aux, np.float32) / 100.0) if use_aux else None
        self.dims_ = (X.shape[1], Y.shape[1], A.shape[1] if use_aux else 0)
        self.net_ = self._build(*self.dims_)
        pos = Y.mean(0).clamp(1e-3, 1 - 1e-3)
        pw = ((1 - pos) / pos).clamp(max=20.0) if self.pos_weight else torch.ones_like(pos)
        bce = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = int(np.ceil(len(X) / self.batch_size)) * self.epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        g = torch.Generator().manual_seed(self.seed)
        self.net_.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(X), generator=g)
            for i in range(0, len(X), self.batch_size):
                b = perm[i:i + self.batch_size]
                if len(b) < 2:
                    continue
                logits, a_hat = self.net_(X[b])
                loss = bce(logits, Y[b])
                if use_aux:
                    loss = loss + self.aux_weight * torch.mean((a_hat - A[b]) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        self.net_.eval()
        return self

    # The network class is local to _build, so pickle the weights + dims and rebuild on load.
    def __getstate__(self):
        state = self.__dict__.copy()
        if "net_" in state:
            state["net_"] = {k: v.detach().cpu().clone() for k, v in state["net_"].state_dict().items()}
        return state

    def __setstate__(self, state):
        weights = state.get("net_")
        self.__dict__.update(state)
        if isinstance(weights, dict):
            self.net_ = self._build(*self.dims_)
            self.net_.load_state_dict(weights)
            self.net_.eval()

    def predict_proba(self, X):
        torch = _torch()
        with torch.no_grad():
            logits, _ = self.net_(torch.tensor(np.asarray(X, np.float32)))
        return torch.sigmoid(logits).numpy()
