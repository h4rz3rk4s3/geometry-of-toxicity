"""
probes.py — Probe definitions for (non-)linearity experiments.

Probes available:
  Linear:
    - LRProbe          Logistic Regression (AdamW, BCE loss)
    - RidgeProbe       Ridge Regression    (AdamW, MSE loss)
    - LinearSVMProbe   Linear SVM          (sklearn LinearSVC)

  Non-linear:
    - NonLinearProbe   Configurable-depth MLP (ReLU activations)

Factory:
    - make_nonlinear_probe(hidden_dim, depth)
        Returns a fully-configured class whose `from_data`, `pred`, and
        `__str__` behave identically to the linear probes, allowing it to
        be dropped into any ProbeClasses list without special-casing.

All probes expose the same interface:
    ProbeClass.from_data(acts, labels, **kwargs) -> probe instance
    probe.pred(acts)                             -> torch.Tensor (float, 0/1)
    ProbeClass.__str__()                         -> str name (class-level)
"""
import copy
import warnings
import torch as t
import numpy as np
import math
from torch.utils.data import TensorDataset, DataLoader
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.calibration import CalibratedClassifierCV


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_tensor(x, device='cpu'):
    if isinstance(x, np.ndarray):
        return t.from_numpy(x).float().to(device)
    return x.float().to(device)

def _split(acts: t.Tensor, labels: t.Tensor, val_fraction: float, seed: int):
    """
    Split (acts, labels) into train and val portions, stratified by label.

    Stratification ensures class balance is preserved in both splits, which
    matters for binary toxicity classification where class ratios vary by
    dataset. Uses a fixed seed so results are reproducible across probe types.
    """
    n = len(labels)
    rng = np.random.RandomState(seed)

    # Stratified split: sample val indices from each class separately
    pos_idx = (labels.cpu().numpy() == 1).nonzero()[0]
    neg_idx = (labels.cpu().numpy() == 0).nonzero()[0]

    n_val_pos = max(1, int(len(pos_idx) * val_fraction))
    n_val_neg = max(1, int(len(neg_idx) * val_fraction))

    val_pos = rng.choice(pos_idx, n_val_pos, replace=False)
    val_neg = rng.choice(neg_idx, n_val_neg, replace=False)
    val_idx = np.sort(np.concatenate([val_pos, val_neg]))

    train_mask = np.ones(n, dtype=bool)
    train_mask[val_idx] = False
    train_idx = np.where(train_mask)[0]

    return (
        acts[train_idx], labels[train_idx],
        acts[val_idx],   labels[val_idx],
    )

def _val_acc_torch(probe: t.nn.Module, val_acts: t.Tensor,
                   val_labels: t.Tensor) -> float:
    """
    Compute validation accuracy using the probe's own pred() method.
    Works for LR, Ridge, and NonLinear probes without special-casing.
    """
    probe.eval()
    with t.no_grad():
        preds = probe.pred(val_acts)
    probe.train()
    return (preds == val_labels.to(preds.device)).float().mean().item()

class _EarlyStopping:
    """
    Monitors validation accuracy and signals when training should stop.

    Stops when val accuracy has not improved by at least `min_delta` for
    `patience` consecutive checks.  Stores the best weights via deepcopy so
    they can be restored at the end of training regardless of when the plateau
    was detected.

    Parameters
    ----------
    patience  : number of epochs without improvement before stopping
    min_delta : minimum improvement in val accuracy that resets the counter
    """

    def __init__(self, patience: int = 10, min_delta: float = 1e-3, min_steps: int = 10):
        self.patience   = patience
        self.min_delta  = min_delta
        self.min_steps  = min_steps
        self._best_acc  = -np.inf
        self._counter   = 0
        self._best_state: dict | None = None
        self.best_epoch  = 0
        self.best_val_acc = 0.0

    def step(self, val_acc: float, epoch: int, model: t.nn.Module) -> bool:
        """
        Call once per epoch.  Returns True when training should stop.

        Saves a deepcopy of model weights whenever a new best is found,
        so `restore(model)` always gives the best checkpoint.
        """
        if epoch <= self.min_steps:
            return False # continue training
        if val_acc > self._best_acc + self.min_delta:
            self._best_acc   = val_acc
            self._counter    = 0
            self.best_epoch   = epoch
            self.best_val_acc = val_acc
            # deepcopy moves to CPU to avoid holding a duplicate on GPU
            self._best_state = copy.deepcopy(
                {k: v.cpu() for k, v in model.state_dict().items()}
            )
        else:
            self._counter += 1

        return self._counter >= self.patience

    def restore(self, model: t.nn.Module) -> None:
        """Load the best-seen weights back into model (in-place)."""
        if self._best_state is not None:
            model.load_state_dict(
                {k: v.to(next(model.parameters()).device)
                 for k, v in self._best_state.items()}
            )


# ---------------------------------------------------------------------------
# Linear probes
# ---------------------------------------------------------------------------

class LRProbe(t.nn.Module):
    """
    Logistic Regression probe trained with AdamW + BCE loss.
    Equivalent to L2-regularised logistic regression.
    """

    def __init__(self, d_in: int):
        super().__init__()
        self.net = t.nn.Sequential(
            t.nn.Linear(d_in, 1, bias=True),
            t.nn.Sigmoid(),
        )

    def forward(self, x: t.Tensor, iid=None) -> t.Tensor:
        return self.net(x).squeeze(-1)

    def pred(self, x: t.Tensor, iid=None) -> t.Tensor:
        return self(x).round()

    @staticmethod
    def from_data_old(
        acts: t.Tensor,
        labels: t.Tensor,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        epochs: int = 1000,
        device: str = 'cpu',
    ) -> 'LRProbe':
        acts, labels = _to_tensor(acts, device), _to_tensor(labels, device)
        probe = LRProbe(acts.shape[-1]).to(device)
        opt = t.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(epochs):
            opt.zero_grad()
            t.nn.BCELoss()(probe(acts), labels).backward()
            opt.step()
        return probe
    
    @staticmethod
    def from_data(
        acts: t.Tensor,
        labels: t.Tensor,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        max_epochs: int = 1000,
        val_fraction: float = 0.20,
        patience: int = 100,
        min_delta: float = 1e-4,
        min_steps: int = 10,
        val_seed: int = 42,
        device: str = 'cpu',
    ) -> 'LRProbe':
        """
        Parameters
        ----------
        max_epochs    : ceiling on training epochs (early stopping fires first)
        val_fraction  : fraction of acts/labels used for the internal val split
        patience      : epochs without ≥ min_delta improvement before stopping
        min_delta     : minimum val-acc improvement that resets the counter
        val_seed      : RNG seed for the stratified val split (fixed for reproducibility)
        """
        acts, labels = _to_tensor(acts, device), _to_tensor(labels, device)

        tr_acts, tr_labels, val_acts, val_labels = _split(
            acts, labels, val_fraction, val_seed
        )

        probe = LRProbe(tr_acts.shape[-1]).to(device)
        opt   = t.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
        es    = _EarlyStopping(patience=patience, min_delta=min_delta, min_steps=min_steps)

        for epoch in range(max_epochs):
            probe.train()
            opt.zero_grad()
            t.nn.BCELoss()(probe(tr_acts), tr_labels).backward()
            opt.step()

            val_acc = _val_acc_torch(probe, val_acts, val_labels)
            if es.step(val_acc, epoch, probe):
                break

        es.restore(probe)
        probe.eval()

        probe.training_info = {
            "stopped_epoch": epoch,
            "best_epoch":    es.best_epoch,
            "best_val_acc":  es.best_val_acc,
            "converged":     epoch < max_epochs - 1,
        }

        print(probe.training_info)
        return probe

    @staticmethod
    def __str__() -> str:
        return "LRProbe"

    @property
    def direction(self) -> t.Tensor:
        return self.net[0].weight.data[0]

class ExactLRProbe:
    """
    Exact convex L2-regularized Logistic Regression probe solved via L-BFGS
    (sklearn LogisticRegression).

    Why this matters for Path B (INLP & Direction Alignment):
      Iterative AdamW with early stopping can retain random initialization or
      coordinate-wise sign-step bias in its weight vector direction `w`, which
      artificially inflates pairwise cosine similarities across sub-features.
      Solving the strictly convex L2-LR objective with L-BFGS guarantees a unique,
      deterministic, initialization-free direction vector `w*`.
    """

    def __init__(self, clf: LogisticRegression):
        self._clf = clf

    def pred(self, x: t.Tensor, iid=None) -> t.Tensor:
        x_np = x.detach().cpu().numpy() if isinstance(x, t.Tensor) else np.asarray(x)
        preds = self._clf.predict(x_np)
        return t.from_numpy(preds.astype(np.float32))

    @property
    def direction(self) -> t.Tensor:
        return t.from_numpy(self._clf.coef_[0].astype(np.float32))

    @staticmethod
    def from_data(
        acts: t.Tensor,
        labels: t.Tensor,
        C: float = 1.0,
        max_iter: int = 1000,
        val_seed: int = 42,
        device: str = "cpu",
    ) -> "ExactLRProbe":
        x_np = acts.detach().cpu().numpy() if isinstance(acts, t.Tensor) else np.asarray(acts)
        y_np = (
            labels.detach().cpu().numpy().astype(int)
            if isinstance(labels, t.Tensor)
            else np.asarray(labels).astype(int)
        )
        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter, random_state=val_seed)
        clf.fit(x_np, y_np)
        probe = ExactLRProbe(clf)
        probe.training_info = {
            "n_iter": int(clf.n_iter_[0]) if hasattr(clf, "n_iter_") else None,
            "converged": True,
        }
        return probe

    @staticmethod
    def __str__() -> str:
        return "ExactLRProbe"

class RidgeProbe(t.nn.Module):
    """
    Ridge (L2-regularised linear) probe trained with AdamW + MSE loss.
    """

    def __init__(self, d_in: int):
        super().__init__()
        self.net = t.nn.Linear(d_in, 1, bias=True)

    def forward(self, x: t.Tensor, iid=None) -> t.Tensor:
        return self.net(x).squeeze(-1)

    def pred(self, x: t.Tensor, iid=None) -> t.Tensor:
        return (self(x) > 0).float()

    @staticmethod
    def from_data(
        acts: t.Tensor,
        labels: t.Tensor,
        lr: float = 1e-3,
        weight_decay: float = 1.0,
        epochs: int = 1000,
        device: str = 'cpu',
    ) -> 'RidgeProbe':
        acts, labels = _to_tensor(acts, device), _to_tensor(labels, device)
        probe = RidgeProbe(acts.shape[-1]).to(device)
        opt = t.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(epochs):
            opt.zero_grad()
            t.nn.MSELoss()(probe(acts), labels).backward()
            opt.step()
        return probe

    @staticmethod
    def __str__() -> str:
        return "RidgeProbe"

    @property
    def direction(self) -> t.Tensor:
        return self.net.weight.data[0]


class LinearSVMProbe:
    """
    Linear SVM probe using sklearn's LinearSVC.

    Uses CalibratedClassifierCV to expose probability estimates (not strictly
    needed for binary accuracy but keeps the interface consistent).

    Note: this probe is NOT a torch.nn.Module — it wraps a sklearn estimator.
    It exposes the same from_data / pred / __str__ interface as the torch probes.
    """

    def __init__(self, clf):
        self._clf = clf  # fitted CalibratedClassifierCV

    def pred(self, x: t.Tensor, iid=None) -> t.Tensor:
        x_np = x.detach().cpu().numpy() if isinstance(x, t.Tensor) else x
        preds = self._clf.predict(x_np)
        return t.from_numpy(preds.astype(np.float32))

    @staticmethod
    def from_data(
        acts: t.Tensor,
        labels: t.Tensor,
        C: float = 1.0,
        max_iter: int = 2000,
        device: str = 'cpu',   # kept for API compatibility, unused
    ) -> 'LinearSVMProbe':
        acts_np = acts.detach().cpu().numpy() if isinstance(acts, t.Tensor) else acts
        labels_np = labels.detach().cpu().numpy().astype(int) if isinstance(labels, t.Tensor) else labels.astype(int)

        base = LinearSVC(C=C, max_iter=max_iter, dual='auto')
        clf = CalibratedClassifierCV(base, cv=3)
        clf.fit(acts_np, labels_np)
        return LinearSVMProbe(clf)

    @staticmethod
    def __str__() -> str:
        return "LinearSVMProbe"


# ---------------------------------------------------------------------------
# Non-linear probes
# ---------------------------------------------------------------------------

def _train_torch_probe(
    probe: t.nn.Module,
    acts: t.Tensor,
    labels: t.Tensor,
    *,
    max_epochs: int = 150,
    batch_size: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    val_fraction: float = 0.20,
    patience: int = 10,
    min_delta: float = 1e-4,
    min_steps: int = 10,
    val_seed: int = 42,
    device: str = "cpu",
    verbose: bool = False,
) -> t.nn.Module:
    """Shared training loop so LR-bottleneck, Max-of-K, and MLP use identical optimization."""
    acts = _to_tensor(acts, device)
    labels = _to_tensor(labels, device)

    tr_acts, tr_labels, val_acts, val_labels = _split(
        acts, labels, val_fraction, val_seed
    )

    probe = probe.to(device)
    loader = DataLoader(TensorDataset(tr_acts, tr_labels),
                        batch_size=batch_size, shuffle=True)
    opt = t.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = t.nn.BCEWithLogitsLoss()
    es = _EarlyStopping(patience=patience, min_delta=min_delta, min_steps=min_steps)

    epoch = 0
    for epoch in range(max_epochs):
        probe.train()
        for batch_acts, batch_labels in loader:
            opt.zero_grad()
            criterion(probe(batch_acts), batch_labels).backward()
            opt.step()

        val_acc = _val_acc_torch(probe, val_acts, val_labels)
        if es.step(val_acc, epoch, probe):
            break

    es.restore(probe)
    probe.eval()
    probe.training_info = {
        "stopped_epoch": epoch,
        "best_epoch":    es.best_epoch,
        "best_val_acc":  es.best_val_acc,
        "converged":     epoch < max_epochs - 1,
    }
    if verbose:
        print(probe.training_info)
    return probe


class LinearBottleneckProbe(t.nn.Module):
    """
    Control probe: exact same parameter count, depth, dropout, and optimizer as
    NonLinearProbe, but with NO non-linear activation. Collapses to an affine
    function at inference time.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 512, depth: int = 2, dropout: float = 0.1):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(depth):
            layers.append(t.nn.Linear(in_dim, hidden_dim))
            layers.append(t.nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(t.nn.Linear(hidden_dim, 1))
        self.net = t.nn.Sequential(*layers)

    def forward(self, x: t.Tensor, iid=None) -> t.Tensor:
        return self.net(x).squeeze(-1)

    def pred(self, x: t.Tensor, iid=None) -> t.Tensor:
        with t.no_grad():
            return (t.sigmoid(self(x)) > 0.5).float()

    @staticmethod
    def from_data(acts: t.Tensor, labels: t.Tensor, hidden_dim: int = 512,
                  depth: int = 2, dropout: float = 0.1, **kwargs) -> "LinearBottleneckProbe":
        probe = LinearBottleneckProbe(acts.shape[-1], hidden_dim=hidden_dim,
                                      depth=depth, dropout=dropout)
        return _train_torch_probe(probe, acts, labels, **kwargs)

    @staticmethod
    def __str__() -> str:
        return "LinearBottleneckProbe"


class MaxHyperplaneProbe(t.nn.Module):
    """
    Smooth union-of-K-half-spaces probe (disjunctive OR of K linear sub-features).
    Logit = (1/tau) * (logsumexp(tau * (W x + b)) - log(K)).
    At K=1, identical to logistic regression with bias.
    """

    def __init__(self, input_dim: int, num_hyperplanes: int = 8,
                 temperature: float = 5.0, dropout: float = 0.1):
        super().__init__()
        self.dropout = t.nn.Dropout(dropout)
        self.linear = t.nn.Linear(input_dim, num_hyperplanes, bias=True)
        self.num_hyperplanes = num_hyperplanes
        self.temperature = temperature

    def forward(self, x: t.Tensor, iid=None) -> t.Tensor:
        scores = self.linear(self.dropout(x))  # [N, K]
        return (
            t.logsumexp(self.temperature * scores, dim=-1)
            - math.log(self.num_hyperplanes)
        ) / self.temperature

    def pred(self, x: t.Tensor, iid=None) -> t.Tensor:
        with t.no_grad():
            return (t.sigmoid(self(x)) > 0.5).float()

    @property
    def directions(self) -> t.Tensor:
        """Returns the K learned linear sub-feature directions of shape [K, D]."""
        return self.linear.weight.detach()

    @staticmethod
    def from_data(acts: t.Tensor, labels: t.Tensor, num_hyperplanes: int = 8,
                  temperature: float = 5.0, dropout: float = 0.1, **kwargs) -> "MaxHyperplaneProbe":
        probe = MaxHyperplaneProbe(acts.shape[-1], num_hyperplanes=num_hyperplanes,
                                   temperature=temperature, dropout=dropout)
        return _train_torch_probe(probe, acts, labels, **kwargs)

    @staticmethod
    def __str__() -> str:
        return "MaxHyperplaneProbe"


class NonLinearProbe(t.nn.Module):
    """
    Configurable-depth MLP probe for binary classification.

    Architecture:  Linear → (ReLU → Dropout → Linear) × (depth-1) → Linear(1)

    Args:
        input_dim  : Dimension of the input activation space.
        hidden_dim : Width of every hidden layer.
        depth      : Number of hidden layers (default 2 matches the paper).
        dropout    : Dropout rate applied after each hidden activation.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        depth: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")

        layers: list = []
        in_dim = input_dim
        for _ in range(depth):
            layers.append(t.nn.Linear(in_dim, hidden_dim))
            layers.append(t.nn.ReLU())
            layers.append(t.nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(t.nn.Linear(hidden_dim, 1))

        self.net = t.nn.Sequential(*layers)

    def forward(self, x: t.Tensor, iid=None) -> t.Tensor:
        return self.net(x).squeeze(-1)

    def pred(self, x: t.Tensor, iid=None) -> t.Tensor:
        with t.no_grad():
            probs = t.sigmoid(self(x))
        return (probs > 0.5).float()


        self._hidden_dim = hidden_dim
        self._depth = depth
    @staticmethod
    def from_data_old(
        acts: t.Tensor,
        labels: t.Tensor,
        hidden_dim: int = 512,
        depth: int = 2,
        epochs: int = 20,
        batch_size: int = 32,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        dropout: float = 0.1,
        device: str = 'cpu',
    ) -> 'NonLinearProbe':
        acts = _to_tensor(acts, device)
        labels = _to_tensor(labels, device)

        probe = NonLinearProbe(
            acts.shape[-1],
            hidden_dim=hidden_dim,
            depth=depth,
            dropout=dropout,
        ).to(device)

        loader = DataLoader(
            TensorDataset(acts, labels),
            batch_size=batch_size,
            shuffle=True,
        )
        opt = t.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = t.nn.BCEWithLogitsLoss()

        for _ in range(epochs):
            probe.train()
            for batch_acts, batch_labels in loader:
                opt.zero_grad()
                criterion(probe(batch_acts), batch_labels).backward()
                opt.step()

        probe.eval()
        return probe
    
    @staticmethod
    def from_data(
        acts: t.Tensor,
        labels: t.Tensor,
        hidden_dim: int = 512,
        depth: int = 2,
        max_epochs: int = 150,
        batch_size: int = 32,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        dropout: float = 0.1,
        val_fraction: float = 0.20,
        patience: int = 20,
        min_delta: float = 1e-4,
        min_steps: int = 10,
        val_seed: int = 42,
        device: str = 'cpu',
    ) -> 'NonLinearProbe':
        acts   = _to_tensor(acts, device)
        labels = _to_tensor(labels, device)

        tr_acts, tr_labels, val_acts, val_labels = _split(
            acts, labels, val_fraction, val_seed
        )

        probe = NonLinearProbe(
            tr_acts.shape[-1],
            hidden_dim=hidden_dim,
            depth=depth,
            dropout=dropout,
        ).to(device)

        loader    = DataLoader(TensorDataset(tr_acts, tr_labels),
                               batch_size=batch_size, shuffle=True)
        opt       = t.optim.AdamW(probe.parameters(), lr=lr,
                                  weight_decay=weight_decay)
        criterion = t.nn.BCEWithLogitsLoss()
        es        = _EarlyStopping(patience=patience, min_delta=min_delta, min_steps=min_steps)

        for epoch in range(max_epochs):
            probe.train()
            for batch_acts, batch_labels in loader:
                opt.zero_grad()
                criterion(probe(batch_acts), batch_labels).backward()
                opt.step()

            val_acc = _val_acc_torch(probe, val_acts, val_labels)
            if es.step(val_acc, epoch, probe):
                break

        es.restore(probe)
        probe.eval()
        probe.training_info = {
            "stopped_epoch": epoch,
            "best_epoch":    es.best_epoch,
            "best_val_acc":  es.best_val_acc,
            "converged":     epoch < max_epochs - 1,
        }

        print(probe.training_info)
        return probe

    @staticmethod
    def __str__() -> str:
        return "NonLinearProbe"

    @property
    def direction(self) -> t.Tensor:
        # First weight matrix — used for e.g. activation patching compatibility
        return self.net[0].weight.data[0]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_nonlinear_probe(hidden_dim: int = 512, depth: int = 2):
    """
    Returns a fully-configured NonLinearProbe *class* (not instance) baking in
    the given hidden_dim and depth.

    The returned class:
      - can be used anywhere a ProbeClass is expected
      - has a descriptive __str__() → e.g. "NonLinearProbe_128x2"
      - passes hidden_dim / depth automatically to from_data and __init__

    Example
    -------
    >>> NLP_128 = make_nonlinear_probe(128, depth=2)
    >>> probe = NLP_128.from_data(train_acts, train_labels)
    >>> NLP_128.__str__()
    'NonLinearProbe_128x2'
    """
    _hd = hidden_dim
    _d  = depth
    _name = f"NonLinearProbe_{_hd}x{_d}"

    class _ConfiguredNLP(NonLinearProbe):

        def __init__(self, input_dim: int):
            super().__init__(input_dim, hidden_dim=_hd, depth=_d)

        @staticmethod
        def from_data(
            acts: t.Tensor,
            labels: t.Tensor,
            **kwargs,
        ) -> '_ConfiguredNLP':
            # Allow caller to override, but default to baked-in values
            kwargs.setdefault('hidden_dim', _hd)
            kwargs.setdefault('depth', _d)
            device = kwargs.pop('device', 'cpu')
            return NonLinearProbe.from_data(acts, labels, device=device, **kwargs)

        @staticmethod
        def __str__() -> str:
            return _name

    _ConfiguredNLP.__name__     = _name
    _ConfiguredNLP.__qualname__ = _name
    return _ConfiguredNLP

def make_linear_bottleneck_probe(hidden_dim: int = 512, depth: int = 2):
    _name = f"LinearBottleneckProbe_{hidden_dim}x{depth}"

    class _ConfiguredLBP(LinearBottleneckProbe):
        def __init__(self, input_dim: int):
            super().__init__(input_dim, hidden_dim=hidden_dim, depth=depth)

        @staticmethod
        def from_data(acts: t.Tensor, labels: t.Tensor, **kwargs):
            kwargs.setdefault("hidden_dim", hidden_dim)
            kwargs.setdefault("depth", depth)
            return LinearBottleneckProbe.from_data(acts, labels, **kwargs)

        @staticmethod
        def __str__() -> str:
            return _name

    _ConfiguredLBP.__name__ = _ConfiguredLBP.__qualname__ = _name
    return _ConfiguredLBP


def make_max_hyperplane_probe(num_hyperplanes: int = 8, temperature: float = 5.0):
    _name = f"MaxHyperplaneProbe_K{num_hyperplanes}"

    class _ConfiguredMHP(MaxHyperplaneProbe):
        def __init__(self, input_dim: int):
            super().__init__(input_dim, num_hyperplanes=num_hyperplanes, temperature=temperature)

        @staticmethod
        def from_data(acts: t.Tensor, labels: t.Tensor, **kwargs):
            kwargs.setdefault("num_hyperplanes", num_hyperplanes)
            kwargs.setdefault("temperature", temperature)
            return MaxHyperplaneProbe.from_data(acts, labels, **kwargs)

        @staticmethod
        def __str__() -> str:
            return _name

    _ConfiguredMHP.__name__ = _ConfiguredMHP.__qualname__ = _name
    return _ConfiguredMHP


# ---------------------------------------------------------------------------
# Convenience: default capacity-scaling suite used in the paper
# ---------------------------------------------------------------------------

#: Five MLP widths used for the non-linearity capacity sweep (paper §X).
NL_HIDDEN_DIMS = [8, 16, 32, 64, 128, 256, 512]

#: Two depths used for the depth-scaling ablation (paper §X).
NL_DEPTHS = [1, 2, 3]

#: Ready-made probe classes for the capacity sweep at depth=2.
CAPACITY_SWEEP_PROBES = [make_nonlinear_probe(hd, depth=2) for hd in NL_HIDDEN_DIMS]

#: All linear baselines in one list.
LINEAR_PROBES = [LRProbe, RidgeProbe, LinearSVMProbe]
