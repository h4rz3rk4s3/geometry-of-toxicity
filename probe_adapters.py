"""
probe_adapters.py — Uniform fitting / prediction interface for all probes.

Why this module exists
----------------------
The probes in `probes_with_dynamic_hidden.py` expose `from_data` / `pred`, but
the new analyses (ε-linear decodability, control tasks, MDL) also need
(a) class probabilities, (b) seeded fits, (c) quiet fits (the original probes
print their training info on every call), and (d) a *strong* linear baseline.

The strong linear baseline matters for the paper's argument. The original
`LRProbe` has no bias term and is trained with AdamW + early stopping, so a
reviewer can argue that the MLP gain partly reflects a sub-optimally trained
linear probe. `SklearnLRProbe` closes that gap: it is L2-regularised logistic
regression *with* intercept, solved to convergence by L-BFGS (a convex problem,
so there is no optimisation confound), with the regularisation strength chosen
on a held-out validation split.

All fit functions created here share the signature

    fit_fn(X: np.ndarray, y: np.ndarray, seed: int) -> probe

and every probe can be passed to `predict_proba(probe, X)` -> P(y=1 | x).
"""
from __future__ import annotations

import contextlib
import io
import random
from typing import Callable, Dict, Iterable, Optional

import numpy as np
import torch as t
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FitFn = Callable[[np.ndarray, np.ndarray, int], object]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def to_numpy(x) -> np.ndarray:
    if isinstance(x, t.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    t.manual_seed(seed)


def es_holdout_indices(y: np.ndarray, fraction: float = 0.20, seed: int = 42):
    """
    Exact replica of `probes_with_dynamic_hidden._split` (stratified,
    RandomState(seed), positives drawn before negatives, max(1, int(n·f))
    per class). Returns (train_idx, holdout_idx) into y.

    Every probe in the suite therefore trains on the same 80 % and uses the
    same 20 % for early stopping / C selection, and that 20 % is also the
    validation set on which the best linear and best MLP probe are chosen.
    """
    y = to_numpy(y).reshape(-1)
    n = len(y)
    rng = np.random.RandomState(seed)
    pos_idx = (y == 1).nonzero()[0]
    neg_idx = (y == 0).nonzero()[0]
    val_pos = rng.choice(pos_idx, max(1, int(len(pos_idx) * fraction)), replace=False)
    val_neg = rng.choice(neg_idx, max(1, int(len(neg_idx) * fraction)), replace=False)
    hold = np.sort(np.concatenate([val_pos, val_neg]))
    mask = np.ones(n, dtype=bool)
    mask[hold] = False
    return np.where(mask)[0], hold


# ---------------------------------------------------------------------------
# Fallback probe for degenerate training sets (used by MDL on tiny prefixes)
# ---------------------------------------------------------------------------

class ConstantProbe:
    """Predicts the Laplace-smoothed class frequency of its training labels."""

    def __init__(self, p1: float):
        self.p1 = float(p1)

    @staticmethod
    def from_labels(y: np.ndarray) -> "ConstantProbe":
        y = np.asarray(y)
        return ConstantProbe((y.sum() + 1.0) / (len(y) + 2.0))

    def predict_proba(self, X) -> np.ndarray:
        return np.full(len(X), self.p1)

    def pred(self, X) -> t.Tensor:
        return t.from_numpy((self.predict_proba(X) > 0.5).astype(np.float32))

    @staticmethod
    def __str__() -> str:
        return "ConstantProbe"


# ---------------------------------------------------------------------------
# Strong, convex linear baseline
# ---------------------------------------------------------------------------

class SklearnLRProbe:
    """
    L2-regularised logistic regression with intercept, solved to convergence.

    * Convex objective + L-BFGS  -> the reported linear accuracy is not limited
      by optimisation (unlike SGD/AdamW with early stopping).
    * Intercept                  -> no reliance on activation centring.
    * Standardisation (optional) -> robust to the massive-activation
      dimensions present in Qwen3/Llama-3 residual streams.
    * C chosen on the same 80/20 split the paper's probes use for early
      stopping (`es_holdout_indices`), and by default the final model is fit
      on the same 80 %, so all probes see exactly the same training data.
    """

    C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)

    def __init__(self, scaler: Optional[StandardScaler], clf: LogisticRegression, C: float):
        self.scaler = scaler
        self.clf = clf
        self.C = C

    def _transform(self, X) -> np.ndarray:
        X = to_numpy(X).astype(np.float64)
        return self.scaler.transform(X) if self.scaler is not None else X

    @staticmethod
    def from_data(
        acts,
        labels,
        C_grid: Iterable[float] = C_GRID,
        val_fraction: float = 0.20,
        val_seed: int = 42,
        standardize: bool = True,
        max_iter: int = 5000,
        min_n_for_selection: int = 40,
        refit_on_all: bool = False,
        device: str = "cpu",  # kept for API compatibility; unused
    ):
        X = to_numpy(acts).astype(np.float64)
        y = to_numpy(labels).astype(int)
        if len(np.unique(y)) < 2:
            return ConstantProbe.from_labels(y)

        def _fit(Xf, yf, C):
            scaler = StandardScaler().fit(Xf) if standardize else None
            Xs = scaler.transform(Xf) if scaler is not None else Xf
            clf = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs")
            with contextlib.redirect_stderr(io.StringIO()):
                clf.fit(Xs, yf)
            return scaler, clf

        C_grid = list(C_grid)
        best_C = 1.0
        counts = np.bincount(y, minlength=2)
        if len(y) >= min_n_for_selection and counts.min() >= 4:
            tr, va = es_holdout_indices(y, val_fraction, val_seed)
        else:
            tr, va = np.arange(len(y)), np.array([], dtype=int)
        if len(C_grid) > 1 and len(va) > 0:
            best_acc = -1.0
            # iterate from strongest to weakest regularisation so that ties
            # are broken in favour of the simpler (more regularised) model
            for C in sorted(C_grid):
                scaler, clf = _fit(X[tr], y[tr], C)
                Xv = scaler.transform(X[va]) if scaler is not None else X[va]
                acc = (clf.predict(Xv) == y[va]).mean()
                if acc > best_acc + 1e-12:
                    best_acc, best_C = acc, C
        fit_idx = np.arange(len(y)) if refit_on_all else tr
        if len(np.unique(y[fit_idx])) < 2:
            return ConstantProbe.from_labels(y)
        scaler, clf = _fit(X[fit_idx], y[fit_idx], best_C)
        return SklearnLRProbe(scaler, clf, best_C)

    def predict_proba(self, X) -> np.ndarray:
        return self.clf.predict_proba(self._transform(X))[:, 1]

    def pred(self, X) -> t.Tensor:
        return t.from_numpy((self.predict_proba(X) > 0.5).astype(np.float32))

    @staticmethod
    def __str__() -> str:
        return "SklearnLRProbe"


# ---------------------------------------------------------------------------
# Generic probability / prediction access for every probe type
# ---------------------------------------------------------------------------

def _ends_with_sigmoid(module: t.nn.Module) -> bool:
    net = getattr(module, "net", None)
    if isinstance(net, t.nn.Sequential) and len(net) > 0:
        return isinstance(net[-1], t.nn.Sigmoid)
    return False


def predict_proba(probe, X) -> np.ndarray:
    """Return P(y = 1 | x) as a 1-D numpy array for any supported probe."""
    if hasattr(probe, "predict_proba"):
        return np.asarray(probe.predict_proba(X), dtype=np.float64)
    if hasattr(probe, "_clf"):  # LinearSVMProbe (calibrated sklearn wrapper)
        return probe._clf.predict_proba(to_numpy(X))[:, 1].astype(np.float64)
    if isinstance(probe, t.nn.Module):
        device = next(probe.parameters()).device
        Xt = t.as_tensor(to_numpy(X), dtype=t.float32, device=device)
        probe.eval()
        with t.no_grad():
            out = probe(Xt).float()
        p = out if _ends_with_sigmoid(probe) else t.sigmoid(out)
        return p.cpu().numpy().astype(np.float64).reshape(-1)
    raise TypeError(f"Don't know how to get probabilities from {type(probe)}")


def predict_labels(probe, X) -> np.ndarray:
    if hasattr(probe, "pred"):
        return to_numpy(probe.pred(t.as_tensor(to_numpy(X), dtype=t.float32,
                                               device=_device_of(probe)))).astype(int).reshape(-1)
    return (predict_proba(probe, X) > 0.5).astype(int)


def _device_of(probe) -> str:
    if isinstance(probe, t.nn.Module):
        try:
            return str(next(probe.parameters()).device)
        except StopIteration:
            return "cpu"
    return "cpu"


# ---------------------------------------------------------------------------
# Fit-function factories
# ---------------------------------------------------------------------------

def make_fit_fn(ProbeClass, device: str = "cpu", quiet: bool = True,
                deterministic: bool = False, **kwargs) -> FitFn:
    """
    Wrap any probe class exposing `from_data(acts, labels, **kw)` into a
    seeded, (optionally) silent `fit_fn(X, y, seed)`.

    `deterministic=True` marks probes whose result does not depend on the seed
    (e.g. the convex sklearn LR); callers may then fit once and reuse it.
    """

    def fit_fn(X, y, seed: int = 0):
        set_all_seeds(seed)
        y_np = to_numpy(y)
        if len(np.unique(y_np)) < 2:
            return ConstantProbe.from_labels(y_np)
        if ProbeClass is SklearnLRProbe:
            return SklearnLRProbe.from_data(X, y_np, **kwargs)
        Xt = t.as_tensor(to_numpy(X), dtype=t.float32)
        yt = t.as_tensor(y_np, dtype=t.float32)
        ctx = contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
        with ctx:
            return ProbeClass.from_data(Xt, yt, device=device, **kwargs)

    fit_fn.deterministic = deterministic or ProbeClass is SklearnLRProbe
    fit_fn.probe_name = ProbeClass.__str__() if hasattr(ProbeClass, "__str__") else str(ProbeClass)
    return fit_fn


def default_linear_family(device: str = "cpu", include_paper_lr: bool = True) -> Dict[str, FitFn]:
    """
    Linear probes used as the baseline family.

    'LRProbe' is the probe reported in the paper (kept as the *reference* so
    that NL_mean / NL_C remain comparable to the submitted version);
    'SklearnLRProbe' is the convex, tuned baseline used for the conservative,
    certified gap.
    """
    fam: Dict[str, FitFn] = {"SklearnLRProbe": make_fit_fn(SklearnLRProbe)}
    if include_paper_lr:
        from probes_with_dynamic_hidden import LRProbe
        fam = {"LRProbe": make_fit_fn(LRProbe, device=device), **fam}
    return fam


def mlp_sweep(hidden_dims=(8, 16, 32, 64, 128, 256, 512), depth: int = 2,
              device: str = "cpu", **probe_kwargs) -> Dict[str, FitFn]:
    """
    The capacity sweep used in the paper (2-layer MLPs of varying width).

    `probe_kwargs` (e.g. lr=1e-3, max_epochs=300) override the paper's training
    defaults. Use them for low-dimensional inputs such as the 2-d circle
    subspace, where the paper recipe (lr 1e-4, <= 75 epochs) underfits.
    """
    from probes_with_dynamic_hidden import make_nonlinear_probe
    out: Dict[str, FitFn] = {}
    for hd in hidden_dims:
        cls = make_nonlinear_probe(hd, depth=depth)
        out[f"MLP_{hd}"] = make_fit_fn(cls, device=device, **probe_kwargs)
    return out
