"""
planted_structure.py — Ground-truth validation of the non-linearity metrics on
*real* activations.

We keep the model's activations X (so the input distribution, anisotropy and
outlier dimensions are exactly those of the probed layer) and replace the
label with a function of X whose geometry we control:

    linear   y = 1[u1·x > median]                         (negative control)
    xor      y = 1[u1·x > median] XOR 1[u2·x > q_p]        (positive control)
    band     y = 1[|u1·x − median| < median|u1·x − median|] (positive control)
    radial   y = 1[‖P x − μ‖ > median]   in a 3-d subspace  (positive control)

u1, u2 and P are random orthonormal combinations of the top principal
components, so they lie in high-variance directions the model actually uses.
The labels are deterministic functions of x, hence the Bayes accuracy is 1
(up to optional label noise). Because the linear task is linearly separable
by construction and the others are not, the expected outcome is known:

    linear  -> certified gap ≈ 0  (specificity)
    others  -> certified gap > 0  (sensitivity)

`xor_quantile` gives a dose-response: as p -> 1 the second bit is almost
constant and the XOR task degenerates into the linear one, so the gap should
shrink monotonically. This is a direct, label-free calibration of NL_mean,
NL_C and the certified gap.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from probe_adapters import to_numpy

PLANTED_KINDS = ("linear", "xor", "band", "radial")


def top_principal_components(X: np.ndarray, k: int = 10, max_rows: int = 5000,
                             seed: int = 0) -> tuple:
    X = to_numpy(X).astype(np.float64)
    if len(X) > max_rows:
        X = X[np.random.RandomState(seed).choice(len(X), max_rows, replace=False)]
    mu = X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return Vt[:k].T, mu  # (d, k), (d,)


def random_directions_in_span(U: np.ndarray, m: int, rng: np.random.RandomState) -> np.ndarray:
    """m orthonormal directions that are random combinations of the columns of U."""
    A = rng.randn(U.shape[1], m)
    Q, _ = np.linalg.qr(U @ A)
    return Q[:, :m]


def planted_labels(X, kind: str, seed: int = 0, k_pcs: int = 10, xor_quantile: float = 0.5,
                   radial_dims: int = 3, label_noise: float = 0.0,
                   pcs: Optional[tuple] = None) -> tuple:
    """Return (labels, meta) for one planted task on activations X."""
    if kind not in PLANTED_KINDS:
        raise ValueError(f"kind must be one of {PLANTED_KINDS}")
    X = to_numpy(X).astype(np.float64)
    rng = np.random.RandomState(seed)
    U, mu = pcs if pcs is not None else top_principal_components(X, k_pcs, seed=seed)
    Xc = X - mu
    D = random_directions_in_span(U, max(2, radial_dims), rng)
    s1, s2 = Xc @ D[:, 0], Xc @ D[:, 1]
    # decorrelate the second projection from the first (still a linear
    # projection of x), so that the two XOR bits are ~independent and the
    # XOR task stays balanced on anisotropic activations
    s2 = s2 - (np.cov(s1, s2)[0, 1] / np.var(s1, ddof=1)) * s1

    if kind == "linear":
        y = s1 > np.median(s1)
    elif kind == "xor":
        y = (s1 > np.median(s1)) ^ (s2 > np.quantile(s2, xor_quantile))
    elif kind == "band":
        dev = np.abs(s1 - np.median(s1))
        y = dev < np.median(dev)
    else:  # radial
        Z = Xc @ D[:, :radial_dims]
        r = np.linalg.norm(Z - Z.mean(axis=0), axis=1)
        y = r > np.median(r)
    y = y.astype(int)
    if label_noise > 0:
        flip = rng.rand(len(y)) < label_noise
        y = np.where(flip, 1 - y, y)
    meta = {"kind": kind, "seed": seed, "k_pcs": k_pcs, "xor_quantile": xor_quantile,
            "radial_dims": radial_dims, "label_noise": label_noise,
            "positive_rate": float(y.mean()),
            "expected_nonlinear": kind != "linear"}
    return y, meta


def planted_suite(X, kinds: Sequence[str] = PLANTED_KINDS, seeds: Sequence[int] = (0,),
                  xor_quantiles: Sequence[float] = (0.5,), **kw) -> list:
    """
    Enumerate planted tasks. Returns a list of (labels, meta). Pass each label
    vector through the same decodability pipeline used for the real features.
    """
    X = to_numpy(X)
    pcs = top_principal_components(X, kw.get("k_pcs", 10))
    tasks = []
    for s in seeds:
        for kind in kinds:
            qs = xor_quantiles if kind == "xor" else (0.5,)
            for q in qs:
                y, meta = planted_labels(X, kind, seed=s, xor_quantile=q, pcs=pcs, **kw)
                tasks.append((y, meta))
    return tasks


def sensitivity_specificity(records: Sequence[dict], epsilon: float = 0.0) -> Dict[str, float]:
    """
    records: dicts with keys 'expected_nonlinear' (bool) and 'lcb' (certified gap).
    A task is flagged non-linear iff lcb > epsilon.
    """
    pos = [r for r in records if r["expected_nonlinear"]]
    neg = [r for r in records if not r["expected_nonlinear"]]
    tp = sum(r["lcb"] > epsilon for r in pos)
    tn = sum(r["lcb"] <= epsilon for r in neg)
    return {
        "sensitivity": tp / len(pos) if pos else float("nan"),
        "specificity": tn / len(neg) if neg else float("nan"),
        "n_pos": len(pos), "n_neg": len(neg), "epsilon": epsilon,
    }
