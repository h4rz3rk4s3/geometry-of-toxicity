"""
positive_controls.py — Circular (non-linear) features as a natural positive
control (Engels et al., 2024, "Not All Language Model Features Are Linear").

Engels et al. show that months and days of the week lie on a circle in a
low-dimensional subspace of the residual stream. On a circle:

* a *contiguous* arc (e.g. Jan–Jun) is cut off by one line   -> linearly separable
* an *alternating* labelling (odd vs. even month) needs many cuts -> not linearly
  separable in the circle plane, but trivially separable for an MLP

So the same circle yields a matched pair of tasks: the contiguous task is a
within-feature negative control and the alternating task a positive control.

Important caveat (report it!)
-----------------------------
There are only 12 months. In the full d-dimensional residual stream, 12 tight
clusters are in general position and *every* labelling of them is linearly
separable. In the full space the alternating task may therefore look linear:
decodability-based measures cannot see geometric non-linearity of
low-cardinality concepts. The positive control is meaningful in the circle
subspace (identified from the circle *position* of each month, never from the
task label, on training data only). Toxicity is a high-cardinality concept with thousands of distinct
inputs, so this failure mode does not apply to the main results, but the
contrast is worth one sentence in the paper.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from probe_adapters import to_numpy


def group_centroids(X, groups) -> tuple:
    X, groups = to_numpy(X), np.asarray(groups)
    uniq = np.unique(groups)
    C = np.stack([X[groups == g].mean(axis=0) for g in uniq])
    return uniq, C


def circular_subspace(X_train, groups_train, k: int = 2, method: str = "regression",
                      n_positions: Optional[int] = None) -> tuple:
    """
    Identify the plane that carries the circular representation, using
    training data only and never the task label. Returns (P (d, k), mean, info).

    method='regression' (default, k = 2)
        Ridge-regress the known circle position (cos θ_g, sin θ_g),
        θ_g = 2πg/G, on the activations and orthonormalise the two weight
        vectors. This is a circular probe in the spirit of Engels et al.; it
        finds the circle even when month-identity directions carry more
        variance than the circle itself (which defeats plain PCA).
    method='centroid_pca'
        PCA on the per-group centroids (Engels et al.'s exploratory view).

    `info` reports how circle-like the projected centroids are
    (cyclic_order_score, and the regression R²). Interpret the positive
    control only at layers where the circle is actually present.
    """
    X = to_numpy(X_train).astype(np.float64)
    groups = np.asarray(groups_train)
    uniq, C = group_centroids(X, groups)
    mu = X.mean(axis=0)
    info = {"method": method, "n_groups": int(len(uniq))}

    if method == "regression":
        from sklearn.linear_model import RidgeCV
        G = n_positions or int(groups.max()) + 1
        theta = 2 * np.pi * groups / G
        T = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        reg = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(X - mu, T)
        info["circle_r2"] = float(reg.score(X - mu, T))
        info["ridge_alpha"] = float(reg.alpha_)
        P, _ = np.linalg.qr(reg.coef_.T)          # (d, 2), orthonormal
        P = P[:, :2]
    elif method == "centroid_pca":
        cmu = C.mean(axis=0)
        _, S, Vt = np.linalg.svd(C - cmu, full_matrices=False)
        P = Vt[:k].T
        var = S ** 2
        info["explained_centroid_variance"] = float(var[:k].sum() / var.sum())
    else:
        raise ValueError(method)
    info.update(cyclic_order_score((C - mu) @ P[:, :2], uniq))
    return P, mu, info


def cyclic_order_score(Z2: np.ndarray, group_ids) -> dict:
    """
    How circle-like is the arrangement of centroids in the 2-d plane?
    Sort groups by angle and count how many angular neighbours are also
    neighbours in the natural cyclic order (Jan–Feb, ..., Dec–Jan).
    1.0 = perfect circle in the right order; ~2/(G−1) = random.
    """
    group_ids = np.asarray(group_ids)
    G = len(group_ids)
    ang = np.arctan2(Z2[:, 1], Z2[:, 0])
    order = group_ids[np.argsort(ang)]
    rank = {g: i for i, g in enumerate(sorted(group_ids))}
    hits = sum(((rank[order[i]] - rank[order[(i + 1) % G]]) % G) in (1, G - 1) for i in range(G))
    return {"cyclic_order_score": hits / G,
            "chance_level": 2.0 / max(G - 1, 1),
            "angle_order": [int(g) if np.issubdtype(type(g), np.integer) else str(g) for g in order]}


def circle_projection_for_split(split, groups_train, k: int = 2, method: str = "regression",
                                n_positions: Optional[int] = None):
    """Project all parts of a decodability Split onto the circle subspace."""
    P, mu, info = circular_subspace(split.X_train, groups_train, k, method, n_positions)
    return split.project(P, mu), info
