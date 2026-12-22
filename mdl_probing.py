"""
mdl_probing.py — Online-code MDL probing (Voita & Titov, 2020).

Instead of a single accuracy, MDL measures how many bits are needed to
transmit the labels given the activations when the probe is learned
incrementally. Data are ordered and split at timesteps t_1 < ... < t_T = n.
The first block is sent with a uniform code; every following block i+1 is
encoded with a probe trained on the first t_i examples:

    L_online = t_1 · log2(K) + Σ_i Σ_{j=t_i+1}^{t_{i+1}} −log2 p_i(y_j | x_j)

Compression = n·log2(K) / L_online (higher = labels are easier to extract).

Why it helps the non-linearity argument
* Every block is coded by a probe that never saw it, so overfitting is
  penalised automatically; a larger probe only wins if it learns *faster*
  from little data or reaches a better final fit.
* "MDL gain" = L_online(linear) − L_online(MLP) in bits. A positive gain that
  is also present at small data fractions is hard to attribute to raw capacity.

Notes
* Prefixes with < `min_train` examples or a single class are coded with a
  Laplace-smoothed frequency model (itself a valid code), so tiny first
  blocks do not crash probe training.
* Voita & Titov's timesteps (0.1 % ... 100 %) are used by default.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from probe_adapters import ConstantProbe, FitFn, predict_proba, to_numpy

VOITA_FRACTIONS = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.0625, 0.125, 0.25, 0.5, 1.0)


def _timesteps(n: int, fractions: Sequence[float], min_first: int) -> list:
    ts = sorted({min(n, max(min_first, int(round(f * n)))) for f in fractions} | {n})
    return ts


def online_codelength(X, y, fit_fn: FitFn, fractions: Sequence[float] = VOITA_FRACTIONS,
                      order_seed: int = 0, fit_seed: int = 0, n_classes: int = 2,
                      min_first: int = 2, min_train: int = 10, eps: float = 1e-6) -> dict:
    X = to_numpy(X).astype(np.float32)
    y = to_numpy(y).astype(int)
    n = len(y)
    perm = np.random.RandomState(order_seed).permutation(n)
    X, y = X[perm], y[perm]
    ts = _timesteps(n, fractions, min_first)

    uniform_bits_per_example = np.log2(n_classes)
    total = ts[0] * uniform_bits_per_example
    blocks = [{"t_start": 0, "t_end": ts[0], "bits": float(total), "coder": "uniform"}]
    for i in range(len(ts) - 1):
        a, b = ts[i], ts[i + 1]
        y_prefix = y[:a]
        if a < min_train or np.bincount(y_prefix, minlength=2).min() < 2:
            probe, coder = ConstantProbe.from_labels(y_prefix), "laplace"
        else:
            probe, coder = fit_fn(X[:a], y_prefix, fit_seed), "probe"
        p1 = np.clip(predict_proba(probe, X[a:b]), eps, 1 - eps)
        p_true = np.where(y[a:b] == 1, p1, 1 - p1)
        bits = float(-np.log2(p_true).sum())
        total += bits
        blocks.append({"t_start": a, "t_end": b, "bits": bits, "coder": coder,
                       "bits_per_example": bits / (b - a)})
    uniform = n * uniform_bits_per_example
    return {
        "online_codelength": float(total),
        "uniform_codelength": float(uniform),
        "compression": float(uniform / total),
        "n": n,
        "blocks": blocks,
    }


def mdl_compare(X, y, fit_fns: Dict[str, FitFn], linear_name: str,
                fractions: Sequence[float] = VOITA_FRACTIONS, order_seeds: Sequence[int] = (0, 1, 2),
                **kw) -> dict:
    """
    Online codelength for every probe, averaged over data orderings, and the
    MDL gain (bits saved) of each probe over the linear reference.

    Use the train+val pool here; keep the test set untouched.
    """
    per_probe = {}
    for name, fit_fn in fit_fns.items():
        runs = [online_codelength(X, y, fit_fn, fractions, order_seed=s, fit_seed=s, **kw)
                for s in order_seeds]
        lens = np.array([r["online_codelength"] for r in runs])
        per_probe[name] = {
            "online_codelength_mean": float(lens.mean()),
            "online_codelength_std": float(lens.std(ddof=1)) if len(lens) > 1 else 0.0,
            "compression_mean": float(np.mean([r["compression"] for r in runs])),
            "uniform_codelength": runs[0]["uniform_codelength"],
            # per-block bits/example averaged over orderings: shows *where*
            # (at which data size) a non-linear probe starts to win
            "bits_per_example_by_block": np.mean(
                [[blk.get("bits_per_example", np.nan) for blk in r["blocks"][1:]] for r in runs],
                axis=0).tolist(),
            "block_ends": [blk["t_end"] for blk in runs[0]["blocks"][1:]],
            "codelengths_per_order": lens.tolist(),
        }
    ref = per_probe[linear_name]
    gains = {}
    for name, rec in per_probe.items():
        if name == linear_name:
            continue
        diff = np.array(ref["codelengths_per_order"]) - np.array(rec["codelengths_per_order"])
        gains[name] = {
            "mdl_gain_bits": float(diff.mean()),
            "mdl_gain_relative": float(diff.mean() / ref["online_codelength_mean"]),
            "positive_in_all_orders": bool(np.all(diff > 0)),
        }
    return {"linear_reference": linear_name, "per_probe": per_probe, "gain_over_linear": gains}
