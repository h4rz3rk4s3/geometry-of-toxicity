r"""
decodability.py — ε-linear decodability with a certified (lower-bounded) gap.

Formal setting (to be stated in the paper)
------------------------------------------
Let R_ℓ ∈ R^d be the residual-stream activation at layer ℓ and Y ∈ {0,1} the
feature label, (R_ℓ, Y) ~ D.

* Bayes accuracy:            A*_ℓ = sup_f  P(f(R_ℓ) = Y)
* Linear procedure L:        a fixed recipe that maps a training sample S to
                             a linear classifier L(S) (here: the best of a
                             tuned linear family, selected on validation data).
* Linear gap of L:           Δ_ℓ(L) = A*_ℓ − A(L(S))
* Definition. The feature is ε-linearly decodable at layer ℓ (w.r.t. L) iff
  Δ_ℓ(L) ≤ ε.

Proposition (lower bound). For any classifier h that is trained and selected
without access to the test set T,  A(h) ≤ A*_ℓ.  Hence

        Δ_ℓ(L)  ≥  γ  :=  A(h) − A(L(S)).

γ is estimated on T by the paired accuracy difference γ̂. If γ_LCB is a
one-sided (1−α) lower confidence bound for γ, then P(Δ_ℓ(L) ≥ γ_LCB) ≥ 1−α
(asymptotically, for the bootstrap). Rejecting "ε-linearly decodable" whenever
γ_LCB > ε therefore controls the type-I error at level α. The bound is
conservative: it under-estimates Δ_ℓ(L) by A* − A(h) ≥ 0.

Caveats that must be reported with it
* The gap is relative to the linear *procedure*, not to the population-optimal
  hyperplane. A stronger linear procedure can only shrink it; this is why the
  linear side uses a convex, intercept-carrying, regularisation-tuned logistic
  regression in addition to the paper's LRProbe.
* h and L(S) must be selected on validation data. Taking the max over MLP
  capacities on the *test* set would bias γ̂ upwards (winner's curse).
* Decodability is not use: a positive gap shows that linear methods miss
  decodable signal, not that the model computes with it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
from scipy import stats

from probe_adapters import FitFn, predict_proba, to_numpy

DEFAULT_EPSILONS = (0.0, 0.01, 0.02, 0.05)


# ---------------------------------------------------------------------------
# Data splits
# ---------------------------------------------------------------------------

@dataclass
class Split:
    """
    X_train is what every probe's `from_data` receives.

    `val_idx` (paper mode): the validation set is the subset X_train[val_idx]
    that every probe holds out internally (early stopping / C selection) and
    never fits on. Otherwise X_val is a separate set.
    """
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    val_idx: Optional[np.ndarray] = None

    def relabel(self, y_train, y_val, y_test) -> "Split":
        y_train = np.asarray(y_train)
        if self.val_idx is not None:
            y_val = y_train[self.val_idx]
        return Split(self.X_train, y_train, self.X_val, np.asarray(y_val),
                     self.X_test, np.asarray(y_test), self.val_idx)

    def project(self, P: np.ndarray, mean: Optional[np.ndarray] = None) -> "Split":
        mu = 0.0 if mean is None else mean
        return Split((self.X_train - mu) @ P, self.y_train, (self.X_val - mu) @ P, self.y_val,
                     (self.X_test - mu) @ P, self.y_test, self.val_idx)


def datamanager_split_mask(n: int, split: float = 0.85, seed: int = 42) -> np.ndarray:
    """
    Boolean train mask, identical to `utils.DataManager.add_dataset`:
        t.manual_seed(seed); train = t.randperm(n) < int(split * n)
    (random, not stratified). Reproduces the paper's test sets exactly.
    """
    import torch as t
    t.manual_seed(seed)
    return (t.randperm(n) < int(split * n)).numpy()


def paper_split(X, y, split: float = 0.85, seed: int = 42, es_fraction: float = 0.20,
                es_seed: int = 42) -> Split:
    """
    The notebook's protocol: 85/15 train/test via DataManager, then the probes'
    internal stratified 80/20 early-stopping split of the train part, which
    also serves as the validation set for probe selection.
    """
    from probe_adapters import es_holdout_indices
    X, y = to_numpy(X).astype(np.float32), to_numpy(y).astype(int)
    m = datamanager_split_mask(len(y), split, seed)
    Xtr, ytr = X[m], y[m]
    _, va = es_holdout_indices(ytr, es_fraction, es_seed)
    return Split(Xtr, ytr, Xtr[va], ytr[va], X[~m], y[~m], va)


def three_way_split_indices(y: np.ndarray, fractions=(0.70, 0.15, 0.15), seed: int = 0,
                            groups: Optional[np.ndarray] = None):
    """
    Stratified train/val/test indices (70/15/15 as in the paper).

    If `groups` is given, whole groups (e.g. template ids) are assigned to one
    split, so that the test set contains only unseen contexts. Stratification
    is then approximate.
    """
    y = np.asarray(y)
    f_tr, f_va, f_te = fractions
    assert abs(f_tr + f_va + f_te - 1.0) < 1e-6
    rng = np.random.RandomState(seed)
    if groups is not None:
        groups = np.asarray(groups)
        uniq = rng.permutation(np.unique(groups))
        n_te = max(1, int(round(len(uniq) * f_te)))
        n_va = max(1, int(round(len(uniq) * f_va)))
        te_g, va_g = set(uniq[:n_te]), set(uniq[n_te:n_te + n_va])
        te = np.where(np.isin(groups, list(te_g)))[0]
        va = np.where(np.isin(groups, list(va_g)))[0]
        tr = np.where(~np.isin(groups, list(te_g | va_g)))[0]
        return tr, va, te
    tr, va, te = [], [], []
    for cls in np.unique(y):
        idx = rng.permutation(np.where(y == cls)[0])
        n_te = int(round(len(idx) * f_te))
        n_va = int(round(len(idx) * f_va))
        te.append(idx[:n_te]); va.append(idx[n_te:n_te + n_va]); tr.append(idx[n_te + n_va:])
    return (np.sort(np.concatenate(tr)), np.sort(np.concatenate(va)), np.sort(np.concatenate(te)))


def make_split(X, y, fractions=(0.70, 0.15, 0.15), seed: int = 0, groups=None) -> Split:
    X, y = to_numpy(X).astype(np.float32), to_numpy(y).astype(int)
    tr, va, te = three_way_split_indices(y, fractions, seed, groups)
    return Split(X[tr], y[tr], X[va], y[va], X[te], y[te])


# ---------------------------------------------------------------------------
# Fitting a probe family
# ---------------------------------------------------------------------------

def _correct(probe, X, y) -> np.ndarray:
    return ((predict_proba(probe, X) > 0.5).astype(int) == y).astype(float)


def fit_and_score(fit_fns: Dict[str, FitFn], split: Split, seeds: Sequence[int] = (0, 1, 2),
                  extra_tests: Optional[Dict[str, tuple]] = None) -> Dict[str, dict]:
    """
    Fit every probe for every seed on split.X_train; record per-example
    correctness on train / val / test and on any `extra_tests`
    ({name: (X, y)}, e.g. the other datasets of the notebook's evaluation).
    Deterministic probes are fitted once.

    In paper mode (split.val_idx set) 'train_acc' is computed on the 80 % the
    probe actually fitted, and 'val_acc' on the held-out 20 %.

    Returns name -> {
        'train_acc', 'val_acc', 'test_acc'      (means over seeds),
        'test_correct'  (n_test,) seed-averaged correctness in [0, 1],
        'tests': {eval_name: {'acc', 'acc_per_seed', 'correct'}}
    }
    """
    extra_tests = extra_tests or {}
    fit_mask = np.ones(len(split.y_train), dtype=bool)
    if split.val_idx is not None:
        fit_mask[split.val_idx] = False
    out: Dict[str, dict] = {}
    for name, fit_fn in fit_fns.items():
        run_seeds = [seeds[0]] if getattr(fit_fn, "deterministic", False) else list(seeds)
        tr_c, va_c, te_c = [], [], []
        ex_c = {k: [] for k in extra_tests}
        for s in run_seeds:
            probe = fit_fn(split.X_train, split.y_train, s)
            tr_c.append(_correct(probe, split.X_train[fit_mask], split.y_train[fit_mask]))
            va_c.append(_correct(probe, split.X_val, split.y_val))
            te_c.append(_correct(probe, split.X_test, split.y_test))
            for k, (Xe, ye) in extra_tests.items():
                ex_c[k].append(_correct(probe, Xe, ye))
        tr_c, va_c, te_c = np.array(tr_c), np.array(va_c), np.array(te_c)
        rec = {
            "train_acc": float(tr_c.mean()),
            "val_acc": float(va_c.mean()),
            "test_acc": float(te_c.mean()),
            "val_acc_per_seed": va_c.mean(axis=1).tolist(),
            "test_acc_per_seed": te_c.mean(axis=1).tolist(),
            "test_acc_seed_std": float(te_c.mean(axis=1).std(ddof=1)) if len(run_seeds) > 1 else 0.0,
            "test_correct": te_c.mean(axis=0),
            "n_seeds": len(run_seeds),
            "tests": {},
        }
        for k, runs in ex_c.items():
            arr = np.array(runs)
            rec["tests"][k] = {"acc": float(arr.mean()), "acc_per_seed": arr.mean(axis=1).tolist(),
                               "correct": arr.mean(axis=0)}
        out[name] = rec
    return out


def select_on_validation(scores: Dict[str, dict], names: Iterable[str]) -> str:
    """Pick the probe with the highest validation accuracy (never the test set)."""
    names = list(names)
    return max(names, key=lambda n: (scores[n]["val_acc"], -names.index(n)))


# ---------------------------------------------------------------------------
# Inference on the paired gap
# ---------------------------------------------------------------------------

def paired_bootstrap(correct_a: np.ndarray, correct_b: np.ndarray, n_boot: int = 10_000,
                     seed: int = 0) -> np.ndarray:
    """Bootstrap distribution of mean(correct_a − correct_b), resampling test examples."""
    d = np.asarray(correct_a, float) - np.asarray(correct_b, float)
    rng = np.random.default_rng(seed)
    n = len(d)
    out = np.empty(n_boot)
    chunk = 1000
    for i in range(0, n_boot, chunk):
        m = min(chunk, n_boot - i)
        idx = rng.integers(0, n, size=(m, n))
        out[i:i + m] = d[idx].mean(axis=1)
    return out


def mcnemar_exact_one_sided(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """
    Exact McNemar test of H0: A(a) = A(b) against H1: A(a) > A(b).

    Seed-averaged correctness is binarised by majority vote over seeds.
    """
    a = np.asarray(correct_a) >= 0.5
    b = np.asarray(correct_b) >= 0.5
    n01 = int(np.sum(~a & b))   # b right, a wrong
    n10 = int(np.sum(a & ~b))   # a right, b wrong
    n = n01 + n10
    p = 1.0 if n == 0 else float(stats.binomtest(n10, n, 0.5, alternative="greater").pvalue)
    return {"n10": n10, "n01": n01, "p_value": p}


def gap_inference(correct_nl: np.ndarray, correct_lin: np.ndarray,
                  epsilons: Sequence[float] = DEFAULT_EPSILONS, alpha: float = 0.05,
                  n_boot: int = 10_000, seed: int = 0) -> dict:
    """
    Point estimate, two-sided CI, one-sided LCB and ε-tests for γ = A(h) − A(L).

    The bootstrap p-value for H0: γ ≤ ε is the bootstrap mass at or below ε
    (percentile inversion, consistent with the reported LCB).
    """
    gap = float(np.mean(correct_nl) - np.mean(correct_lin))
    boot = paired_bootstrap(correct_nl, correct_lin, n_boot, seed)
    lcb = float(np.quantile(boot, alpha))
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    eps_tests = {}
    for eps in epsilons:
        p = (np.sum(boot <= eps) + 1.0) / (n_boot + 1.0)
        eps_tests[f"{eps:g}"] = {"p_value": float(p), "reject_eps_linear": bool(lcb > eps)}
    return {
        "gap": gap,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "lcb": lcb,              # certified lower bound on the linear gap Δ(L)
        "alpha": alpha,
        "mcnemar": mcnemar_exact_one_sided(correct_nl, correct_lin),
        "epsilon_tests": eps_tests,
        "n_test": int(len(correct_nl)),
    }


def pooled_gap_inference(pairs: Sequence[dict], epsilons: Sequence[float] = DEFAULT_EPSILONS,
                         alpha: float = 0.05, n_boot: int = 10_000, seed: int = 0) -> dict:
    """
    Certified gap for a *feature group*, matching the notebook's aggregation:
    the gap is the unweighted mean over (training medley, evaluation dataset)
    pairs of the per-pair accuracy difference.

    pairs: [{'eval_key': str, 'correct_nl': array, 'correct_lin': array}, ...]
    'eval_key' identifies the evaluation *example set* (e.g. 'hatecheck:test'
    or 'hatecheck:full'). Pairs sharing an eval_key are scored on the same
    examples, so each bootstrap replicate resamples those examples once and
    reuses the indices for all such pairs (keeps their correlation).
    """
    rng = np.random.default_rng(seed)
    diffs = [np.asarray(p["correct_nl"], float) - np.asarray(p["correct_lin"], float) for p in pairs]
    keys = [p["eval_key"] for p in pairs]
    sizes = {}
    for k, d in zip(keys, diffs):
        if sizes.setdefault(k, len(d)) != len(d):
            raise ValueError(f"pairs with eval_key {k!r} have different lengths")
    gap = float(np.mean([d.mean() for d in diffs]))
    boot = np.zeros(n_boot)
    chunk = 500
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        for k, n in sizes.items():
            idx = rng.integers(0, n, size=(m, n))          # shared by all pairs with key k
            for kk, d in zip(keys, diffs):
                if kk == k:
                    boot[start:start + m] += d[idx].mean(axis=1)
    boot /= len(diffs)
    lcb = float(np.quantile(boot, alpha))
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    eps_tests = {f"{e:g}": {"p_value": float((np.sum(boot <= e) + 1.0) / (n_boot + 1.0)),
                            "reject_eps_linear": bool(lcb > e)} for e in epsilons}
    return {"gap": gap, "ci_low": float(lo), "ci_high": float(hi), "lcb": lcb, "alpha": alpha,
            "epsilon_tests": eps_tests, "n_pairs": len(pairs), "n_eval_sets": len(sizes)}


# ---------------------------------------------------------------------------
# NL_mean and NL_C (paper, Eq. 9 and Eqs. 12-13)
# ---------------------------------------------------------------------------

def nl_mean(gains: Sequence[float]) -> float:
    return float(np.mean(gains))


def nl_c(gains: Sequence[float]) -> dict:
    """
    NL_C = G · C with G = max_k g_k and C = mean_k clip(g_k / G, 0, 1).
    For G ≤ 0 (no capacity beats the linear probe) we set C = 0 and NL_C = 0.
    """
    g = np.asarray(gains, float)
    G = float(g.max())
    if G <= 0:
        return {"G": G, "C": 0.0, "NL_C": 0.0}
    C = float(np.clip(g / G, 0.0, 1.0).mean())
    return {"G": G, "C": C, "NL_C": G * C}


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def epsilon_linear_decodability(
    split: Split,
    linear_fits: Dict[str, FitFn],
    nonlinear_fits: Dict[str, FitFn],
    seeds: Sequence[int] = (0, 1, 2),
    reference_linear: Optional[str] = "LRProbe",
    epsilons: Sequence[float] = DEFAULT_EPSILONS,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    scores: Optional[Dict[str, dict]] = None,
) -> dict:
    """
    Run the full ε-linear-decodability analysis on one (model, layer, dataset).

    * best linear  = val-selected among `linear_fits`  (conservative baseline)
    * best non-lin = val-selected among `nonlinear_fits`
    * certified gap = paired bootstrap LCB of A(best non-lin) − A(best linear)
    * per-capacity gains g_k, NL_mean and NL_C are reported both against the
      paper's reference LR (comparable to the submitted figures) and against
      the best linear probe (conservative).
    """
    if scores is None:
        scores = fit_and_score({**linear_fits, **nonlinear_fits}, split, seeds)

    best_lin = select_on_validation(scores, linear_fits)
    best_nl = select_on_validation(scores, nonlinear_fits)

    certified = gap_inference(scores[best_nl]["test_correct"], scores[best_lin]["test_correct"],
                              epsilons, alpha, n_boot)

    def _sweep(baseline: str) -> dict:
        gains = [scores[n]["test_acc"] - scores[baseline]["test_acc"] for n in nonlinear_fits]
        return {"baseline": baseline, "gains": dict(zip(nonlinear_fits, gains)),
                "NL_mean": nl_mean(gains), **nl_c(gains)}

    result = {
        "best_linear": best_lin,
        "best_nonlinear": best_nl,
        "certified": certified,
        "sweep_vs_best_linear": _sweep(best_lin),
        "accuracies": {n: {k: v for k, v in s.items() if k not in ("test_correct", "test_proba")}
                       for n, s in scores.items()},
    }
    if reference_linear is not None and reference_linear in scores:
        result["sweep_vs_reference"] = _sweep(reference_linear)
        result["reference_gap"] = gap_inference(scores[best_nl]["test_correct"],
                                                scores[reference_linear]["test_correct"],
                                                epsilons, alpha, n_boot)
        # How much of the paper's gain disappears once the linear side is
        # optimised properly? Large values signal an optimisation confound.
        result["linear_baseline_shortfall"] = (scores[best_lin]["test_acc"]
                                               - scores[reference_linear]["test_acc"])
    return result


def _sweep_from_acc(acc: Dict[str, float], nonlinear_names: Sequence[str], baseline_acc: float,
                    baseline: str) -> dict:
    gains = [acc[n] - baseline_acc for n in nonlinear_names]
    return {"baseline": baseline, "gains": dict(zip(nonlinear_names, gains)),
            "NL_mean": nl_mean(gains), **nl_c(gains)}


def medley_analysis(scores_by_medley: Dict[str, Dict[str, dict]],
                    eval_keys: Dict[str, Dict[str, str]],
                    linear_names: Sequence[str], nonlinear_names: Sequence[str],
                    reference_linear: Optional[str] = "LRProbe",
                    epsilons: Sequence[float] = DEFAULT_EPSILONS, alpha: float = 0.05,
                    n_boot: int = 10_000) -> dict:
    """
    The notebook's design: one probe set per training medley, each evaluated
    on every evaluation dataset (in-distribution test part if the dataset is
    in the medley, the full dataset otherwise).

    scores_by_medley: medley -> fit_and_score(...) output (with extra_tests)
    eval_keys:        medley -> {eval_dataset: example-set key}

    Returns
      'selection' : best linear / best MLP per medley (chosen on validation)
      'pairs'     : per (medley -> eval) certified gap, NL_mean / NL_C
      'pooled'    : the feature-group result at this layer:
                    * sweep_vs_reference  = the paper's NL_mean / NL_C exactly
                      (accuracies averaged over all pairs, minus LRProbe)
                    * sweep_vs_best_linear (conservative baseline)
                    * certified           = pooled gap with LCB
                    * wilcoxon_pairs      = signed-rank test over pair gaps
    """
    selection, pairs, pooled_pairs = {}, {}, []
    pair_acc, pair_bl_acc = [], []
    for med, scores in scores_by_medley.items():
        bl = select_on_validation(scores, linear_names)
        bn = select_on_validation(scores, nonlinear_names)
        selection[med] = {"best_linear": bl, "best_nonlinear": bn,
                          "val_acc": {n: scores[n]["val_acc"] for n in scores},
                          "train_acc": {n: scores[n]["train_acc"] for n in scores}}
        for ev, key in eval_keys[med].items():
            cn, cl = scores[bn]["tests"][ev]["correct"], scores[bl]["tests"][ev]["correct"]
            acc = {n: scores[n]["tests"][ev]["acc"] for n in scores}
            rec = {"medley": med, "eval": ev, "eval_key": key,
                   "certified": gap_inference(cn, cl, epsilons, alpha, n_boot),
                   "accuracies": acc,
                   "acc_seed_std": {n: float(np.std(scores[n]["tests"][ev]["acc_per_seed"], ddof=1))
                                    if len(scores[n]["tests"][ev]["acc_per_seed"]) > 1 else 0.0
                                    for n in scores},
                   "sweep_vs_best_linear": _sweep_from_acc(acc, nonlinear_names, acc[bl], bl)}
            if reference_linear in acc:
                rec["sweep_vs_reference"] = _sweep_from_acc(acc, nonlinear_names, acc[reference_linear],
                                                             reference_linear)
            pairs[f"{med}->{ev}"] = rec
            pooled_pairs.append({"eval_key": key, "correct_nl": cn, "correct_lin": cl})
            pair_acc.append(acc)
            pair_bl_acc.append(acc[bl])

    names = list(pair_acc[0])
    mean_acc = {n: float(np.mean([a[n] for a in pair_acc])) for n in names}
    pooled = {
        "accuracies": mean_acc,
        "certified": pooled_gap_inference(pooled_pairs, epsilons, alpha, n_boot),
        "sweep_vs_best_linear": _sweep_from_acc(mean_acc, nonlinear_names, float(np.mean(pair_bl_acc)),
                                                "best_linear_per_medley"),
        "wilcoxon_pairs": wilcoxon_across_units([p["certified"]["gap"] for p in pairs.values()]),
        "n_pairs": len(pairs),
    }
    if reference_linear in mean_acc:
        pooled["sweep_vs_reference"] = _sweep_from_acc(mean_acc, nonlinear_names,
                                                       mean_acc[reference_linear], reference_linear)
        pooled["linear_baseline_shortfall"] = float(np.mean(pair_bl_acc) - mean_acc[reference_linear])
    return {"selection": selection, "pairs": pairs, "pooled": pooled}


# ---------------------------------------------------------------------------
# Multiple testing and aggregation across units
# ---------------------------------------------------------------------------

def benjamini_hochberg(p_values: Sequence[float], q: float = 0.05) -> dict:
    """BH-adjusted p-values and rejections (e.g. across all layers of a model)."""
    p = np.asarray(p_values, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty(n)
    adjusted[order] = np.minimum(adj, 1.0)
    return {"p_adjusted": adjusted.tolist(), "reject": (adjusted <= q).tolist()}


def holm(p_values: Sequence[float], alpha: float = 0.05) -> dict:
    p = np.asarray(p_values, float)
    n = len(p)
    order = np.argsort(p)
    adj_sorted = np.maximum.accumulate((n - np.arange(n)) * p[order])
    adjusted = np.empty(n)
    adjusted[order] = np.minimum(adj_sorted, 1.0)
    return {"p_adjusted": adjusted.tolist(), "reject": (adjusted <= alpha).tolist()}


def wilcoxon_across_units(gains: Sequence[float], alternative: str = "greater") -> dict:
    """
    One-sample Wilcoxon signed-rank test that the median gain across units
    (e.g. datasets at a given layer, or layers within a decile) exceeds 0.
    """
    g = np.asarray(gains, float)
    g = g[~np.isnan(g)]
    if len(g) < 2 or np.allclose(g, 0):
        return {"statistic": None, "p_value": 1.0, "n": int(len(g))}
    res = stats.wilcoxon(g, alternative=alternative, zero_method="wilcox")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue), "n": int(len(g))}
