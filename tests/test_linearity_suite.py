"""
Synthetic tests with known ground truth for every new analysis.

Run:  python -m pytest tests -q        (from the repository root)
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch as t

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from control_tasks import make_control_labels, run_control_task  # noqa: E402
from decodability import (benjamini_hochberg, epsilon_linear_decodability, fit_and_score,  # noqa: E402
                          gap_inference, holm, make_split, nl_c, nl_mean,
                          three_way_split_indices)
from mdl_probing import mdl_compare, online_codelength  # noqa: E402
from planted_structure import planted_labels, sensitivity_specificity  # noqa: E402
from positive_controls import circle_projection_for_split, cyclic_order_score  # noqa: E402
from probe_adapters import (SklearnLRProbe, default_linear_family, make_fit_fn,  # noqa: E402
                            mlp_sweep)

SEEDS = (0, 1)
DIMS = (16, 64)


def anisotropic_gaussian(n=1200, d=48, seed=0):
    rng = np.random.RandomState(seed)
    scales = np.exp(-np.arange(d) / 8.0) * 5 + 0.3
    return (rng.randn(n, d) * scales).astype(np.float32)


def linear_data(n=1200, d=48, seed=0):
    X = anisotropic_gaussian(n, d, seed)
    w = np.random.RandomState(seed + 1).randn(d)
    return X, (X @ w > 0).astype(int)


def xor_data(n=1200, d=48, seed=0):
    X = anisotropic_gaussian(n, d, seed)
    return X, ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)


@pytest.fixture(scope="module")
def families():
    return default_linear_family(), mlp_sweep(DIMS)


# --------------------------------------------------------------------------
# ε-linear decodability
# --------------------------------------------------------------------------

def test_linear_feature_is_eps_linearly_decodable(families):
    lin, mlp = families
    X, y = linear_data()
    res = epsilon_linear_decodability(make_split(X, y), lin, mlp, SEEDS, n_boot=2000)
    c = res["certified"]
    assert c["lcb"] < 0.02, c
    assert not c["epsilon_tests"]["0.02"]["reject_eps_linear"]


def test_xor_feature_is_not_linearly_decodable(families):
    lin, mlp = families
    X, y = xor_data()
    res = epsilon_linear_decodability(make_split(X, y), lin, mlp, SEEDS, n_boot=2000)
    c = res["certified"]
    assert c["lcb"] > 0.15, c
    assert c["epsilon_tests"]["0.05"]["reject_eps_linear"]
    assert c["mcnemar"]["p_value"] < 1e-3
    assert res["sweep_vs_reference"]["NL_C"] > 0.15


def test_tuned_linear_baseline_removes_bias_confound(families):
    """Separable data whose boundary does not pass through the mean: the paper's
    bias-free LRProbe is handicapped, the tuned LR with intercept is not."""
    lin, mlp = families
    X = anisotropic_gaussian(1500, 32, 3)
    s = X @ np.random.RandomState(4).randn(32)
    y = (s > np.quantile(s, 0.75)).astype(int)        # imbalanced threshold
    X = X - X.mean(axis=0)
    res = epsilon_linear_decodability(make_split(X, y), lin, mlp, SEEDS, n_boot=2000)
    acc = res["accuracies"]
    assert acc["SklearnLRProbe"]["test_acc"] >= acc["LRProbe"]["test_acc"]
    assert res["linear_baseline_shortfall"] >= 0
    assert res["certified"]["lcb"] < 0.02


def test_gap_inference_and_selection_use_validation_only():
    rng = np.random.RandomState(0)
    a = (rng.rand(800) < 0.80).astype(float)
    b = (rng.rand(800) < 0.70).astype(float)
    g = gap_inference(a, b, n_boot=4000)
    assert g["ci_low"] < g["gap"] < g["ci_high"]
    assert g["lcb"] > 0
    assert g["epsilon_tests"]["0"]["reject_eps_linear"]


def test_nl_measures_match_paper_examples():
    c = 0.02
    layer_a, layer_b = [c] * 7, [0] * 6 + [7 * c]
    assert nl_mean(layer_a) == pytest.approx(nl_mean(layer_b))
    assert nl_c(layer_a)["NL_C"] == pytest.approx(c)
    # Layer B: G = 7c, C = 1/7  ->  NL_C = c, but G and C separate A from B
    assert nl_c(layer_b)["NL_C"] == pytest.approx(c)
    assert nl_c(layer_b)["G"] == pytest.approx(7 * c) and nl_c(layer_a)["C"] == pytest.approx(1.0)
    assert nl_c([-0.01, -0.02])["NL_C"] == 0.0


def test_multiple_testing():
    p = [0.01, 0.04, 0.03, 0.5]
    bh = benjamini_hochberg(p, 0.05)
    assert np.allclose(bh["p_adjusted"], [0.04, 0.0533333, 0.0533333, 0.5], atol=1e-6)
    hm = holm(p, 0.05)
    assert np.allclose(hm["p_adjusted"], [0.04, 0.09, 0.09, 0.5], atol=1e-9)


def test_group_split_keeps_groups_disjoint():
    y = np.tile([0, 1], 300)
    groups = np.repeat(np.arange(60), 10)
    tr, va, te = three_way_split_indices(y, seed=1, groups=groups)
    assert not (set(groups[tr]) & set(groups[te]))
    assert not (set(groups[va]) & set(groups[te]))
    assert len(tr) + len(va) + len(te) == len(y)


# --------------------------------------------------------------------------
# Control tasks (Hewitt & Liang)
# --------------------------------------------------------------------------

def test_control_labels_are_type_consistent_and_balanced():
    texts = [f"statement number {i % 40} ends with word{i % 40}" for i in range(400)]
    ctrl, info = make_control_labels(texts, np.tile([0, 1], 200), "last_word", seed=3)
    by_type = pd.DataFrame({"t": [s.split()[-1] for s in texts], "c": ctrl}).groupby("t")["c"].nunique()
    assert (by_type == 1).all()
    assert info["n_types"] == 40
    assert abs(info["control_positive_rate"] - 0.5) < 0.05


def test_selectivity_penalises_memorisation(families):
    """Activations encode the word type (random cluster per type) and a linear
    task direction. The MLP's control-task advantage must be subtracted."""
    lin, mlp = families
    rng = np.random.RandomState(0)
    n_types, d = 60, 32
    centers = rng.randn(n_types, d) * 2
    types = rng.randint(0, n_types, 1500)
    X = (centers[types] + rng.randn(1500, d) * 0.5).astype(np.float32)
    y = (X @ rng.randn(d) > 0).astype(int)
    texts = np.array([f"some text word{k}" for k in types])
    from decodability import three_way_split_indices as tws, Split
    tr, va, te = tws(y, seed=0)
    split = Split(X[tr], y[tr], X[va], y[va], X[te], y[te])
    fits = {**lin, **mlp}
    scores = fit_and_score(fits, split, SEEDS)
    rep = run_control_task(split, texts[tr], texts[va], texts[te], fits, "SklearnLRProbe",
                           list(mlp), scores, SEEDS)
    for name, v in rep["per_capacity"].items():
        assert v["selectivity_adjusted_gain"] == pytest.approx(v["task_gain"] - v["control_gain"])
    # type memorisation is possible here, so control accuracy is far above chance
    assert rep["per_probe"]["MLP_64"]["control_test_acc"] > 0.7


# --------------------------------------------------------------------------
# MDL (Voita & Titov)
# --------------------------------------------------------------------------

def test_mdl_online_code_properties():
    X, y = linear_data(800, 24)
    res = online_codelength(X, y, make_fit_fn(SklearnLRProbe))
    assert res["online_codelength"] < res["uniform_codelength"]
    assert res["compression"] > 2
    assert res["blocks"][-1]["t_end"] == len(y)


def test_mdl_prefers_mlp_on_xor_and_lr_on_linear(families):
    lin, mlp = families
    fits = {"SklearnLRProbe": lin["SklearnLRProbe"], "MLP_64": mlp["MLP_64"]}
    X, y = xor_data(1000, 24)
    r = mdl_compare(X, y, fits, "SklearnLRProbe", order_seeds=(0, 1))
    assert r["gain_over_linear"]["MLP_64"]["mdl_gain_bits"] > 100
    X, y = linear_data(1000, 24)
    r = mdl_compare(X, y, fits, "SklearnLRProbe", order_seeds=(0, 1))
    assert r["gain_over_linear"]["MLP_64"]["mdl_gain_bits"] < 20


# --------------------------------------------------------------------------
# Planted structure
# --------------------------------------------------------------------------

def test_planted_structure_sensitivity_and_specificity(families):
    lin, mlp = families
    X = anisotropic_gaussian(1500, 48, 7)
    recs = []
    for kind in ("linear", "xor", "band", "radial"):
        y, meta = planted_labels(X, kind, seed=1)
        assert abs(y.mean() - 0.5) < 0.05
        res = epsilon_linear_decodability(make_split(X, y), lin, mlp, SEEDS, n_boot=2000)
        recs.append({"expected_nonlinear": meta["expected_nonlinear"], "lcb": res["certified"]["lcb"]})
    ss = sensitivity_specificity(recs, epsilon=0.02)
    assert ss["sensitivity"] == 1.0 and ss["specificity"] == 1.0, recs


def test_planted_xor_dose_response(families):
    lin, mlp = families
    X = anisotropic_gaussian(1500, 48, 8)
    gaps = []
    for q in (0.5, 0.85, 0.97):
        y, _ = planted_labels(X, "xor", seed=2, xor_quantile=q)
        gaps.append(epsilon_linear_decodability(make_split(X, y), lin, mlp, SEEDS,
                                                n_boot=1000)["certified"]["gap"])
    assert gaps[0] > gaps[1] > gaps[2], gaps


# --------------------------------------------------------------------------
# Circular positive control
# --------------------------------------------------------------------------

def circular_months(d=64, per=60, identity_scale=0.0, seed=0):
    """Months on a circle in dims (0, 1) + optional month-specific offsets in other dims."""
    rng = np.random.RandomState(seed)
    offsets = rng.randn(12, d) * identity_scale
    offsets[:, :2] = 0
    X, g = [], []
    for m in range(12):
        ang = 2 * np.pi * m / 12
        base = np.zeros(d); base[0], base[1] = 3 * np.cos(ang), 3 * np.sin(ang)
        X.append(base + offsets[m] + rng.randn(per, d) * 0.3); g += [m] * per
    X, g = np.vstack(X).astype(np.float32), np.array(g)
    return X, g, (g % 2 == 0).astype(int), (g < 6).astype(int)


def test_circle_positive_control_in_subspace(families):
    lin, mlp = families
    X, g, y_alt, y_half = circular_months(identity_scale=1.0)
    for y, expect_gap in ((y_alt, True), (y_half, False)):
        from decodability import three_way_split_indices as tws, Split
        tr, va, te = tws(y, seed=0)
        split = Split(X[tr], y[tr], X[va], y[va], X[te], y[te])
        proj, info = circle_projection_for_split(split, g[tr])
        assert info["cyclic_order_score"] == 1.0
        lcb = epsilon_linear_decodability(proj, lin, mlp, SEEDS, n_boot=1000)["certified"]["lcb"]
        assert (lcb > 0.1) if expect_gap else (lcb < 0.02), (expect_gap, lcb)
        # in the full space the 12 identity clusters make every labelling linear
        if expect_gap:
            full = epsilon_linear_decodability(split, lin, mlp, SEEDS, n_boot=1000)["certified"]["lcb"]
            assert full < 0.02, full


def test_cyclic_order_score_random_is_low():
    rng = np.random.RandomState(0)
    scores = [cyclic_order_score(rng.randn(12, 2), np.arange(12))["cyclic_order_score"] for _ in range(50)]
    assert np.mean(scores) < 0.4


# --------------------------------------------------------------------------
# End-to-end CLI on a fake activation directory
# --------------------------------------------------------------------------

def _write_fake_acts(root, model, dataset, X_by_layer):
    for layer, X in X_by_layer.items():
        d = os.path.join(root, model, dataset)
        os.makedirs(d, exist_ok=True)
        for i in range(0, len(X), 25):
            t.save(t.from_numpy(X[i:i + 25]), os.path.join(d, f"layer_{layer}_{i}.pt"))


def test_cli_end_to_end(tmp_path):
    """Notebook design: two medleys, each evaluated on both datasets (one in-distribution,
    one transfer), label column 'is_toxic' picked up automatically."""
    acts, dsd = tmp_path / "acts", tmp_path / "datasets"
    dsd.mkdir()
    for k, name in enumerate(("toyA", "toyB")):
        X, y = linear_data(600, 24, 0)              # same feature direction in both datasets
        X = X + np.random.RandomState(k).randn(600, 24).astype(np.float32) * 0.1
        _write_fake_acts(str(acts), "toy", name, {0: X, 1: X * 0.5})
        pd.DataFrame({"statement": [f"text {i} w{i % 30}" for i in range(600)], "is_toxic": y}).to_csv(
            dsd / f"{name}.csv", index=False)
    out = tmp_path / "res.jsonl"
    cmd = [sys.executable, os.path.join(ROOT, "run_linearity_suite.py"), "features", "--model", "toy",
           "--layers", "-1", "--group", "toy", "--medleys", "toyA", "toyB", "--acts_dir", str(acts),
           "--datasets_dir", str(dsd), "--hidden_dims", "16", "64", "--seeds", "0",
           "--tests", "decodability", "controls", "mdl", "--mdl_hidden_dims", "16",
           "--n_boot", "300", "--out", str(out)]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["layer"] for r in recs] == [0, 1]
    rec = recs[0]
    assert set(rec["analysis"]["pairs"]) == {"toyA->toyA", "toyA->toyB", "toyB->toyA", "toyB->toyB"}
    assert rec["analysis"]["pairs"]["toyA->toyB"]["eval_key"] == "toyB:full"
    assert rec["analysis"]["pairs"]["toyA->toyA"]["eval_key"] == "toyA:test"
    assert rec["label_columns"] == {"toyA": "is_toxic", "toyB": "is_toxic"}
    assert rec["n"]["toyA"]["test_in_distribution"] == 600 - int(0.85 * 600)
    assert set(rec["controls"]) == {"toyA", "toyB"} and set(rec["mdl"]) == {"toyA", "toyB"}
    assert rec["analysis"]["pooled"]["certified"]["lcb"] < 0.05

    pout = tmp_path / "planted.jsonl"
    cmd = [sys.executable, os.path.join(ROOT, "run_linearity_suite.py"), "planted", "--model", "toy",
           "--layers", "0", "--dataset", "toyA", "--acts_dir", str(acts), "--hidden_dims", "16", "64",
           "--seeds", "0", "--kinds", "linear", "xor", "--n_boot", "300", "--out", str(pout)]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert len(pout.read_text().splitlines()) == 2

    sout = tmp_path / "summary.csv"
    res = subprocess.run([sys.executable, os.path.join(ROOT, "run_linearity_suite.py"), "summarize",
                          "--inputs", str(out), str(pout), "--out", str(sout)],
                         cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    df = pd.read_csv(sout)
    assert len(df) == 2
    assert {"pooled_lcb", "p_boot_eps0_bh", "NL_mean_paper", "NL_mean_tuned",
            "linear_baseline_shortfall", "selectivity_adjusted_gain"} <= set(df.columns)
    assert len(pd.read_csv(str(sout).replace(".csv", "_pairs.csv"))) == 8


# --------------------------------------------------------------------------
# Faithfulness to the notebook / DataManager / probe internals
# --------------------------------------------------------------------------

def test_split_reproduces_datamanager_and_probe_es_split():
    from decodability import datamanager_split_mask, paper_split
    from probe_adapters import es_holdout_indices
    from probes_with_dynamic_hidden import _split
    n = 1003
    # DataManager.add_dataset(split=0.85, seed=42)
    t.manual_seed(42)
    expected = (t.randperm(n) < int(0.85 * n)).numpy()
    assert np.array_equal(datamanager_split_mask(n, 0.85, 42), expected)
    # the probes' internal early-stopping split
    y = (np.random.RandomState(0).rand(n) < 0.4).astype(int)
    acts = t.arange(n, dtype=t.float32).unsqueeze(1)
    _, _, val_acts, _ = _split(acts, t.tensor(y, dtype=t.float32), 0.20, 42)
    _, hold = es_holdout_indices(y, 0.20, 42)
    assert np.array_equal(np.sort(val_acts.squeeze(1).numpy().astype(int)), hold)
    # paper_split: val is the held-out subset of train, test is the DataManager test set
    X = np.arange(n, dtype=np.float32)[:, None]
    sp = paper_split(X, y)
    assert np.array_equal(sp.X_test[:, 0].astype(int), np.where(~expected)[0])
    assert np.array_equal(sp.X_val, sp.X_train[sp.val_idx])


def test_medley_analysis_matches_notebook_nl_mean():
    """Pooled sweep_vs_reference = notebook compute_scores: mean acc per probe over all
    (medley, eval) pairs, minus mean LRProbe acc."""
    from decodability import medley_analysis
    rng = np.random.RandomState(0)
    names = ["LRProbe", "SklearnLRProbe", "MLP_8", "MLP_16"]
    scores_by_medley, keys = {}, {}
    accs = {}
    for med in ("A", "B"):
        sc = {}
        for n in names:
            tests = {}
            for ev in ("A", "B"):
                c = (rng.rand(200) < rng.uniform(0.6, 0.9)).astype(float)
                tests[ev] = {"acc": c.mean(), "acc_per_seed": [c.mean()], "correct": c}
                accs[(med, ev, n)] = c.mean()
            sc[n] = {"val_acc": rng.rand(), "train_acc": 1.0, "tests": tests}
        scores_by_medley[med] = sc
        keys[med] = {"A": "A:test" if med == "A" else "A:full", "B": "B:test" if med == "B" else "B:full"}
    res = medley_analysis(scores_by_medley, keys, ["LRProbe", "SklearnLRProbe"], ["MLP_8", "MLP_16"],
                          n_boot=200)
    lr = np.mean([accs[(m, e, "LRProbe")] for m in "AB" for e in "AB"])
    g = [np.mean([accs[(m, e, h)] for m in "AB" for e in "AB"]) - lr for h in ("MLP_8", "MLP_16")]
    assert res["pooled"]["sweep_vs_reference"]["NL_mean"] == pytest.approx(np.mean(g))
    assert res["pooled"]["n_pairs"] == 4
