"""
run_linearity_suite.py — Command-line runner for the linearity analyses.

The `features` command follows generalization_final.ipynb exactly:

* one probe set per TRAINING MEDLEY (a dataset, or several joined with '+'),
* train/test split per dataset as in utils.DataManager
  (t.manual_seed(42); t.randperm(n) < int(0.85 n)), so the test sets are the
  paper's test sets,
* the probes' own stratified 80/20 early-stopping split of the training part
  (val_seed 42) doubles as the validation set on which the best linear and the
  best MLP probe are selected; no probe ever fits on it,
* every probe is evaluated on every EVALUATION DATASET: the 15 % test part if
  the dataset is in the medley, the full dataset otherwise,
* feature-group results average accuracies over all (medley, eval) pairs,
  which reproduces the notebook's NL_mean / NL_C when measured against
  LRProbe (`sweep_vs_reference`).

New on top of the notebook: several seeds, the tuned convex linear baseline,
certified gaps per pair and pooled, Hewitt & Liang control tasks, MDL.

Sub-commands
------------
features   ε-linear decodability (+ optional control tasks and MDL) for one
           feature group at every requested layer.
planted    Ground-truth validation on real activations with planted labels.
summarize  JSONL -> CSV tables (pooled per layer, and per pair), with
           BH correction across layers.

Activations are read from the layout written by generate_acts.py:
    <acts_dir>/<model>/[noperiod/]<dataset>/layer_<L>_<idx>.pt

Examples
--------
# general toxicity, as in the paper (two medleys, both evaluated on both datasets)
python run_linearity_suite.py features --model Qwen3-4B --layers -1 \
    --group general --medleys hatecheck_balanced textdetox_en_balanced \
    --tests decodability controls mdl --acts_dir data/acts \
    --out results/lin_qwen3-4b_general.jsonl

# truthfulness control (Marks & Tegmark datasets use the column 'label';
# --label_column auto picks 'is_toxic' if present, else 'label')
python run_linearity_suite.py features --model Qwen3-4B --layers -1 --group truth \
    --medleys cities neg_cities sp_en_trans neg_sp_en_trans larger_than smaller_than \
              companies_true_false --out results/lin_qwen3-4b_truth.jsonl

# negative controls
python run_linearity_suite.py features --model Qwen3-4B --layers -1 --group sentiment \
    --medleys sentiment_toy --out results/neg_controls.jsonl

# positive control: months, unseen templates in test, circle plane
python run_linearity_suite.py features --model Qwen3-4B --layers -1 --group months \
    --medleys months --label_column label_alternating --split_mode grouped \
    --group_split_column template_id --subspace circle \
    --mlp_lr 1e-3 --mlp_max_epochs 300 --out results/pos_controls.jsonl

# planted-structure validation on the activations of a real dataset
python run_linearity_suite.py planted --model Qwen3-4B --layers 0 9 18 27 35 \
    --dataset hatecheck_balanced --xor_quantiles 0.5 0.7 0.85 0.95 --out results/planted.jsonl

python run_linearity_suite.py summarize --inputs results/*.jsonl --out results/summary.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
from typing import List

import numpy as np
import pandas as pd
import torch as t

from control_tasks import run_control_task
from decodability import (Split, benjamini_hochberg, datamanager_split_mask,
                          epsilon_linear_decodability, fit_and_score, medley_analysis,
                          paper_split, three_way_split_indices)
from mdl_probing import mdl_compare
from planted_structure import planted_suite, sensitivity_specificity
from positive_controls import circular_subspace
from probe_adapters import default_linear_family, es_holdout_indices, mlp_sweep

ROOT = os.path.dirname(os.path.abspath(__file__))
ACTS_BATCH_SIZE = 25


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def act_dir(acts_dir, model, dataset, noperiod=False):
    d = os.path.join(acts_dir, model)
    if noperiod:
        d = os.path.join(d, "noperiod")
    return os.path.join(d, dataset)


def available_layers(acts_dir, model, dataset, noperiod=False) -> List[int]:
    files = glob.glob(os.path.join(act_dir(acts_dir, model, dataset, noperiod), "layer_*_0.pt"))
    layers = sorted({int(re.match(r"layer_(\d+)_0\.pt", os.path.basename(f)).group(1)) for f in files})
    if not layers:
        raise FileNotFoundError(f"No activations for {model}/{dataset} in {acts_dir}")
    return layers


def load_acts(acts_dir, model, dataset, layer, noperiod=False, center=True) -> np.ndarray:
    """Same file layout and per-dataset centring as utils.collect_acts (no hard-coded path)."""
    d = act_dir(acts_dir, model, dataset, noperiod)
    n_files = len(glob.glob(os.path.join(d, f"layer_{layer}_*.pt")))
    if n_files == 0:
        raise FileNotFoundError(f"No activations for layer {layer} in {d}")
    acts = [t.load(os.path.join(d, f"layer_{layer}_{i}.pt"), map_location="cpu")
            for i in range(0, ACTS_BATCH_SIZE * n_files, ACTS_BATCH_SIZE)]
    X = t.cat(acts, dim=0).float().numpy()
    if center:
        X = X - X.mean(axis=0, keepdims=True)
    return X


def label_column_for(df: pd.DataFrame, requested: str) -> str:
    if requested != "auto":
        return requested
    return "is_toxic" if "is_toxic" in df.columns else "label"


class DatasetCache:
    """Activations, labels, statements and extra columns of every dataset at one layer."""

    def __init__(self, args, layer):
        self.args, self.layer, self._d = args, layer, {}

    def get(self, ds) -> dict:
        if ds not in self._d:
            a = self.args
            X = load_acts(a.acts_dir, a.model, ds, self.layer, a.noperiod, not a.no_center)
            df = pd.read_csv(os.path.join(a.datasets_dir, f"{ds}.csv"))
            if len(df) != len(X):
                raise ValueError(f"{ds}: {len(df)} rows in csv but {len(X)} activations")
            col = label_column_for(df, a.label_column)
            self._d[ds] = {
                "X": X.astype(np.float32), "y": df[col].astype(int).values,
                "text": df["statement"].astype(str).values, "label_column": col,
                "circle": df[a.circle_group_column].values if a.circle_group_column in df else None,
                "groups": df[a.group_split_column].values if a.group_split_column else None,
            }
        return self._d[ds]


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def build_medley(args, cache: DatasetCache, medley: List[str], eval_datasets: List[str]) -> dict:
    """
    Returns dict with the Split (train = medley train parts, test = medley test
    parts), the evaluation sets {eval_ds: (X, y)}, their example-set keys and
    the statements / circle positions needed by controls and the circle subspace.
    """
    Xtr, ytr, ttr, ctr, Xte, yte, tte = [], [], [], [], [], [], []
    evals, keys = {}, {}
    sep_val = None

    if args.split_mode == "paper":
        for ds in medley:
            d = cache.get(ds)
            m = datamanager_split_mask(len(d["y"]), args.train_fraction, args.split_seed)
            Xtr.append(d["X"][m]); ytr.append(d["y"][m]); ttr.append(d["text"][m])
            ctr.append(d["circle"][m] if d["circle"] is not None else np.zeros(m.sum()))
            Xte.append(d["X"][~m]); yte.append(d["y"][~m]); tte.append(d["text"][~m])
            if ds in eval_datasets:
                evals[ds], keys[ds] = (d["X"][~m], d["y"][~m]), f"{ds}:test"
        for ev in eval_datasets:
            if ev not in medley:
                d = cache.get(ev)
                evals[ev], keys[ev] = (d["X"], d["y"]), f"{ev}:full"
    else:  # grouped: 70/15/15 with whole groups per split (unseen contexts in test)
        if len(medley) != 1:
            raise ValueError("--split_mode grouped supports single-dataset medleys only")
        ds = medley[0]
        d = cache.get(ds)
        tr, va, te = three_way_split_indices(d["y"], (0.70, 0.15, 0.15), args.split_seed, d["groups"])
        circ = d["circle"] if d["circle"] is not None else np.zeros(len(d["y"]))
        Xtr, ytr, ttr, ctr = [d["X"][tr]], [d["y"][tr]], [d["text"][tr]], [circ[tr]]
        Xte, yte, tte = [d["X"][te]], [d["y"][te]], [d["text"][te]]
        sep_val = (d["X"][va], d["y"][va], d["text"][va])
        evals[ds], keys[ds] = (d["X"][te], d["y"][te]), f"{ds}:grouptest"

    X_train, y_train = np.concatenate(Xtr), np.concatenate(ytr)
    X_test, y_test = np.concatenate(Xte), np.concatenate(yte)
    if sep_val is None:
        _, va_idx = es_holdout_indices(y_train)
        split = Split(X_train, y_train, X_train[va_idx], y_train[va_idx], X_test, y_test, va_idx)
        texts_val = None
    else:
        split = Split(X_train, y_train, sep_val[0], sep_val[1], X_test, y_test)
        texts_val = sep_val[2]
    return {"split": split, "evals": evals, "keys": keys, "texts_train": np.concatenate(ttr),
            "texts_val": texts_val, "texts_test": np.concatenate(tte),
            "circle_train": np.concatenate(ctr)}


def project_medley(med: dict, args) -> dict:
    """Project train / val / test / evaluation sets onto the circle plane."""
    split = med["split"]
    fit_mask = np.ones(len(split.y_train), dtype=bool)
    if split.val_idx is not None:
        fit_mask[split.val_idx] = False
    P, mu, info = circular_subspace(split.X_train[fit_mask], med["circle_train"][fit_mask],
                                    k=args.circle_dims, method=args.circle_method)
    med["split"] = split.project(P, mu)
    med["evals"] = {k: ((X - mu) @ P, y) for k, (X, y) in med["evals"].items()}
    med["subspace_info"] = info
    return med


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _strip_arrays(obj):
    """Drop per-example arrays before writing JSON (keeps files small)."""
    if isinstance(obj, dict):
        return {k: _strip_arrays(v) for k, v in obj.items() if k not in ("correct", "test_correct")}
    if isinstance(obj, list):
        return [_strip_arrays(v) for v in obj]
    return obj


def append_jsonl(path, record):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(_strip_arrays(record), default=_jsonable) + "\n")


def _mlp_kwargs(args) -> dict:
    kw = {}
    if args.mlp_lr is not None:
        kw["lr"] = args.mlp_lr
    if args.mlp_max_epochs is not None:
        kw["max_epochs"] = args.mlp_max_epochs
    return kw


def _layers(args, dataset):
    if args.layers == [-1]:
        return available_layers(args.acts_dir, args.model, dataset, args.noperiod)
    return args.layers


# ---------------------------------------------------------------------------
# Sub-command: features
# ---------------------------------------------------------------------------

def cmd_features(args):
    linear = default_linear_family(args.device, include_paper_lr=not args.no_paper_lr)
    mlps = mlp_sweep(args.hidden_dims, depth=args.depth, device=args.device, **_mlp_kwargs(args))
    fits = {**linear, **mlps}
    ref = None if args.no_paper_lr else "LRProbe"

    medleys = [m.split("+") for m in args.medleys]
    eval_datasets = args.eval_datasets or list(dict.fromkeys(ds for m in medleys for ds in m))
    first = medleys[0][0]
    n_layers = len(available_layers(args.acts_dir, args.model, first, args.noperiod))

    for layer in _layers(args, first):
        t0 = time.time()
        cache = DatasetCache(args, layer)
        scores_by_medley, keys_by_medley = {}, {}
        rec = {"model": args.model, "layer": int(layer), "n_layers": n_layers,
               "rel_depth": layer / max(n_layers - 1, 1), "group": args.group,
               "medleys": args.medleys, "eval_datasets": eval_datasets,
               "split_mode": args.split_mode, "subspace": args.subspace, "seeds": args.seeds,
               "controls": {}, "mdl": {}, "subspace_info": {}, "n": {}}

        for med_list, med_name in zip(medleys, args.medleys):
            med = build_medley(args, cache, med_list, eval_datasets)
            if args.subspace == "circle":
                med = project_medley(med, args)
                rec["subspace_info"][med_name] = med["subspace_info"]
            split = med["split"]
            rec["n"][med_name] = {"train_total": len(split.y_train), "val": len(split.y_val),
                                  "test_in_distribution": len(split.y_test)}
            scores = fit_and_score(fits, split, args.seeds, extra_tests=med["evals"])
            scores_by_medley[med_name] = scores
            keys_by_medley[med_name] = med["keys"]

            if "controls" in args.tests:
                best_lin = max(linear, key=lambda n: scores[n]["val_acc"])
                rec["controls"][med_name] = run_control_task(
                    split, med["texts_train"], med["texts_val"], med["texts_test"], fits,
                    linear_name=best_lin, nonlinear_names=list(mlps), task_scores=scores,
                    seeds=args.seeds, type_fn=args.control_type, label_seed=args.split_seed)

            if "mdl" in args.tests:
                mdl_fits = {args.mdl_linear: linear[args.mdl_linear]}
                for hd in args.mdl_hidden_dims:
                    name = f"MLP_{hd}"
                    mdl_fits[name] = mlps.get(name) or mlp_sweep([hd], args.depth, args.device,
                                                                   **_mlp_kwargs(args))[name]
                # MDL codes the training pool only; the test sets stay untouched
                pool_X, pool_y = split.X_train, split.y_train
                if split.val_idx is None:
                    pool_X = np.concatenate([split.X_train, split.X_val])
                    pool_y = np.concatenate([split.y_train, split.y_val])
                rec["mdl"][med_name] = mdl_compare(pool_X, pool_y, mdl_fits, args.mdl_linear,
                                                   order_seeds=args.seeds)

        rec["label_columns"] = {ds: cache.get(ds)["label_column"] for ds in cache._d}
        rec["analysis"] = medley_analysis(scores_by_medley, keys_by_medley, list(linear), list(mlps),
                                          ref, args.epsilons, args.alpha, args.n_boot)
        rec["runtime_s"] = time.time() - t0
        append_jsonl(args.out, rec)

        p = rec["analysis"]["pooled"]
        ref_sw = p.get("sweep_vs_reference", p["sweep_vs_best_linear"])
        print(f"[{args.model} L{layer:02d} {args.group}] pooled gap={p['certified']['gap']*100:+.2f}pp "
              f"LCB={p['certified']['lcb']*100:+.2f}pp | NL_mean ref={ref_sw['NL_mean']*100:+.2f} "
              f"tuned={p['sweep_vs_best_linear']['NL_mean']*100:+.2f} | "
              f"LR shortfall={p.get('linear_baseline_shortfall', float('nan'))*100:+.2f}pp "
              f"({rec['runtime_s']:.0f}s)")


# ---------------------------------------------------------------------------
# Sub-command: planted
# ---------------------------------------------------------------------------

def cmd_planted(args):
    linear = default_linear_family(args.device, include_paper_lr=not args.no_paper_lr)
    mlps = mlp_sweep(args.hidden_dims, depth=args.depth, device=args.device, **_mlp_kwargs(args))
    ref = None if args.no_paper_lr else "LRProbe"
    n_layers = len(available_layers(args.acts_dir, args.model, args.dataset, args.noperiod))
    records = []
    for layer in _layers(args, args.dataset):
        X = load_acts(args.acts_dir, args.model, args.dataset, layer, args.noperiod, not args.no_center)
        if args.max_examples and len(X) > args.max_examples:
            X = X[np.random.RandomState(0).choice(len(X), args.max_examples, replace=False)]
        for y, meta in planted_suite(X, args.kinds, seeds=args.task_seeds,
                                     xor_quantiles=args.xor_quantiles, label_noise=args.label_noise):
            split = paper_split(X, y, args.train_fraction, args.split_seed)
            dec = epsilon_linear_decodability(split, linear, mlps, args.seeds, reference_linear=ref,
                                              epsilons=args.epsilons, alpha=args.alpha,
                                              n_boot=args.n_boot)
            rec = {"model": args.model, "layer": int(layer), "n_layers": n_layers,
                   "rel_depth": layer / max(n_layers - 1, 1), "activation_source": args.dataset,
                   "planted": meta, "decodability": dec,
                   "expected_nonlinear": meta["expected_nonlinear"],
                   "lcb": dec["certified"]["lcb"]}
            records.append(rec)
            append_jsonl(args.out, rec)
            print(f"[L{layer:02d}] {meta['kind']:7s} q={meta['xor_quantile']:.2f} "
                  f"gap={dec['certified']['gap']*100:+6.2f}pp LCB={dec['certified']['lcb']*100:+6.2f}pp "
                  f"LR shortfall={dec.get('linear_baseline_shortfall', float('nan'))*100:+.2f}pp")
    for eps in args.epsilons:
        print(f"eps={eps:g}:", sensitivity_specificity(records, eps))


# ---------------------------------------------------------------------------
# Sub-command: summarize
# ---------------------------------------------------------------------------

def cmd_summarize(args):
    rows, pair_rows = [], []
    for path in args.inputs:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if "analysis" not in r:
                    continue  # planted records etc.
                p = r["analysis"]["pooled"]
                c = p["certified"]
                row = {"model": r["model"], "layer": r["layer"], "rel_depth": r["rel_depth"],
                       "group": r["group"], "subspace": r["subspace"], "split_mode": r["split_mode"],
                       "n_pairs": p["n_pairs"], "pooled_gap": c["gap"], "pooled_lcb": c["lcb"],
                       "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                       "p_boot_eps0": c["epsilon_tests"]["0"]["p_value"],
                       "p_wilcoxon_pairs": p["wilcoxon_pairs"]["p_value"],
                       "NL_mean_tuned": p["sweep_vs_best_linear"]["NL_mean"],
                       "NL_C_tuned": p["sweep_vs_best_linear"]["NL_C"],
                       "G_tuned": p["sweep_vs_best_linear"]["G"],
                       "C_tuned": p["sweep_vs_best_linear"]["C"]}
                for eps, test in c["epsilon_tests"].items():
                    row[f"reject_eps{eps}"] = test["reject_eps_linear"]
                if "sweep_vs_reference" in p:
                    s = p["sweep_vs_reference"]
                    row.update({"NL_mean_paper": s["NL_mean"], "NL_C_paper": s["NL_C"],
                                "G_paper": s["G"], "C_paper": s["C"],
                                "linear_baseline_shortfall": p["linear_baseline_shortfall"]})
                if r.get("controls"):
                    vals = [v["mean_selectivity_adjusted_gain"] for v in r["controls"].values()]
                    row["selectivity_adjusted_gain"] = float(np.mean(vals))
                if r.get("mdl"):
                    names = next(iter(r["mdl"].values()))["gain_over_linear"].keys()
                    for n in names:
                        row[f"mdl_gain_rel_{n}"] = float(np.mean(
                            [m["gain_over_linear"][n]["mdl_gain_relative"] for m in r["mdl"].values()]))
                        row[f"mdl_positive_all_orders_{n}"] = all(
                            m["gain_over_linear"][n]["positive_in_all_orders"] for m in r["mdl"].values())
                if r.get("subspace_info"):
                    row["cyclic_order_score"] = float(np.mean(
                        [i["cyclic_order_score"] for i in r["subspace_info"].values()]))
                rows.append(row)
                for name, pr in r["analysis"]["pairs"].items():
                    pc = pr["certified"]
                    pair_rows.append({"model": r["model"], "layer": r["layer"], "rel_depth": r["rel_depth"],
                                      "group": r["group"], "subspace": r["subspace"],
                                      "medley": pr["medley"], "eval": pr["eval"],
                                      "in_distribution": pr["eval_key"].endswith(":test"),
                                      "gap": pc["gap"], "lcb": pc["lcb"],
                                      "p_mcnemar": pc["mcnemar"]["p_value"],
                                      "NL_mean_tuned": pr["sweep_vs_best_linear"]["NL_mean"],
                                      "NL_mean_paper": pr.get("sweep_vs_reference", {}).get("NL_mean")})

    df = pd.DataFrame(rows).sort_values(["model", "group", "subspace", "layer"])
    for col in ("p_boot_eps0", "p_wilcoxon_pairs"):
        df[f"{col}_bh"] = np.nan
    for _, idx in df.groupby(["model", "group", "subspace"]).groups.items():
        for col in ("p_boot_eps0", "p_wilcoxon_pairs"):
            df.loc[idx, f"{col}_bh"] = benjamini_hochberg(df.loc[idx, col].values, q=args.q)["p_adjusted"]
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} layer rows -> {args.out}")

    pdf = pd.DataFrame(pair_rows)
    if len(pdf):
        pdf["p_mcnemar_bh"] = np.nan
        for _, idx in pdf.groupby(["model", "group", "subspace", "medley", "eval"]).groups.items():
            pdf.loc[idx, "p_mcnemar_bh"] = benjamini_hochberg(pdf.loc[idx, "p_mcnemar"].values,
                                                              q=args.q)["p_adjusted"]
        ppath = os.path.splitext(args.out)[0] + "_pairs.csv"
        pdf.to_csv(ppath, index=False)
        print(f"wrote {len(pdf)} pair rows -> {ppath}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _common(p):
    p.add_argument("--model", required=True)
    p.add_argument("--layers", nargs="+", type=int, default=[-1], help="-1 = all layers")
    p.add_argument("--acts_dir", default=os.path.join(ROOT, "data", "acts"))
    p.add_argument("--datasets_dir", default=os.path.join(ROOT, "datasets"))
    p.add_argument("--noperiod", action="store_true")
    p.add_argument("--no_center", action="store_true")
    p.add_argument("--hidden_dims", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256, 512])
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--mlp_lr", type=float, default=None, help="override paper MLP lr (1e-4)")
    p.add_argument("--mlp_max_epochs", type=int, default=None, help="override paper MLP max epochs (75)")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--split_seed", type=int, default=42, help="DataManager seed (paper: 42)")
    p.add_argument("--train_fraction", type=float, default=0.85, help="DataManager split (paper: 0.85)")
    p.add_argument("--epsilons", nargs="+", type=float, default=[0.0, 0.01, 0.02, 0.05])
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--n_boot", type=int, default=5000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--no_paper_lr", action="store_true",
                   help="drop the paper's LRProbe (then NL_* are only computed vs. the tuned LR)")
    p.add_argument("--out", required=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("features")
    _common(f)
    f.add_argument("--group", required=True, help="name of the feature group, e.g. general")
    f.add_argument("--medleys", nargs="+", required=True,
                   help="training medleys; join datasets with '+' to pool them")
    f.add_argument("--eval_datasets", nargs="+", default=None,
                   help="default: every dataset that appears in a medley")
    f.add_argument("--label_column", default="auto", help="'auto': is_toxic if present, else label")
    f.add_argument("--split_mode", default="paper", choices=["paper", "grouped"])
    f.add_argument("--group_split_column", default=None,
                   help="grouped mode: e.g. template_id (unseen contexts in test)")
    f.add_argument("--tests", nargs="+", default=["decodability"],
                   choices=["decodability", "controls", "mdl"])
    f.add_argument("--control_type", default="last_word", choices=["last_word", "first_word", "statement"])
    f.add_argument("--mdl_linear", default="SklearnLRProbe")
    f.add_argument("--mdl_hidden_dims", nargs="+", type=int, default=[16, 128, 512])
    f.add_argument("--subspace", default="none", choices=["none", "circle"])
    f.add_argument("--circle_group_column", default="group")
    f.add_argument("--circle_dims", type=int, default=2)
    f.add_argument("--circle_method", default="regression", choices=["regression", "centroid_pca"])
    f.set_defaults(func=cmd_features)

    pl = sub.add_parser("planted")
    _common(pl)
    pl.add_argument("--dataset", required=True, help="dataset whose activations are relabelled")
    pl.add_argument("--kinds", nargs="+", default=["linear", "xor", "band", "radial"])
    pl.add_argument("--xor_quantiles", nargs="+", type=float, default=[0.5])
    pl.add_argument("--task_seeds", nargs="+", type=int, default=[0])
    pl.add_argument("--label_noise", type=float, default=0.0)
    pl.add_argument("--max_examples", type=int, default=4000)
    pl.set_defaults(func=cmd_planted)

    s = sub.add_parser("summarize")
    s.add_argument("--inputs", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--q", type=float, default=0.05)
    s.set_defaults(func=cmd_summarize)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
