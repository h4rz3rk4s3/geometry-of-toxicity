"""
check_probe_convergence.py — Audit the probes you have ALREADY trained.

Reads the results JSON written by generalization_final.ipynb (each record
carries `training_info` = stopped_epoch / best_epoch / best_val_acc /
converged) and answers two questions without retraining anything:

1. Does LRProbe stop early? Its from_data is full-batch, so one "epoch" is a
   single AdamW step, and early stopping (patience 20, min_steps 10) can end
   training after a few dozen steps. The MLP takes ~n/32 steps per epoch.
2. Do MLPs hit the epoch ceiling (converged == False, i.e. 75 epochs without
   early stopping firing)? Then they may be under-trained.

It also correlates LRProbe's best_epoch with the per-run MLP gain: if layers
where LR stopped earliest show the largest gains, part of the reported
non-linearity may be an LR optimisation effect. Confirm with
run_linearity_suite.py (column `linear_baseline_shortfall`).

Usage
  python check_probe_convergence.py --results all_toxicity_results/experimental_outputs/\
generalization_results_capacity_sweep_toxic_with_early_stopping.json [--medleys ...] [--out audit.csv]

python check_probe_convergence.py --results all_toxicity_results/experimental_outputs/\
generalization_results_capacity_sweep_toxic_with_early_stopping.json --medleys code-review-dataset-larger\
 gitter_ethereum-labeled hatecheck_balanced sp_en_trans textdetox_de_Balanced textdetox_en_balanced\
 textdetox_it_balanced textdetox_es_balanced textdetox_fr_balanced  --out qwen3_toxic_audit.csv 

"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

META = {"model", "probe", "hidden_dim", "depth", "layer", "noperiod", "oracle", "medley",
        "layer_group", "training_info"}


def load(path, medleys=None) -> pd.DataFrame:
    rows = []
    #print(path)
    for r in json.load(open(path)):
        if medleys and r.get("medley") not in medleys:
            #print(f"continue for: {medleys}")
            continue
        ti = r.get("training_info") or {}
        accs = [v for k, v in r.items() if k not in META and isinstance(v, float)]
        rows.append({"model": r["model"], "probe": r["probe"], "hidden_dim": int(r.get("hidden_dim", 0)),
                     "layer": r["layer"], "medley": r["medley"],
                     "stopped_epoch": ti.get("stopped_epoch"), "best_epoch": ti.get("best_epoch"),
                     "best_val_acc": ti.get("best_val_acc"), "converged": ti.get("converged"),
                     "mean_acc": float(np.mean(accs)) if accs else np.nan})
    #print(rows)
    df = pd.DataFrame(rows)
    #print(df.head())
    df["family"] = np.where(df["model"].str.lower().str.startswith("qwen3"), "Qwen3", "Llama-3")
    # same convention as the notebook: n_layers = max probed layer + 1
    n_layers = df.groupby("model")["layer"].max() + 1
    df["rel_depth"] = df["layer"] / (df["model"].map(n_layers) - 1)
    df["decile"] = (df["rel_depth"] * 10).clip(upper=9.999).astype(int)
    df["kind"] = np.where(df["hidden_dim"] == 0, "LR", "MLP")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--medleys", nargs="*", default=None)
    ap.add_argument("--early_steps", type=int, default=60,
                    help="flag LR runs that stopped within this many full-batch steps")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df = load(args.results, args.medleys)
    lr = df[df["kind"] == "LR"]
    mlp = df[df["kind"] == "MLP"]

    lr_tab = lr.groupby(["family", "decile"]).agg(
        n=("best_epoch", "size"),
        median_best_step=("best_epoch", "median"),
        median_stopped_step=("stopped_epoch", "median"),
        share_stopped_early=("stopped_epoch", lambda s: float((s <= args.early_steps).mean())),
        mean_val_acc=("best_val_acc", "mean"))
    print(f"\nLRProbe (1 epoch = 1 full-batch step; 'early' = stopped within {args.early_steps} steps)")
    print(lr_tab.round(3).to_string())

    mlp_tab = mlp.groupby(["family", "decile"]).agg(
        n=("best_epoch", "size"),
        median_best_epoch=("best_epoch", "median"),
        share_hit_epoch_ceiling=("converged", lambda s: float((s == False).mean())))  # noqa: E712
    print("\nMLPs (share_hit_epoch_ceiling = trained to max_epochs without early stopping)")
    print(mlp_tab.round(3).to_string())

    # per run: mean MLP gain over LR vs. how early LR stopped
    keys = ["model", "layer", "medley"]
    gain = (mlp.groupby(keys)["mean_acc"].mean() - lr.set_index(keys)["mean_acc"]).rename("mlp_gain")
    joined = lr.set_index(keys)[["best_epoch", "family", "decile"]].join(gain, how="inner").dropna()
    print("\nSpearman(LR best_epoch, mean MLP gain) — negative = larger gains where LR stopped earlier")
    for fam, g in joined.groupby("family"):
        rho, p = spearmanr(g["best_epoch"], g["mlp_gain"])
        print(f"  {fam:8s} rho={rho:+.3f}  p={p:.2g}  n={len(g)}")

    if args.out:
        joined.reset_index().to_csv(args.out, index=False)
        print(f"\nper-run table -> {args.out}")


if __name__ == "__main__":
    main()
