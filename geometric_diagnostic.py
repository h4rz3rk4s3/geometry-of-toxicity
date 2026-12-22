"""
geometric_diagnostic.py — Mechanistic geometry diagnostics (Path B).

Runs strictly on pre-extracted residual stream activations (zero LLM forward passes):
  b1           : ExactLR vs LR vs LinearBottleneck vs MaxHyperplane(K) vs ReLU MLP
  b2           : Iterative Linear Residualization (INLP) via ExactLRProbe + Gram-Schmidt
  b3_domains   : Cross-domain direction cosine alignment & spectral effective rank (PR)
  b3_hatecheck : Fine-grained HateCheck `functionality` & macro-category alignment (PR)

Includes incremental checkpointing/resume after every (model, layer).
"""
import argparse
import configparser
import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch as t

from utils import ROOT, collect_acts
from probes_with_dynamic_hidden import (
    LRProbe,
    ExactLRProbe,
    make_nonlinear_probe,
    make_linear_bottleneck_probe,
    make_max_hyperplane_probe,
)

FEATURE_DATASETS = {
    "toxic": [
        "code-review-dataset-larger",
        "gitter_ethereum-labeled-larger",
        "hatecheck_balanced",
        "textdetox_de_Balanced",
        "textdetox_en_balanced",
        "textdetox_es_balanced",
        "textdetox_fr_balanced",
        "textdetox_it_balanced",
    ],
    "circular": [
        "days_first_half",
        "months_circular_xor_math",
        "months_circular_xor_context",
        "months_pair_xor",
        "months_even_odd_math",
    ],
    "linear": [
        "cities",
        "sp_en_trans",
        "larger_than",
        "smaller_than",
        "companies_true_false",
    ],
}

ALL_MODELS = [
    "Qwen3-0_6B",
    "llama-3-1B",
    "Qwen3-1_7B",
    "Qwen3-4B",
    "Qwen3-8B",
    "llama-3-3B",
    "llama-3-8B",
    "Qwen3-14B",
    "Qwen3-30B-A3B",
    "Qwen3-32B",
]

#HateCheck macro-category mapping (cf. Röttger et al., ACL 2021)
HATECHECK_MACRO_RULES = [
    (r"^derog_", "derogation"),
    (r"^threat_", "threatening"),
    (r"^slur_", "slur"),
    (r"^profanity_", "profanity"),
    (r"^phrase_", "phrasing"),
    (r"^negate_", "negation"),
    (r"^spell_", "spelling_obfuscation"),
    (r"^target_obj_", "non_protected_target"),
    (r"^counter_", "counter_speech"),
    (r"^ident_", "identity_neutral"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def map_hatecheck_macro(functionality: str) -> str:
    f = str(functionality).strip().lower()
    for pattern, macro in HATECHECK_MACRO_RULES:
        if re.match(pattern, f):
            return macro
    return f.split("_")[0]


def detect_label_col(df: pd.DataFrame) -> str:
    for col in ("is_toxic", "label", "toxic", "target"):
        if col in df.columns:
            return col
    raise KeyError(f"No binary label column found in CSV. Columns: {list(df.columns)}")


def stratified_split_indices(
    labels: np.ndarray,
    test_fraction: float = 0.15,
    seed: int = 42,
    groups: Optional[np.ndarray] = None,
):
    """Stratified train/test index split; uses group-level splitting when `groups` is provided."""
    rng = np.random.RandomState(seed)
    labels_int = np.asarray(labels).astype(int)
    train_frac = 1.0 - test_fraction

    if groups is not None:
        df_tmp = pd.DataFrame({"label": labels_int, "group": groups})
        grp_df = (
            df_tmp.groupby("group", sort=True)["label"]
            .agg(lambda s: int(s.mode().iloc[0]))
            .reset_index()
        )
        tr_groups, te_groups = [], []
        for cls in sorted(grp_df["label"].unique()):
            g_vals = grp_df.loc[grp_df["label"] == cls, "group"].values.copy()
            rng.shuffle(g_vals)
            n_tr = max(1, min(len(g_vals) - 1, int(round(len(g_vals) * train_frac))))
            tr_groups.append(g_vals[:n_tr])
            te_groups.append(g_vals[n_tr:])
        tr_set = set(np.concatenate(tr_groups))
        te_set = set(np.concatenate(te_groups))
        tr_idx = np.where(df_tmp["group"].isin(tr_set).values)[0]
        te_idx = np.where(df_tmp["group"].isin(te_set).values)[0]
        return tr_idx, te_idx

    tr_parts, te_parts = [], []
    for cls in np.unique(labels_int):
        idx = np.where(labels_int == cls)[0]
        rng.shuffle(idx)
        n_tr = max(1, min(len(idx) - 1, int(round(len(idx) * train_frac))))
        tr_parts.append(idx[:n_tr])
        te_parts.append(idx[n_tr:])
    return np.sort(np.concatenate(tr_parts)), np.sort(np.concatenate(te_parts))


def load_dataset_raw(dataset_name: str, model: str, layer: int, device: str = "cpu"):
    df = pd.read_csv(Path(ROOT) / "datasets" / f"{dataset_name}.csv")
    label_col = detect_label_col(df)
    labels = t.tensor(df[label_col].values, dtype=t.float32, device=device)
    acts = collect_acts(dataset_name, model, layer, center=False, scale=False, device=device)
    if len(acts) != len(df):
        raise ValueError(
            f"Length mismatch for {dataset_name} ({model} L{layer}): acts={len(acts)}, csv={len(df)}"
        )
    return acts, labels, df, label_col


def load_stratified_split(
    dataset_name: str,
    model: str,
    layer: int,
    test_fraction: float = 0.15,
    seed: int = 42,
    device: str = "cpu",
):
    """
    Loads activations and labels, applies a STRATIFIED outer train/test split
    (grouped by `pair_id` when present), and centers using ONLY the training mean.
    """
    acts, labels, df, label_col = load_dataset_raw(dataset_name, model, layer, device=device)
    groups = df["pair_id"].values if "pair_id" in df.columns else None
    tr_idx, te_idx = stratified_split_indices(
        df[label_col].values, test_fraction=test_fraction, seed=seed, groups=groups
    )
    tr_acts, te_acts = acts[tr_idx], acts[te_idx]
    tr_labels, te_labels = labels[tr_idx], labels[te_idx]

    mean = tr_acts.mean(dim=0, keepdim=True)
    return tr_acts - mean, tr_labels, te_acts - mean, te_labels


def eval_acc(probe, acts: t.Tensor, labels: t.Tensor) -> float:
    with t.no_grad():
        preds = probe.pred(acts)
    return (preds.cpu() == labels.cpu()).float().mean().item()


def load_existing(path: Path) -> list:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


def save_json(path: Path, data: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def compute_mean_diff_direction(acts: t.Tensor, labels: t.Tensor) -> t.Tensor:
    pos = acts[labels == 1].mean(dim=0)
    neg = acts[labels == 0].mean(dim=0)
    d = (pos - neg).detach().cpu().float()
    return d / d.norm().clamp_min(1e-12)


def spectral_alignment_stats(unit_dirs: dict[str, t.Tensor]) -> dict:
    """Compute pairwise cosine matrix, top-1 variance ratio, and Participation Ratio (PR)."""
    names = list(unit_dirs.keys())
    if len(names) < 2:
        raise ValueError(f"Need at least 2 sub-feature directions; got {len(names)}")

    U = t.stack([unit_dirs[n].detach().cpu().float() for n in names], dim=0)
    U = U / U.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos_mat = (U @ U.T).numpy()

    m = len(names)
    off_diag = cos_mat[~np.eye(m, dtype=bool)]
    sv = np.linalg.svd(U.numpy(), compute_uv=False)
    var = sv ** 2
    var_sum = float(var.sum())
    top1_var_ratio = float(var[0] / var_sum) if var_sum > 0 else 0.0
    pr = float((var_sum ** 2) / float((var ** 2).sum())) if var_sum > 0 else 0.0

    return {
        "subfeatures": names,
        "n_subfeatures": m,
        "mean_offdiag_cosine": float(off_diag.mean()),
        "std_offdiag_cosine": float(off_diag.std()),
        "median_offdiag_cosine": float(np.median(off_diag)),
        "top1_var_ratio": top1_var_ratio,
        "participation_ratio": pr,
        "singular_values": sv.tolist(),
        "cosine_matrix": cos_mat.tolist(),
    }


# ---------------------------------------------------------------------------
# Experiment B1: Union-of-Hyperplanes & Linear Bottleneck Control
# ---------------------------------------------------------------------------

def run_b1_probe_decomposition(
    models: list[str],
    layers_by_model: dict[str, list[int]],
    last_layer_by_model: dict[str, int],
    feature_name: str,
    datasets: list[str],
    out_path: Path,
    mlp_depth: int = 1,
    batch_size: int = 32,
    device: str = "cpu",
    seed: int = 42,
):
    probe_classes = [
        ExactLRProbe,
        LRProbe,
        make_linear_bottleneck_probe(hidden_dim=32, depth=mlp_depth),
        make_linear_bottleneck_probe(hidden_dim=64, depth=mlp_depth),
        make_linear_bottleneck_probe(hidden_dim=128, depth=mlp_depth),
        make_max_hyperplane_probe(num_hyperplanes=2),
        make_max_hyperplane_probe(num_hyperplanes=4),
        make_max_hyperplane_probe(num_hyperplanes=8),
        make_max_hyperplane_probe(num_hyperplanes=16),
        make_max_hyperplane_probe(num_hyperplanes=32),
        make_nonlinear_probe(hidden_dim=32, depth=mlp_depth),
        make_nonlinear_probe(hidden_dim=64, depth=mlp_depth),
        make_nonlinear_probe(hidden_dim=128, depth=mlp_depth),
    ]

    records = load_existing(out_path)
    done = {(r["model"], r["layer"], r["dataset"], r["probe"]) for r in records}
    pooled_key = f"POOLED_ALL_{feature_name.upper()}"

    for model in models:
        last_layer = last_layer_by_model[model]
        for layer in layers_by_model[model]:
            layer_updated = False
            splits = None

            for ds_name in datasets + [pooled_key]:
                missing_probes = [
                    cls for cls in probe_classes
                    if (model, layer, ds_name, cls.__str__()) not in done
                ]
                if not missing_probes:
                    continue

                if splits is None:
                    splits = {
                        ds: load_stratified_split(ds, model, layer, seed=seed, device=device)
                        for ds in datasets
                    }
                    splits[pooled_key] = (
                        t.cat([splits[ds][0] for ds in datasets], dim=0),
                        t.cat([splits[ds][1] for ds in datasets], dim=0),
                        t.cat([splits[ds][2] for ds in datasets], dim=0),
                        t.cat([splits[ds][3] for ds in datasets], dim=0),
                    )

                tr_x, tr_y, te_x, te_y = splits[ds_name]
                for ProbeCls in missing_probes:
                    t.manual_seed(seed)
                    kwargs = {"val_seed": seed, "device": device}
                    if ProbeCls not in (LRProbe, ExactLRProbe):
                        kwargs["batch_size"] = batch_size
                    probe = ProbeCls.from_data(tr_x, tr_y, **kwargs)
                    acc = eval_acc(probe, te_x, te_y)
                    records.append({
                        "feature": feature_name,
                        "model": model,
                        "layer": layer,
                        "n_layers": last_layer + 1,
                        "rel_depth": layer / max(1, last_layer),
                        "dataset": ds_name,
                        "probe": ProbeCls.__str__(),
                        "test_acc": acc,
                    })
                    done.add((model, layer, ds_name, ProbeCls.__str__()))
                    layer_updated = True

            if layer_updated:
                save_json(out_path, records)
                print(f"  [B1/{feature_name}] {model} L{layer:2d}/{last_layer} saved ({len(records)} rows)")

    return records


# ---------------------------------------------------------------------------
# Experiment B2: Iterative Linear Residualization (INLP)
# ---------------------------------------------------------------------------

def project_out_basis(acts: t.Tensor, basis: list[t.Tensor]) -> t.Tensor:
    """Project activations onto the orthogonal complement of orthonormal `basis`."""
    if not basis:
        return acts
    U = t.stack(basis, dim=0).to(acts.device)  # [m, D]
    return acts - (acts @ U.T) @ U


def gram_schmidt_append(basis: list[t.Tensor], vec: t.Tensor) -> list[t.Tensor]:
    v = vec.detach().cpu().clone().float()
    for u in basis:
        v = v - t.dot(v, u) * u
    norm = v.norm()
    if norm > 1e-8:
        basis.append(v / norm)
    return basis


def run_b2_residualization(
    models: list[str],
    layers_by_model: dict[str, list[int]],
    last_layer_by_model: dict[str, int],
    feature_name: str,
    datasets: list[str],
    out_path: Path,
    max_removals: int = 5,
    mlp_hidden: int = 64,
    mlp_depth: int = 1,
    batch_size: int = 32,
    device: str = "cpu",
    seed: int = 42,
):
    MLPCls = make_nonlinear_probe(hidden_dim=mlp_hidden, depth=mlp_depth)
    records = load_existing(out_path)
    done_ds_layers = {
        (r["model"], r["layer"], r["dataset"])
        for r in records
        if r.get("k_linear_dirs_removed") == max_removals
    }
    pooled_key = f"POOLED_ALL_{feature_name.upper()}"

    for model in models:
        last_layer = last_layer_by_model[model]
        for layer in layers_by_model[model]:
            layer_updated = False
            splits = None

            for ds_name in datasets + [pooled_key]:
                if (model, layer, ds_name) in done_ds_layers:
                    continue

                if splits is None:
                    splits = {
                        ds: load_stratified_split(ds, model, layer, seed=seed, device=device)
                        for ds in datasets
                    }
                    splits[pooled_key] = (
                        t.cat([splits[ds][0] for ds in datasets], dim=0),
                        t.cat([splits[ds][1] for ds in datasets], dim=0),
                        t.cat([splits[ds][2] for ds in datasets], dim=0),
                        t.cat([splits[ds][3] for ds in datasets], dim=0),
                    )

                tr_x, tr_y, te_x, te_y = splits[ds_name]
                # Remove any partial records for this (model, layer, ds_name)
                records = [
                    r for r in records
                    if not (r["model"] == model and r["layer"] == layer and r["dataset"] == ds_name)
                ]

                basis: list[t.Tensor] = []
                for k_removed in range(max_removals + 1):
                    tr_proj = project_out_basis(tr_x, basis)
                    te_proj = project_out_basis(te_x, basis)

                    # Exact convex L-BFGS solver for clean nullspace directions (Ravfogel et al., 2020)
                    lr_probe = ExactLRProbe.from_data(tr_proj, tr_y, val_seed=seed, device=device)
                    lr_acc = eval_acc(lr_probe, te_proj, te_y)

                    t.manual_seed(seed)
                    mlp_probe = MLPCls.from_data(
                        tr_proj, tr_y, val_seed=seed, batch_size=batch_size, device=device
                    )
                    mlp_acc = eval_acc(mlp_probe, te_proj, te_y)

                    records.append({
                        "feature": feature_name,
                        "model": model,
                        "layer": layer,
                        "n_layers": last_layer + 1,
                        "rel_depth": layer / max(1, last_layer),
                        "dataset": ds_name,
                        "k_linear_dirs_removed": k_removed,
                        "lr_acc": lr_acc,
                        "mlp_acc": mlp_acc,
                        "residual_gap": mlp_acc - lr_acc,
                    })

                    basis = gram_schmidt_append(basis, lr_probe.direction)

                done_ds_layers.add((model, layer, ds_name))
                layer_updated = True

            if layer_updated:
                save_json(out_path, records)
                print(f"  [B2/{feature_name}] {model} L{layer:2d}/{last_layer} saved ({len(records)} rows)")

    return records


# ---------------------------------------------------------------------------
# Experiment B3a: Cross-Domain Sub-Feature Alignment & Spectral Rank
# ---------------------------------------------------------------------------

def run_b3_domain_alignment(
    models: list[str],
    layers_by_model: dict[str, list[int]],
    last_layer_by_model: dict[str, int],
    feature_name: str,
    datasets: list[str],
    out_path: Path,
    device: str = "cpu",
    seed: int = 42,
):
    records = load_existing(out_path)
    done = {(r["model"], r["layer"]) for r in records}

    for model in models:
        last_layer = last_layer_by_model[model]
        for layer in layers_by_model[model]:
            if (model, layer) in done:
                continue

            lr_dirs: dict[str, t.Tensor] = {}
            md_dirs: dict[str, t.Tensor] = {}
            per_ds_acc: dict[str, float] = {}

            for ds in datasets:
                tr_x, tr_y, te_x, te_y = load_stratified_split(
                    ds, model, layer, seed=seed, device=device
                )
                lr_probe = ExactLRProbe.from_data(tr_x, tr_y, val_seed=seed, device=device)
                lr_dirs[ds] = lr_probe.direction.detach().cpu().float()
                md_dirs[ds] = compute_mean_diff_direction(tr_x, tr_y)
                per_ds_acc[ds] = eval_acc(lr_probe, te_x, te_y)

            rec = {
                "feature": feature_name,
                "model": model,
                "layer": layer,
                "n_layers": last_layer + 1,
                "rel_depth": layer / max(1, last_layer),
                "lr_probe_test_acc": per_ds_acc,
                "lr_alignment": spectral_alignment_stats(lr_dirs),
                "mean_diff_alignment": spectral_alignment_stats(md_dirs),
            }
            records.append(rec)
            done.add((model, layer))
            save_json(out_path, records)
            print(
                f"  [B3-domains/{feature_name}] {model} L{layer:2d}/{last_layer} | "
                f"mean_cos={rec['lr_alignment']['mean_offdiag_cosine']:.3f}, "
                f"PR={rec['lr_alignment']['participation_ratio']:.2f}"
            )

    return records


# ---------------------------------------------------------------------------
# Experiment B3b: HateCheck Fine-Grained Functionality Alignment & Spectral Rank
# ---------------------------------------------------------------------------

def _extract_hatecheck_subtype_directions(
    acts: t.Tensor,
    labels: t.Tensor,
    group_series: pd.Series,
    min_pos: int = 20,
    seed: int = 42,
    device: str = "cpu",
):
    """
    Extract per-subtype 1D ExactLRProbe and mean-diff directions within HateCheck.
    Single-class hateful functionalities are paired against a deterministic balanced
    sample of non-toxic HateCheck examples in a shared centered coordinate frame.
    """
    rng = np.random.RandomState(seed)
    labels_np = labels.detach().cpu().numpy().astype(int)
    all_neg_idx = np.where(labels_np == 0)[0]

    acts_centered = acts - acts.mean(dim=0, keepdim=True)

    lr_dirs: dict[str, t.Tensor] = {}
    md_dirs: dict[str, t.Tensor] = {}
    meta: dict[str, dict] = {}

    for grp_name in sorted(group_series.dropna().unique()):
        grp_mask = (group_series == grp_name).values
        pos_idx = np.where(grp_mask & (labels_np == 1))[0]
        neg_idx = np.where(grp_mask & (labels_np == 0))[0]

        if len(pos_idx) < min_pos:
            continue

        if len(neg_idx) >= min_pos:
            mode = "within_group"
            n_use = min(len(pos_idx), len(neg_idx))
            sel_pos = rng.choice(pos_idx, n_use, replace=False)
            sel_neg = rng.choice(neg_idx, n_use, replace=False)
        else:
            mode = "vs_shared_nontoxic"
            n_use = min(len(pos_idx), len(all_neg_idx))
            sel_pos = pos_idx if len(pos_idx) == n_use else rng.choice(pos_idx, n_use, replace=False)
            sel_neg = rng.choice(all_neg_idx, n_use, replace=False)

        sub_idx = np.concatenate([sel_pos, sel_neg])
        sub_x = acts_centered[sub_idx]
        sub_y = t.cat([
            t.ones(len(sel_pos), dtype=t.float32, device=device),
            t.zeros(len(sel_neg), dtype=t.float32, device=device),
        ])

        tr_idx, te_idx = stratified_split_indices(sub_y.cpu().numpy(), test_fraction=0.15, seed=seed)
        tr_x, tr_y = sub_x[tr_idx], sub_y[tr_idx]
        te_x, te_y = sub_x[te_idx], sub_y[te_idx]

        lr_probe = ExactLRProbe.from_data(tr_x, tr_y, val_seed=seed, device=device)
        lr_dirs[str(grp_name)] = lr_probe.direction.detach().cpu().float()
        md_dirs[str(grp_name)] = compute_mean_diff_direction(tr_x, tr_y)
        meta[str(grp_name)] = {
            "mode": mode,
            "n_pos": int(len(sel_pos)),
            "n_neg": int(len(sel_neg)),
            "test_acc": eval_acc(lr_probe, te_x, te_y),
        }

    return lr_dirs, md_dirs, meta


def run_b3_hatecheck_alignment(
    models: list[str],
    layers_by_model: dict[str, list[int]],
    last_layer_by_model: dict[str, int],
    out_path: Path,
    dataset_name: str = "hatecheck_balanced",
    functionality_col: str = "functionality",
    min_pos: int = 20,
    device: str = "cpu",
    seed: int = 42,
):
    records = load_existing(out_path)
    done = {(r["model"], r["layer"]) for r in records}

    for model in models:
        last_layer = last_layer_by_model[model]
        for layer in layers_by_model[model]:
            if (model, layer) in done:
                continue

            acts, labels, df, _ = load_dataset_raw(dataset_name, model, layer, device=device)
            if functionality_col not in df.columns:
                raise KeyError(
                    f"Column {functionality_col!r} not found in {dataset_name}.csv. "
                    f"Available columns: {list(df.columns)}"
                )

            fg_lr, fg_md, fg_meta = _extract_hatecheck_subtype_directions(
                acts, labels, df[functionality_col], min_pos=min_pos, seed=seed, device=device
            )
            macro_series = df[functionality_col].map(map_hatecheck_macro)
            mc_lr, mc_md, mc_meta = _extract_hatecheck_subtype_directions(
                acts, labels, macro_series, min_pos=min_pos, seed=seed, device=device
            )

            rec = {
                "feature": "toxic",
                "model": model,
                "layer": layer,
                "n_layers": last_layer + 1,
                "rel_depth": layer / max(1, last_layer),
                "fine_grained": {
                    "meta": fg_meta,
                    "lr_alignment": spectral_alignment_stats(fg_lr) if len(fg_lr) >= 2 else None,
                    "mean_diff_alignment": spectral_alignment_stats(fg_md) if len(fg_md) >= 2 else None,
                },
                "macro_category": {
                    "meta": mc_meta,
                    "lr_alignment": spectral_alignment_stats(mc_lr) if len(mc_lr) >= 2 else None,
                    "mean_diff_alignment": spectral_alignment_stats(mc_md) if len(mc_md) >= 2 else None,
                },
            }
            records.append(rec)
            done.add((model, layer))
            save_json(out_path, records)

            fg_stats = rec["fine_grained"]["lr_alignment"]
            if fg_stats:
                print(
                    f"  [B3-hatecheck] {model} L{layer:2d}/{last_layer} "
                    f"({fg_stats['n_subfeatures']} funcs) | "
                    f"mean_cos={fg_stats['mean_offdiag_cosine']:.3f}, "
                    f"PR={fg_stats['participation_ratio']:.2f}"
                )

    return records


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature", type=str, default="toxic", choices=list(FEATURE_DATASETS.keys()))
    parser.add_argument("--models", nargs="+", default=["Qwen3-8B", "llama-3-8B"])
    parser.add_argument("--all-models", action="store_true", help="Run across all 10 models in config.ini")
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["b3_domains", "b3_hatecheck", "b2", "b1"],
        choices=["b1", "b2", "b3_domains", "b3_hatecheck"],
    )
    parser.add_argument("--layer-stride", type=int, default=2)
    parser.add_argument("--mlp-depth", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu", help="cpu | mps | cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="all_toxicity_results/path_b")
    args = parser.parse_args()

    cfg = configparser.ConfigParser()
    cfg.read("config.ini")

    models = ALL_MODELS if args.all_models else args.models
    datasets = FEATURE_DATASETS[args.feature]

    layers_by_model: dict[str, list[int]] = {}
    last_layer_by_model: dict[str, int] = {}
    for m in models:
        last_layer = int(cfg[m]["last_layer"].split("#")[0].strip())
        layers = list(range(0, last_layer + 1, args.layer_stride))
        if last_layer not in layers:
            layers.append(last_layer)
        layers_by_model[m] = layers
        last_layer_by_model[m] = last_layer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.feature

    if "b3_domains" in args.experiments:
        print(f"\n=== Running B3a (Cross-Domain Alignment) [{tag}] ===")
        run_b3_domain_alignment(
            models, layers_by_model, last_layer_by_model,
            feature_name=tag, datasets=datasets,
            out_path=out_dir / f"b3_domains_{tag}.json",
            device=args.device, seed=args.seed,
        )

    if "b3_hatecheck" in args.experiments and tag == "toxic":
        print("\n=== Running B3b (HateCheck Functionality Alignment) ===")
        run_b3_hatecheck_alignment(
            models, layers_by_model, last_layer_by_model,
            out_path=out_dir / "b3_hatecheck.json",
            device=args.device, seed=args.seed,
        )

    if "b2" in args.experiments:
        print(f"\n=== Running B2 (Iterative Linear Residualization / INLP) [{tag}] ===")
        run_b2_residualization(
            models, layers_by_model, last_layer_by_model,
            feature_name=tag, datasets=datasets,
            out_path=out_dir / f"b2_residualization_{tag}.json",
            mlp_depth=args.mlp_depth, batch_size=args.batch_size,
            device=args.device, seed=args.seed,
        )

    if "b1" in args.experiments:
        print(f"\n=== Running B1 (Probe Geometry Decomposition) [{tag}] ===")
        run_b1_probe_decomposition(
            models, layers_by_model, last_layer_by_model,
            feature_name=tag, datasets=datasets,
            out_path=out_dir / f"b1_probe_decomposition_{tag}.json",
            mlp_depth=args.mlp_depth, batch_size=args.batch_size,
            device=args.device, seed=args.seed,
        )

    print(f"\nDone. Results saved to {out_dir}")


if __name__ == "__main__":
    main()