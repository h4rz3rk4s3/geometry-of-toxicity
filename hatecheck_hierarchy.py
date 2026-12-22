"""
Directional Hierarchy & Subtype Causal Diagnostics for HateCheck activations (zero LLM forward passes).

Implements:
  Test A (transfer)  : Sample-matched asymmetric cross-subtype transfer (19x19 + leave-child-out P\\C <-> C)
  Test B (geometry)  : Whitened orthogonal parent-child residual geometry (Park et al., ICLR 2025)
                       with both non-toxic-anchored and within-toxic-centered controls
  Test C (ablation)  : Targeted single-direction subtype INLP (LR drop vs ReLU MLP backup)
"""
import argparse
import configparser
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch as t

from utils import ROOT, collect_acts
from probes_with_dynamic_hidden import LRProbe, make_nonlinear_probe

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


def map_hatecheck_macro(functionality: str) -> str:
    f = str(functionality).strip().lower()
    for pat, macro in HATECHECK_MACRO_RULES:
        if re.match(pat, f):
            return macro
    return f.split("_")[0]


def detect_label_col(df: pd.DataFrame) -> str:
    for col in ("is_toxic", "label", "toxic", "target"):
        if col in df.columns:
            return col
    raise KeyError(f"No binary label column found. Columns: {list(df.columns)}")


def load_hatecheck(model: str, layer: int, dataset_name: str = "hatecheck_balanced", device: str = "cpu"):
    df = pd.read_csv(Path(ROOT) / "datasets" / f"{dataset_name}.csv")
    label_col = detect_label_col(df)
    labels = df[label_col].values.astype(int)
    acts = collect_acts(dataset_name, model, layer, center=False, scale=False, device=device)
    if len(acts) != len(df):
        raise ValueError(f"Length mismatch for {model} L{layer}: acts={len(acts)}, csv={len(df)}")
    return acts, labels, df


def build_hatecheck_nodes(df: pd.DataFrame, labels: np.ndarray, min_pos: int = 20):
    """
    Returns index maps for:
      - root_idx: all hateful indices ("ALL_HATE")
      - macro_idx: dict[macro_name -> np.ndarray of hateful indices]
      - fg_idx: dict[func_name -> np.ndarray of hateful indices]
      - fg_to_macro: dict[func_name -> macro_name]
      - neg_idx: all non-toxic indices
    """
    func_col = "functionality"
    if func_col not in df.columns:
        raise KeyError(f"Column {func_col!r} missing from HateCheck CSV.")

    funcs = df[func_col].astype(str)
    macros = funcs.map(map_hatecheck_macro)

    neg_idx = np.where(labels == 0)[0]
    root_idx = np.where(labels == 1)[0]

    fg_idx, fg_to_macro = {}, {}
    for fn in sorted(funcs.unique()):
        idx = np.where((funcs.values == fn) & (labels == 1))[0]
        if len(idx) >= min_pos:
            fg_idx[fn] = idx
            fg_to_macro[fn] = map_hatecheck_macro(fn)

    macro_idx = {}
    for mc in sorted(macros.unique()):
        idx = np.where((macros.values == mc) & (labels == 1))[0]
        if len(idx) >= min_pos:
            macro_idx[mc] = idx

    return root_idx, macro_idx, fg_idx, fg_to_macro, neg_idx


def load_existing(path: Path) -> list:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def save_json(path: Path, data: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def eval_acc(probe, x: t.Tensor, y: t.Tensor) -> float:
    with t.no_grad():
        preds = probe.pred(x)
    return float((preds.cpu() == y.cpu()).float().mean().item())


# ---------------------------------------------------------------------------
# Test A: Sample-Matched Asymmetric Cross-Subtype Transfer
# ---------------------------------------------------------------------------

def run_test_a_asymmetric_transfer(
    acts_cpu: t.Tensor,
    root_idx: np.ndarray,
    macro_idx: dict[str, np.ndarray],
    fg_idx: dict[str, np.ndarray],
    fg_to_macro: dict[str, str],
    neg_idx: np.ndarray,
    n_match: int = 50,
    n_test_per_class: int = 15,
    n_repeats: int = 5,
    seed: int = 42,
):
    """
    1. Full sample-matched NxN transfer matrix M[A, B] across ALL_HATE + macros + fine-grained.
       Every probe is trained on the exact same n_train_eff positives + negatives so sample size
       cannot create fake 'parent' asymmetry, and test examples overlapping with train are excluded.
    2. Dedicated leave-child-out parent<->child asymmetry:
       P\\C -> C  vs.  C -> P\\C  (zero overlap, identical sample size).
    """
    acts_c = acts_cpu - acts_cpu.mean(dim=0, keepdim=True)
    nodes = {"ALL_HATE": root_idx, **macro_idx, **fg_idx}
    node_names = list(nodes.keys())
    n_nodes = len(node_names)

    min_avail = min(len(v) for v in nodes.values())
    n_test = min(n_test_per_class, max(10, min_avail // 4))
    n_train = min(n_match, min_avail - n_test)

    transfer_accum = np.zeros((n_nodes, n_nodes), dtype=float)
    parent_child_pairs = []
    # Build canonical hierarchy pairs: ALL_HATE -> macro, and macro -> fine_grained
    for mc in sorted(macro_idx.keys()):
        parent_child_pairs.append(("ALL_HATE", mc, "root_to_macro"))
    for fn, mc in sorted(fg_to_macro.items()):
        if mc in macro_idx and len(np.setdiff1d(macro_idx[mc], fg_idx[fn])) >= (n_train + n_test):
            parent_child_pairs.append((mc, fn, "macro_to_fg"))

    pc_accum = {
        (p, c, kind): {"p_to_c": [], "c_to_p": [], "p_self": [], "c_self": []}
        for (p, c, kind) in parent_child_pairs
    }

    for rep in range(n_repeats):
        rng = np.random.RandomState(seed + 1009 * rep)
        # Fix one shared non-toxic train/test partition per repeat
        neg_perm = rng.permutation(neg_idx)
        neg_te = neg_perm[: max(n_test * 2, 120)]
        neg_tr_pool = neg_perm[len(neg_te):]

        # Train one sample-matched ExactLRProbe per node and cache its train indices & test split
        probes = {}
        node_tr_sets = {}
        node_te_pos = {}
        for name in node_names:
            pos_perm = rng.permutation(nodes[name])
            te_p = pos_perm[:n_test]
            tr_p = pos_perm[n_test : n_test + n_train]
            tr_n = rng.choice(neg_tr_pool, size=n_train, replace=False)

            tr_x = acts_c[np.concatenate([tr_p, tr_n])]
            tr_y = t.cat([t.ones(n_train), t.zeros(n_train)])
            probes[name] = LRProbe.from_data(tr_x, tr_y, val_seed=seed + rep, device="cpu")
            node_tr_sets[name] = set(tr_p.tolist())
            node_te_pos[name] = te_p

        # Evaluate NxN transfer strictly excluding any target positive seen during training
        for i, src in enumerate(node_names):
            tr_seen = node_tr_sets[src]
            for j, tgt in enumerate(node_names):
                if i == j:
                    eval_pos = node_te_pos[tgt]
                else:
                    unseen = np.array([idx for idx in nodes[tgt] if idx not in tr_seen], dtype=int)
                    if len(unseen) == 0:
                        eval_pos = node_te_pos[tgt]
                    else:
                        eval_pos = unseen if len(unseen) <= 120 else rng.choice(unseen, 120, replace=False)
                eval_neg = rng.choice(neg_te, size=len(eval_pos), replace=(len(eval_pos) > len(neg_te)))
                te_x = acts_c[np.concatenate([eval_pos, eval_neg])]
                te_y = t.cat([t.ones(len(eval_pos)), t.zeros(len(eval_neg))])
                transfer_accum[i, j] += eval_acc(probes[src], te_x, te_y)

        # Leave-child-out parent <-> child test (strictly disjoint P\C vs C at matched n_train)
        for (p_name, c_name, kind) in parent_child_pairs:
            c_all = nodes[c_name]
            p_minus_c = np.setdiff1d(nodes[p_name], c_all)

            p_perm = rng.permutation(p_minus_c)
            c_perm = rng.permutation(c_all)

            p_te, p_tr = p_perm[:n_test], p_perm[n_test : n_test + n_train]
            c_te, c_tr = c_perm[:n_test], c_perm[n_test : n_test + n_train]

            neg_tr_p = rng.choice(neg_tr_pool, size=n_train, replace=False)
            neg_tr_c = rng.choice(neg_tr_pool, size=n_train, replace=False)
            neg_te_sub = rng.choice(neg_te, size=n_test, replace=False)

            probe_p = LRProbe.from_data(
                acts_c[np.concatenate([p_tr, neg_tr_p])],
                t.cat([t.ones(n_train), t.zeros(n_train)]),
                val_seed=seed + rep, device="cpu",
            )
            probe_c = LRProbe.from_data(
                acts_c[np.concatenate([c_tr, neg_tr_c])],
                t.cat([t.ones(n_train), t.zeros(n_train)]),
                val_seed=seed + rep, device="cpu",
            )

            x_p_te = acts_c[np.concatenate([p_te, neg_te_sub])]
            x_c_te = acts_c[np.concatenate([c_te, neg_te_sub])]
            y_te = t.cat([t.ones(n_test), t.zeros(n_test)])

            pc_accum[(p_name, c_name, kind)]["p_to_c"].append(eval_acc(probe_p, x_c_te, y_te))
            pc_accum[(p_name, c_name, kind)]["c_to_p"].append(eval_acc(probe_c, x_p_te, y_te))
            pc_accum[(p_name, c_name, kind)]["p_self"].append(eval_acc(probe_p, x_p_te, y_te))
            pc_accum[(p_name, c_name, kind)]["c_self"].append(eval_acc(probe_c, x_c_te, y_te))

    transfer_mat = transfer_accum / n_repeats
    asym_mat = transfer_mat - transfer_mat.T

    pc_summary = []
    for (p_name, c_name, kind), vals in pc_accum.items():
        p2c = float(np.mean(vals["p_to_c"]))
        c2p = float(np.mean(vals["c_to_p"]))
        pc_summary.append({
            "kind": kind,
            "parent": p_name,
            "child": c_name,
            "p_self_acc": float(np.mean(vals["p_self"])),
            "c_self_acc": float(np.mean(vals["c_self"])),
            "p_to_c_acc": p2c,
            "c_to_p_acc": c2p,
            "asymmetry": p2c - c2p,
        })

    return {
        "n_train_matched": int(n_train),
        "n_test_per_class": int(n_test),
        "n_repeats": int(n_repeats),
        "nodes": node_names,
        "transfer_matrix": transfer_mat.tolist(),
        "asymmetry_matrix": asym_mat.tolist(),
        "leave_child_out_pairs": pc_summary,
    }


# ---------------------------------------------------------------------------
# Test B: Whitened Orthogonal Residual Geometry (Park et al., ICLR 2025)
# ---------------------------------------------------------------------------

def fit_svd_whitener(acts_np: np.ndarray, ridge_alpha: float = 0.05):
    """
    Dual-space SVD whitener for (Sigma + lambda * I)^{-1/2} without
    materializing a DxD matrix.
    """
    mean = acts_np.mean(axis=0, keepdims=True)
    Xc = acts_np - mean
    n, d = Xc.shape
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    eigvals = (s ** 2) / max(1, n - 1)
    # Scale ridge proportional to average variance per dimension
    lam = ridge_alpha * (float(eigvals.sum()) / d)
    lam = max(lam, 1e-6)
    inv_sqrt_lam = 1.0 / np.sqrt(lam)
    scale_diff = (1.0 / np.sqrt(eigvals + lam)) - inv_sqrt_lam

    def whiten_vectors(vecs: np.ndarray) -> np.ndarray:
        # vecs: [M, D]
        proj = vecs @ Vt.T  # [M, r]
        return (proj * scale_diff) @ Vt + inv_sqrt_lam * vecs

    return whiten_vectors


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_test_b_park_geometry(
    acts_cpu: t.Tensor,
    root_idx: np.ndarray,
    macro_idx: dict[str, np.ndarray],
    fg_idx: dict[str, np.ndarray],
    fg_to_macro: dict[str, str],
    neg_idx: np.ndarray,
    ridge_alpha: float = 0.05,
):
    """
    Computes Park et al. (ICLR 2025) parent-child orthogonality:
      delta = l_child - l_parent
      - cos(delta, l_parent) ~= 0  &  ||l_child|| / ||l_parent|| > 1  => orthogonal hierarchy
      - cos(delta, l_parent) >> 0                                      => 1D intensity scaling
      - sibling_innovation_cos ~= 0                                    => orthogonal sibling branches

    Runs twice:
      1. `anchored_nontoxic`: origin = mean(non-toxic HateCheck)
      2. `within_toxic_control`: origin = mean(all hateful HateCheck), stripping shared hate stem
    """
    X = acts_cpu.numpy().astype(np.float64)
    whiten = fit_svd_whitener(X, ridge_alpha=ridge_alpha)

    mu_neg = X[neg_idx].mean(axis=0)
    mu_root = X[root_idx].mean(axis=0)

    def analyze_from_origin(origin: np.ndarray, include_root: bool):
        l_root = whiten((mu_root - origin)[None, :])[0]
        l_macros = {
            mc: whiten((X[idx].mean(axis=0) - origin)[None, :])[0]
            for mc, idx in macro_idx.items()
        }
        l_fgs = {
            fn: whiten((X[idx].mean(axis=0) - origin)[None, :])[0]
            for fn, idx in fg_idx.items()
        }

        pair_rows = []
        if include_root:
            for mc, v_c in sorted(l_macros.items()):
                delta = v_c - l_root
                pair_rows.append({
                    "kind": "root_to_macro",
                    "parent": "ALL_HATE",
                    "child": mc,
                    "delta_parent_cos": _cos(delta, l_root),
                    "child_parent_cos": _cos(v_c, l_root),
                    "norm_ratio": float(np.linalg.norm(v_c) / max(1e-12, np.linalg.norm(l_root))),
                    "delta_norm_ratio": float(np.linalg.norm(delta) / max(1e-12, np.linalg.norm(l_root))),
                })

        for fn, mc in sorted(fg_to_macro.items()):
            if mc not in l_macros:
                continue
            v_p, v_c = l_macros[mc], l_fgs[fn]
            delta = v_c - v_p
            pair_rows.append({
                "kind": "macro_to_fg",
                "parent": mc,
                "child": fn,
                "delta_parent_cos": _cos(delta, v_p),
                "child_parent_cos": _cos(v_c, v_p),
                "norm_ratio": float(np.linalg.norm(v_c) / max(1e-12, np.linalg.norm(v_p))),
                "delta_norm_ratio": float(np.linalg.norm(delta) / max(1e-12, np.linalg.norm(v_p))),
            })

        # Sibling innovation orthogonality within each parent
        sibling_stats = {}
        parent_groups = {"ALL_HATE": (l_root, l_macros)} if include_root else {}
        for mc, v_p in l_macros.items():
            children = {fn: l_fgs[fn] for fn, p in fg_to_macro.items() if p == mc and fn in l_fgs}
            if len(children) >= 2:
                parent_groups[mc] = (v_p, children)

        for p_name, (v_p, ch_dict) in parent_groups.items():
            ch_names = sorted(ch_dict.keys())
            deltas = [ch_dict[c] - v_p for c in ch_names]
            sib_cos = [
                _cos(deltas[i], deltas[j])
                for i in range(len(deltas))
                for j in range(i + 1, len(deltas))
            ]
            sibling_stats[p_name] = {
                "children": ch_names,
                "mean_sibling_innovation_cos": float(np.mean(sib_cos)),
                "mean_abs_sibling_innovation_cos": float(np.mean(np.abs(sib_cos))),
            }

        return {"pairs": pair_rows, "siblings": sibling_stats}

    return {
        "ridge_alpha": ridge_alpha,
        "anchored_nontoxic": analyze_from_origin(mu_neg, include_root=True),
        "within_toxic_control": analyze_from_origin(mu_root, include_root=False),
    }


# ---------------------------------------------------------------------------
# Test C: Directional Subtype Ablation / Targeted Single-Direction INLP
# ---------------------------------------------------------------------------

def run_test_c_targeted_ablation(
    acts_cpu: t.Tensor,
    root_idx: np.ndarray,
    macro_idx: dict[str, np.ndarray],
    fg_idx: dict[str, np.ndarray],
    neg_idx: np.ndarray,
    mlp_hidden: int = 64,
    mlp_depth: int = 1,
    device: str = "cpu",
    seed: int = 42,
):
    """
    Erases one source concept direction u_A (ALL_HATE or a macro-category) at a time
    and evaluates fresh LRProbe & NonLinearProbe on every target concept B.
    """
    acts_c = (acts_cpu - acts_cpu.mean(dim=0, keepdim=True)).to(device)
    MLPCls = make_nonlinear_probe(hidden_dim=mlp_hidden, depth=mlp_depth)

    sources = {"ALL_HATE": root_idx, **macro_idx}
    targets = {"ALL_HATE": root_idx, **macro_idx, **fg_idx}

    rng = np.random.RandomState(seed)

    # Pre-build deterministic balanced train/test splits for each target
    target_splits = {}
    for t_name, pos_idx in targets.items():
        n_use = min(len(pos_idx), len(neg_idx))
        sel_pos = rng.choice(pos_idx, n_use, replace=False) if len(pos_idx) > n_use else rng.permutation(pos_idx)
        sel_neg = rng.choice(neg_idx, n_use, replace=False)
        n_tr = max(10, int(round(0.80 * n_use)))

        tr_idx = np.concatenate([sel_pos[:n_tr], sel_neg[:n_tr]])
        te_idx = np.concatenate([sel_pos[n_tr:], sel_neg[n_tr:]])
        tr_y = t.cat([t.ones(n_tr), t.zeros(n_tr)]).to(device)
        te_y = t.cat([t.ones(n_use - n_tr), t.zeros(n_use - n_tr)]).to(device)
        target_splits[t_name] = (tr_idx, tr_y, te_idx, te_y)

    # Extract unit linear direction for each source concept on its training split
    source_dirs = {}
    for s_name in sources:
        tr_idx, tr_y, _, _ = target_splits[s_name]
        p = LRProbe.from_data(acts_c[tr_idx], tr_y, val_seed=seed, device="cpu")
        w = p.direction.float().to(device)
        source_dirs[s_name] = w / w.norm().clamp_min(1e-12)

    # Baseline (unprojected) LR & MLP accuracy per target
    baseline = {}
    for t_name, (tr_idx, tr_y, te_idx, te_y) in target_splits.items():
        lr_p = LRProbe.from_data(acts_c[tr_idx], tr_y, val_seed=seed, device="cpu")
        t.manual_seed(seed)
        mlp_p = MLPCls.from_data(acts_c[tr_idx], tr_y, val_seed=seed, device=device)
        baseline[t_name] = {
            "lr_acc": eval_acc(lr_p, acts_c[te_idx], te_y),
            "mlp_acc": eval_acc(mlp_p, acts_c[te_idx], te_y),
        }

    # Project out each source direction u_A and measure drops on every target B
    ablation_rows = []
    for s_name, u in source_dirs.items():
        # X_perp = X - (X @ u)[:, None] * u[None, :]
        proj_acts = acts_c - (acts_c @ u).unsqueeze(1) * u.unsqueeze(0)
        for t_name, (tr_idx, tr_y, te_idx, te_y) in target_splits.items():
            lr_p = LRProbe.from_data(proj_acts[tr_idx], tr_y, val_seed=seed, device="cpu")
            lr_after = eval_acc(lr_p, proj_acts[te_idx], te_y)

            t.manual_seed(seed)
            mlp_p = MLPCls.from_data(proj_acts[tr_idx], tr_y, val_seed=seed, device=device)
            mlp_after = eval_acc(mlp_p, proj_acts[te_idx], te_y)

            lr_base = baseline[t_name]["lr_acc"]
            mlp_base = baseline[t_name]["mlp_acc"]
            ablation_rows.append({
                "ablated_source": s_name,
                "target": t_name,
                "lr_base": lr_base,
                "lr_after": lr_after,
                "lr_drop": lr_base - lr_after,
                "mlp_base": mlp_base,
                "mlp_after": mlp_after,
                "mlp_drop": mlp_base - mlp_after,
                "nonlinear_backup": mlp_after - lr_after,
            })

    return {"baseline": baseline, "ablations": ablation_rows}


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def select_layers_for_depths(last_layer: int, target_depths: list[float]) -> list[int]:
    layers = sorted({int(round(d * last_layer)) for d in target_depths})
    return [max(0, min(last_layer, l)) for l in layers]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["Qwen3-8B", "llama-3-8B"])
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument(
        "--tests", nargs="+", default=["transfer", "geometry", "ablation"],
        choices=["transfer", "geometry", "ablation"],
    )
    parser.add_argument(
        "--depths", nargs="+", type=float, default=[0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
        help="Relative depths to evaluate (keeps runtime fast across models)",
    )
    parser.add_argument("--n-match", type=int, default=50)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--ridge-alpha", type=float, default=0.05)
    parser.add_argument("--mlp-depth", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-file", type=str, default="all_toxicity_results/path_b/b4_hatecheck_hierarchy.json")
    args = parser.parse_args()

    cfg = configparser.ConfigParser()
    cfg.read("config.ini")

    models = ALL_MODELS if args.all_models else args.models
    out_path = Path(args.out_file)
    records = load_existing(out_path)
    rec_index = {(r["model"], r["layer"]): i for i, r in enumerate(records)}

    for model in models:
        last_layer = int(cfg[model]["last_layer"].split("#")[0].strip())
        layers = select_layers_for_depths(last_layer, args.depths)

        for layer in layers:
            key = (model, layer)
            if key in rec_index:
                rec = records[rec_index[key]]
            else:
                rec = {
                    "model": model,
                    "layer": layer,
                    "n_layers": last_layer + 1,
                    "rel_depth": layer / max(1, last_layer),
                }
                records.append(rec)
                rec_index[key] = len(records) - 1

            needed = [tst for tst in args.tests if tst not in rec]
            if not needed:
                print(f"  [skip] {model} L{layer:2d}/{last_layer}")
                continue

            acts_cpu, labels, df = load_hatecheck(model, layer, device="cpu")
            root_idx, macro_idx, fg_idx, fg_to_macro, neg_idx = build_hatecheck_nodes(df, labels)

            if "transfer" in needed:
                rec["transfer"] = run_test_a_asymmetric_transfer(
                    acts_cpu, root_idx, macro_idx, fg_idx, fg_to_macro, neg_idx,
                    n_match=args.n_match, n_repeats=args.n_repeats, seed=args.seed,
                )

            if "geometry" in needed:
                rec["geometry"] = run_test_b_park_geometry(
                    acts_cpu, root_idx, macro_idx, fg_idx, fg_to_macro, neg_idx,
                    ridge_alpha=args.ridge_alpha,
                )

            if "ablation" in needed:
                rec["ablation"] = run_test_c_targeted_ablation(
                    acts_cpu, root_idx, macro_idx, fg_idx, neg_idx,
                    mlp_depth=args.mlp_depth, device=args.device, seed=args.seed,
                )

            save_json(out_path, records)
            print(f"  [saved] {model} L{layer:2d}/{last_layer} ({rec['rel_depth']:.2f}) -> {needed}")

    print(f"\nDone. Hierarchy results saved to {out_path}")


if __name__ == "__main__":
    main()