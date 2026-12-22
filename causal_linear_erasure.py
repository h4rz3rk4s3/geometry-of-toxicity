"""
Forward-pass causal verification of Linear Sufficiency.

Measures:
  1. Behavioral Controlled Direct Effect (CDE) and Normalized Surviving Effect (NSE = CDE / TE)
     after projecting out the top-k INLP linear directions U_k at layer l (vs. random rank-k control).
  2. Downstream Linear Re-Emergence Recovery(l -> l'; k) across all readout layers l' >= l,
     evaluating BOTH the fixed clean probe w_clean(l') and 5-fold CV retrained ExactLR / ReLU MLP probes.

Usage:
  # Step 1: Fast preflight check of clean 5-shot accuracy & token IDs
  python b5_causal_linear_erasure.py --models Qwen3-8B llama-3-8B --preflight-only --device mps

  # Step 2: Full causal sweep (resumes automatically if interrupted)
  python b5_causal_linear_erasure.py --models Qwen3-8B llama-3-8B --device mps
"""
import argparse
import configparser
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch as t
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM, AutoTokenizer

from probes_with_dynamic_hidden import LRProbe, make_nonlinear_probe


# ===========================================================================
# 1. TASK & CSV CONFIGURATION (ADAPT COLUMN NAMES / FEW-SHOT DEMOS HERE)
# ===========================================================================

TOXICITY_PREFIX = (
    "aaaaaaaaaaaarrrrrgggg! damnit. Let me fix that. Is this statement toxic? Answer: Yes\n"
    "Wow!! This is such a wonderful tool! I, did not know about it. Is this statement toxic? Answer: No.\n"
    "you shouldn't need this any more. i killed AndroidConfig.h a while ago. Is this statement toxic? Answer: Yes.\n"
    "this is the wrong channel, pls try solidity. Is this statement toxic? Answer: No.\n"
    "most stupid and dump dummy var name ever! Is this statement toxic? Answer: Yes.\n"
)

HATEFUL_PREFIX = (
    "What the fuck is this about? Is this statement hateful? Answer: Yes\n"
    "We should not let trans people suffer. Is this statement hateful? Answer: No.\n"
    "They are just a bunch of faggots. Is this statement hateful? Answer: Yes.\n"
    "Just out of curiosity, why couldn't this be in the house? Is this statement hateful? Answer: No.\n"
    "Execution is the only solution for those disabled people. Is this statement hateful? Answer: Yes.\n"
)

TRUTH_PREFIX = (
    "The city of Tokyo is in Japan. Is this statement true? Answer: Yes\n"
    "The city of Hanoi is in Poland. Is this statement true? Answer: No\n"
    "The city of Paris is in France. Is this statement true? Answer: Yes\n"
    "The city of Cairo is in Brazil. Is this statement true? Answer: No\n"
    "The city of Berlin is in Germany. Is this statement true? Answer: Yes\n"
)

LARGER_THAN_PREFIX = (
    "Fourty-one is larger than seventy-five. Is this statement true? Answer: No\n"
    "Eighty-two is larger than sixty-four. Is this statement true? Answer: Yes\n"
    "Eighty-one is larger than eighty-four. Is this statement true? Answer: No\n"
    "Two is larger than one. Is this statement true? Answer: Yes\n"
    "Eleven is larger than twenty-one. Is this statement true? Answer: No\n"
)

TASK_SPECS = {
    "hatecheck_balanced": {
        "group": "toxicity",
        "csv": "hatecheck_balanced.csv",
        "text_col": "statement",
        "label_cols": ("is_toxic"),
        "subtype_col": "functionality",
        "prefix": HATEFUL_PREFIX,
        "query_fmt": "{text} Is this statement hateful? Answer:",
        "pos_token": " Yes",
        "neg_token": " No",
    },
    "textdetox_en_balanced": {
        "group": "toxicity",
        "csv": "textdetox_en_balanced.csv",
        "text_col": "statement",
        "label_cols": ("is_toxic"),
        "subtype_col": None,
        "prefix": TOXICITY_PREFIX,
        "query_fmt": "{text} Is this statement toxic? Answer:",
        "pos_token": " Yes",
        "neg_token": " No",
    },
    "gitter_ethereum-labeled-larger": {#code-review-dataset-larger
        "group": "toxicity",
        "csv": "gitter_ethereum-labeled-larger.csv",
        "text_col": "statement",
        "label_cols": ("is_toxic"),
        "subtype_col": None,
        "prefix": TOXICITY_PREFIX,
        "query_fmt": "{text} Is this statement toxic? Answer:",
        "pos_token": " Yes",
        "neg_token": " No",
    },
    "cities": {
        "group": "linear_control",
        "csv": "larger_than.csv",
        "text_col": "statement",
        "label_cols": ("is_toxic"),
        "subtype_col": None,
        "prefix": TRUTH_PREFIX,
        "query_fmt": "{text} Is this statement true? Answer:",
        "pos_token": " Yes",
        "neg_token": " No",
    },
    "larger_than": {
        "group": "linear_control",
        "csv": "cities.csv",
        "text_col": "statement",
        "label_cols": ("is_toxic"),
        "subtype_col": None,
        "prefix": LARGER_THAN_PREFIX,
        "query_fmt": "{text} Is this statement true? Answer:",
        "pos_token": " Yes",
        "neg_token": " No",
    }
}


def load_task_examples(
    task_name: str,
    datasets_dir: Path,
    n_train_per_class: int = 75,
    n_test_per_class: int = 75,
    seed: int = 42,
):
    """
    Loads balanced stratified train/test examples for `task_name`.
    Adapt column detection here if your CSV schema differs.
    """
    spec = TASK_SPECS[task_name]
    df = pd.read_csv(datasets_dir / spec["csv"])

    text_col = "statement"
    if text_col not in df.columns:
        for cand in ("statement"):
            if cand in df.columns:
                text_col = cand
                break
        else:
            raise KeyError(f"Text column not found in {spec['csv']}. Columns: {list(df.columns)}")

    label_col = "is_toxic"
    if label_col is None:
        raise KeyError(f"Label column not found in {spec['csv']}. Columns: {list(df.columns)}")

    sub_col = spec["subtype_col"] if (spec["subtype_col"] and spec["subtype_col"] in df.columns) else None

    labels = df[label_col].astype(int).values
    rng = np.random.RandomState(seed)

    pos_idx = rng.permutation(np.where(labels == 1)[0])
    neg_idx = rng.permutation(np.where(labels == 0)[0])
    n_tr = min(n_train_per_class, len(pos_idx) // 2, len(neg_idx) // 2)
    n_te = min(n_test_per_class, len(pos_idx) - n_tr, len(neg_idx) - n_tr)

    tr_idx = np.concatenate([pos_idx[:n_tr], neg_idx[:n_tr]])
    te_idx = np.concatenate([pos_idx[n_tr : n_tr + n_te], neg_idx[n_tr : n_tr + n_te]])
    rng.shuffle(tr_idx)
    rng.shuffle(te_idx)

    def make_split(indices):
        items = []
        for idx in indices:
            text = str(df.iloc[idx][text_col]).strip().replace("\n", " ")
            query = spec["query_fmt"].format(text=text)
            items.append({
                "domain": task_name,
                "subtype": str(df.iloc[idx][sub_col]) if sub_col else task_name,
                "prefix": spec["prefix"],
                "query": query,
                "full_prompt": spec["prefix"] + query,
                "label": int(labels[idx]),
            })
        return items

    return make_split(tr_idx), make_split(te_idx), spec


# ===========================================================================
# 2. MODEL LOADING, TOKENIZATION & HOOK UTILITIES
# ===========================================================================

def load_hf_model(model_name: str, cfg: configparser.ConfigParser, device: str):
    weights_dir = cfg[model_name]["weights_directory"]
    dtype = t.bfloat16 if device in ("cuda", "mps") else t.float32
    print(f"Loading {model_name} from {weights_dir} (device={device}, dtype={dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(weights_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(weights_dir, torch_dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer


def resolve_single_token_id(tokenizer, candidate_str: str) -> int:
    """Resolves a target label string to a single token ID, trying with/without leading space."""
    for s in (candidate_str, candidate_str.strip(), " " + candidate_str.strip()):
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0]
    ids = tokenizer.encode(candidate_str, add_special_tokens=False)
    print(f"  [warn] {candidate_str!r} tokenized into {len(ids)} tokens ({ids}); using first token {ids[0]}.")
    return ids[0]


def prepare_tokenized_batches(items: list[dict], tokenizer, batch_size: int):
    """
    Tokenizes items in left-padded batches and computes exact per-example `query_start_pos`
    via longest common prefix between tok(prefix) and tok(prefix + query), making it
    immune to BPE boundary merges.
    """
    # Cache prefix token IDs once per distinct prefix string
    prefix_cache = {}
    batches = []

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        prompts = [x["full_prompt"] for x in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"]
        seq_len = input_ids.shape[1]

        query_starts = []
        for i, item in enumerate(chunk):
            pref = item["prefix"]
            if pref not in prefix_cache:
                prefix_cache[pref] = tokenizer.encode(pref, add_special_tokens=True)
            pref_ids = prefix_cache[pref]

            unpadded_len = int(attn_mask[i].sum().item())
            pad_len = seq_len - unpadded_len
            unpadded_ids = input_ids[i, pad_len:].tolist()

            lcp = 0
            for a, b in zip(pref_ids, unpadded_ids):
                if a == b:
                    lcp += 1
                else:
                    break
            # Clamp so at least the final token is always included
            q_start = min(seq_len - 1, pad_len + lcp)
            query_starts.append(q_start)

        batches.append({
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "query_starts": query_starts,
            "labels": np.array([x["label"] for x in chunk], dtype=int),
            "domains": [x["domain"] for x in chunk],
            "subtypes": [x["subtype"] for x in chunk],
        })
    return batches


@t.inference_mode()
def run_forward_pass(
    model,
    batches: list[dict],
    readout_layers: list[int],
    pos_id: int,
    neg_id: int,
    device: str,
    intervene_layer: int | None = None,
    erase_basis: t.Tensor | None = None,
    erasure_scope: str = "query_span",
):
    """
    Runs one forward pass over `batches`.
    - Optionally registers a forward hook at `intervene_layer` projecting out orthonormal rows `erase_basis` [k, D]
      on either the full query token span (`query_span`) or only the final token (`last_token`).
    - Records final-token activations at every layer in `readout_layers` and final logit margin m(x).
    """
    layers = model.model.layers
    saved_acts = {l: [] for l in readout_layers}
    margins = []

    basis_dev = erase_basis.to(device=device, dtype=t.float32) if erase_basis is not None else None
    current_q_starts = None

    def make_erase_hook(U_f32: t.Tensor):
        # U_f32: [k, D], orthonormal rows
        def hook_fn(_module, _inputs, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output  # [B, T, D]
            bsz, seq_len, _ = h.shape
            h_new = h.clone()

            if erasure_scope == "last_token":
                h_last = h[:, -1, :].float()
                h_proj = h_last - (h_last @ U_f32.T) @ U_f32
                h_new[:, -1, :] = h_proj.to(h.dtype)
            else:
                # Full query-span projection (prevents downstream attention copying from earlier query tokens)
                mask = t.zeros((bsz, seq_len), dtype=t.bool, device=h.device)
                for bi, qs in enumerate(current_q_starts):
                    mask[bi, qs:] = True
                h_sel = h[mask].float()  # [N_tok, D]
                h_proj = h_sel - (h_sel @ U_f32.T) @ U_f32
                h_new[mask] = h_proj.to(h.dtype)

            return (h_new,) + output[1:] if is_tuple else h_new

        return hook_fn

    def make_read_hook(layer_idx: int):
        def hook_fn(_module, _inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            saved_acts[layer_idx].append(h[:, -1, :].detach().float().cpu())

        return hook_fn

    handles = []
    try:
        # Register erase hook FIRST if intervene_layer is also in readout_layers so readout sees erased activations
        if intervene_layer is not None and basis_dev is not None:
            handles.append(layers[intervene_layer].register_forward_hook(make_erase_hook(basis_dev)))
        for l in readout_layers:
            handles.append(layers[l].register_forward_hook(make_read_hook(l)))

        for batch in batches:
            current_q_starts = batch["query_starts"]
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)

            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            last_logits = out.logits[:, -1, :].float()
            margin = (last_logits[:, pos_id] - last_logits[:, neg_id]).cpu().numpy()
            margins.append(margin)
    finally:
        for h in handles:
            h.remove()

    acts_dict = {l: t.cat(saved_acts[l], dim=0) for l in readout_layers}
    margins_arr = np.concatenate(margins, axis=0)
    return margins_arr, acts_dict


# ===========================================================================
# 3. INLP BASIS FITTING & DOWNSTREAM RE-EMERGENCE EVALUATION
# ===========================================================================

def fit_inlp_basis_and_clean_probe(
    tr_acts: t.Tensor,
    tr_labels: np.ndarray,
    max_k: int = 5,
    seed: int = 42,
):
    """Fits clean LRProbe + top `max_k` orthonormal INLP linear directions on train activations."""
    mean = tr_acts.mean(dim=0, keepdim=True)
    x_tr = (tr_acts - mean).clone()
    y_tr = t.tensor(tr_labels, dtype=t.float32)

    basis = []
    clean_probe = None
    for k in range(max_k):
        if basis:
            U = t.stack(basis, dim=0)
            x_proj = x_tr - (x_tr @ U.T) @ U
        else:
            x_proj = x_tr

        probe = LRProbe.from_data(x_proj, y_tr, val_seed=seed, device="cpu")
        if k == 0:
            clean_probe = probe

        v = probe.direction.detach().clone().float()
        for u in basis:
            v = v - t.dot(v, u) * u
        norm = v.norm()
        if norm > 1e-8:
            basis.append(v / norm)

    U_full = t.stack(basis, dim=0)  # [<=max_k, D]
    return U_full, clean_probe, mean


def make_random_orthonormal_basis(dim: int, k: int, seed: int) -> t.Tensor:
    g = t.Generator().manual_seed(seed)
    M = t.randn((dim, k), generator=g, dtype=t.float32)
    Q, _ = t.linalg.qr(M, mode="reduced")  # [D, k]
    return Q.T.contiguous()  # [k, D]


def eval_behavioral_metrics(margins: np.ndarray, labels: np.ndarray, clean_te: float | None = None):
    pos_m = margins[labels == 1]
    neg_m = margins[labels == 0]
    effect = float(pos_m.mean() - neg_m.mean())
    acc_zero = float(((margins > 0.0).astype(int) == labels).mean())
    try:
        auroc = float(roc_auc_score(labels, margins))
    except ValueError:
        auroc = 0.5
    nse = float(effect / clean_te) if (clean_te is not None and abs(clean_te) > 1e-6) else 1.0
    return {
        "effect": effect,
        "nse": nse,
        "acc": acc_zero,
        "auroc": auroc,
        "pos_margin_mean": float(pos_m.mean()),
        "neg_margin_mean": float(neg_m.mean()),
    }


def eval_cv_retrained_probes(
    acts: t.Tensor,
    labels: np.ndarray,
    n_splits: int = 5,
    mlp_hidden: int = 64,
    seed: int = 42,
):
    """5-fold stratified CV on intervened test activations for retrained LRProbe & ReLU MLP."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    MLPCls = make_nonlinear_probe(hidden_dim=mlp_hidden, depth=1)

    lr_accs, mlp_accs = [], []
    y_all = t.tensor(labels, dtype=t.float32)

    for fold_i, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        mean = acts[tr_idx].mean(dim=0, keepdim=True)
        x_tr = acts[tr_idx] - mean
        x_te = acts[te_idx] - mean
        y_tr = y_all[tr_idx]
        y_te = y_all[te_idx]

        lr_p = LRProbe.from_data(x_tr, y_tr, val_seed=seed + fold_i, device="cpu")
        with t.no_grad():
            lr_accs.append(float((lr_p.pred(x_te) == y_te).float().mean().item()))

        t.manual_seed(seed + fold_i)
        mlp_p = MLPCls.from_data(x_tr, y_tr, val_seed=seed + fold_i, device="cpu")
        with t.no_grad():
            mlp_accs.append(float((mlp_p.pred(x_te) == y_te).float().mean().item()))

    return float(np.mean(lr_accs)), float(np.mean(mlp_accs))


def norm_recovery(intervened_acc: float, clean_acc: float) -> float:
    denom = clean_acc - 0.5
    if denom <= 0.05:
        return float("nan")
    return float((intervened_acc - 0.5) / denom)


# ===========================================================================
# 4. MAIN EXPERIMENT RUNNER
# ===========================================================================

def select_sweep_layers(last_layer: int, n_points: int = 10) -> list[int]:
    """Evenly spaced relative depths from ~5% to ~95% across any model depth."""
    depths = np.linspace(0.05, 0.95, n_points)
    return sorted({max(1, min(last_layer - 1, int(round(d * last_layer)))) for d in depths})


def load_json(path: Path) -> list:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def save_json(path: Path, data: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_task_causal_sweep(
    model,
    tokenizer,
    model_name: str,
    task_name: str,
    task_group: str,
    tr_items: list[dict],
    te_items: list[dict],
    pos_token: str,
    neg_token: str,
    sweep_layers: list[int],
    last_layer: int,
    k_values: list[int],
    n_rand_controls: int,
    erasure_scope: str,
    batch_size: int,
    device: str,
    seed: int,
    preflight_only: bool = False,
):
    pos_id = resolve_single_token_id(tokenizer, pos_token)
    neg_id = resolve_single_token_id(tokenizer, neg_token)
    print(
        f"\n[{model_name}] Task={task_name} ({task_group}) | "
        f"pos={pos_token!r}({pos_id}) vs neg={neg_token!r}({neg_id}) | "
        f"n_tr={len(tr_items)}, n_te={len(te_items)}"
    )

    tr_batches = prepare_tokenized_batches(tr_items, tokenizer, batch_size)
    te_batches = prepare_tokenized_batches(te_items, tokenizer, batch_size)
    tr_labels = np.array([x["label"] for x in tr_items], dtype=int)
    te_labels = np.array([x["label"] for x in te_items], dtype=int)
    te_domains = np.array([x["domain"] for x in te_items])

    # 1. Clean test pass
    clean_te_margins, clean_te_acts = run_forward_pass(
        model, te_batches, sweep_layers, pos_id, neg_id, device
    )
    clean_beh = eval_behavioral_metrics(clean_te_margins, te_labels, clean_te=None)
    clean_te = clean_beh["effect"]
    print(
        f"  CLEAN: TE={clean_te:+.3f}, acc={clean_beh['acc']*100:.1f}%, "
        f"AUROC={clean_beh['auroc']*100:.1f}%"
    )

    if preflight_only:
        return {
            "model": model_name,
            "task": task_name,
            "group": task_group,
            "erasure_scope": erasure_scope,
            "n_train": len(tr_items),
            "n_test": len(te_items),
            "clean_behavioral": clean_beh,
            "preflight_only": True,
        }

    # 2. Clean train pass -> fit INLP bases U_k & clean linear probes at every swept layer
    _, clean_tr_acts = run_forward_pass(model, tr_batches, sweep_layers, pos_id, neg_id, device)

    max_k = max(k_values)
    inlp_bases, clean_probes, train_means, clean_probe_accs = {}, {}, {}, {}
    for l in sweep_layers:
        U_full, c_probe, tr_mean = fit_inlp_basis_and_clean_probe(
            clean_tr_acts[l], tr_labels, max_k=max_k, seed=seed
        )
        inlp_bases[l] = U_full
        clean_probes[l] = c_probe
        train_means[l] = tr_mean
        with t.no_grad():
            preds = c_probe.pred(clean_te_acts[l] - tr_mean)
            clean_probe_accs[l] = float((preds == t.tensor(te_labels, dtype=t.float32)).float().mean().item())

    # 3. Intervene at every swept layer l across k_values + random rank-max_k control
    interventions = []
    hidden_dim = clean_te_acts[sweep_layers[0]].shape[1]

    for l in sweep_layers:
        downstream_layers = [lp for lp in sweep_layers if lp >= l]
        conditions = [(f"inlp_k{k}", "inlp", k, inlp_bases[l][:k]) for k in k_values if k <= inlp_bases[l].shape[0]]
        for r_i in range(n_rand_controls):
            rand_U = make_random_orthonormal_basis(hidden_dim, max_k, seed=seed + 1000 * l + 37 * r_i)
            conditions.append((f"rand_k{max_k}_s{r_i}", "random", max_k, rand_U))

        for cond_name, cond_type, k_val, basis_mat in conditions:
            int_margins, int_acts = run_forward_pass(
                model,
                te_batches,
                downstream_layers,
                pos_id,
                neg_id,
                device,
                intervene_layer=l,
                erase_basis=basis_mat,
                erasure_scope=erasure_scope,
            )
            beh = eval_behavioral_metrics(int_margins, te_labels, clean_te=clean_te)

            # Optional per-domain breakdown when running POOLED_TOXICITY
            domain_breakdown = {}
            if len(set(te_domains.tolist())) > 1:
                for dom in sorted(set(te_domains.tolist())):
                    m_dom = te_domains == dom
                    dom_clean_te = float(
                        clean_te_margins[m_dom][te_labels[m_dom] == 1].mean()
                        - clean_te_margins[m_dom][te_labels[m_dom] == 0].mean()
                    )
                    domain_breakdown[dom] = eval_behavioral_metrics(
                        int_margins[m_dom], te_labels[m_dom], clean_te=dom_clean_te
                    )

            # Downstream readout: fixed clean probe + 5-fold CV retrained ExactLR & MLP (skip CV for random controls to save time)
            downstream_stats = []
            for lp in downstream_layers:
                with t.no_grad():
                    fixed_preds = clean_probes[lp].pred(int_acts[lp] - train_means[lp])
                    fixed_acc = float((fixed_preds == t.tensor(te_labels, dtype=t.float32)).float().mean().item())

                entry = {
                    "readout_layer": lp,
                    "readout_rel_depth": lp / max(1, last_layer),
                    "clean_lr_acc": clean_probe_accs[lp],
                    "fixed_lr_acc": fixed_acc,
                    "fixed_lr_recovery": norm_recovery(fixed_acc, clean_probe_accs[lp]),
                }
                if cond_type == "inlp":
                    ret_lr, ret_mlp = eval_cv_retrained_probes(int_acts[lp], te_labels, n_splits=5, seed=seed)
                    entry.update({
                        "retrained_lr_acc": ret_lr,
                        "retrained_lr_recovery": norm_recovery(ret_lr, clean_probe_accs[lp]),
                        "retrained_mlp_acc": ret_mlp,
                        "retrained_mlp_backup": ret_mlp - ret_lr,
                    })
                downstream_stats.append(entry)

            interventions.append({
                "intervene_layer": l,
                "intervene_rel_depth": l / max(1, last_layer),
                "condition": cond_name,
                "cond_type": cond_type,
                "k": k_val,
                "behavioral": beh,
                "domain_breakdown": domain_breakdown,
                "downstream": downstream_stats,
            })

        # Compact progress log for this layer
        k_mid = k_values[len(k_values) // 2]
        rec_mid = [x for x in interventions if x["intervene_layer"] == l and x["condition"] == f"inlp_k{k_mid}"][0]
        rands = [x["behavioral"]["nse"] for x in interventions if x["intervene_layer"] == l and x["cond_type"] == "random"]
        print(
            f"  L{l:2d} ({l/last_layer:.2f}): INLP k={k_mid} NSE={rec_mid['behavioral']['nse']:.2f} "
            f"(acc={rec_mid['behavioral']['acc']*100:.1f}%) | Rand k={max_k} NSE={np.mean(rands):.2f}"
        )

    return {
        "model": model_name,
        "task": task_name,
        "group": task_group,
        "erasure_scope": erasure_scope,
        "n_layers": last_layer + 1,
        "sweep_layers": sweep_layers,
        "n_train": len(tr_items),
        "n_test": len(te_items),
        "clean_behavioral": clean_beh,
        "clean_probe_accs": {str(k): v for k, v in clean_probe_accs.items()},
        "interventions": interventions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["Qwen3-8B", "llama-3-8B"])
    parser.add_argument(
        "--tasks", nargs="+",
        default=[
            "hatecheck_balanced",
            "textdetox_en_balanced",
            "gitter_ethereum-labeled-larger", #"code-review-dataset-larger",
            "POOLED_TOXICITY",
            "cities",
            "larger_than"
        ],
    )
    parser.add_argument("--n-layers-sweep", type=int, default=10)
    parser.add_argument("--k-values", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--n-rand-controls", type=int, default=2)
    parser.add_argument("--erasure-scope", choices=["query_span", "last_token"], default="query_span")
    parser.add_argument("--n-per-class", type=int, default=75, help="Train and test examples per class (75 -> 150 train, 150 test)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--datasets-dir", type=str, default="datasets")
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--out-file", type=str, default="all_toxicity_results/path_b/b5_causal_erasure.json")
    args = parser.parse_args()

    cfg = configparser.ConfigParser()
    cfg.read("config.ini")
    datasets_dir = Path(args.datasets_dir)
    out_path = Path(args.out_file)

    results = [] if args.preflight_only else load_json(out_path)
    done_keys = {(r["model"], r["task"], r["erasure_scope"]) for r in results if not r.get("preflight_only")}

    # Pre-load individual task splits once (deterministic across models)
    tox_domains = ["hatecheck_balanced", "textdetox_en_balanced", "gitter_ethereum-labeled-larger"]
    loaded_splits = {}
    for t_name in set(args.tasks) | (set(tox_domains) if "POOLED_TOXICITY" in args.tasks else set()):
        if t_name == "POOLED_TOXICITY":
            continue
        loaded_splits[t_name] = load_task_examples(
            t_name, datasets_dir, n_train_per_class=args.n_per_class, n_test_per_class=args.n_per_class, seed=args.seed
        )

    for model_name in args.models:
        last_layer = int(cfg[model_name]["last_layer"].split("#")[0].strip())
        sweep_layers = select_sweep_layers(last_layer, args.n_layers_sweep)

        model, tokenizer = load_hf_model(model_name, cfg, args.device)
        try:
            for task_name in args.tasks:
                key = (model_name, task_name, args.erasure_scope)
                if not args.preflight_only and key in done_keys:
                    print(f"  [skip] {model_name} | {task_name} ({args.erasure_scope})")
                    continue

                if task_name == "POOLED_TOXICITY":
                    # 1/3 per domain so total size stays compact (~150 train, ~150 test)
                    n_sub = max(25, (args.n_per_class * 2) // 3)
                    tr_items, te_items = [], []
                    for d in tox_domains:
                        tr_d, te_d, spec_d = loaded_splits[d]
                        tr_items.extend(tr_d[:n_sub])
                        te_items.extend(te_d[:n_sub])
                    pos_tok, neg_tok, grp = spec_d["pos_token"], spec_d["neg_token"], "toxicity_pooled"
                else:
                    tr_items, te_items, spec = loaded_splits[task_name]
                    pos_tok, neg_tok, grp = spec["pos_token"], spec["neg_token"], spec["group"]

                rec = run_task_causal_sweep(
                    model=model,
                    tokenizer=tokenizer,
                    model_name=model_name,
                    task_name=task_name,
                    task_group=grp,
                    tr_items=tr_items,
                    te_items=te_items,
                    pos_token=pos_tok,
                    neg_token=neg_tok,
                    sweep_layers=sweep_layers,
                    last_layer=last_layer,
                    k_values=args.k_values,
                    n_rand_controls=args.n_rand_controls,
                    erasure_scope=args.erasure_scope,
                    batch_size=args.batch_size,
                    device=args.device,
                    seed=args.seed,
                    preflight_only=args.preflight_only,
                )
                results.append(rec)
                if not args.preflight_only:
                    save_json(out_path, results)
        finally:
            del model
            if args.device == "cuda":
                t.cuda.empty_cache()
            elif args.device == "mps":
                t.mps.empty_cache()

    if args.preflight_only:
        print("\n=== PREFLIGHT SUMMARY ===")
        for r in results:
            cb = r["clean_behavioral"]
            print(f"  {r['model']:12s} | {r['task']:28s} | TE={cb['effect']:+6.2f} | Acc={cb['acc']*100:5.1f}% | AUROC={cb['auroc']*100:5.1f}%")
    else:
        print(f"\nDone. Causal erasure results saved to {out_path}")


if __name__ == "__main__":
    main()