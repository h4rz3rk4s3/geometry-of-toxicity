"""
control_tasks.py — Hewitt & Liang (2019) control tasks, adapted to
sentence-level binary probing.

Idea
----
A control task keeps the inputs (activations) but replaces the label with a
random function of a *surface type* of the input. A probe can only solve it by
memorising type -> label. Selectivity = task accuracy − control accuracy.

For the non-linearity claim the relevant quantity is the *selectivity-adjusted
gain*

    g_sel = (acc_MLP − acc_LR)_task  −  (acc_MLP − acc_LR)_control,

i.e. the part of the MLP's advantage that is not explained by its extra
memorisation capacity. If the MLP beats the LR on toxicity but not more than
it does on the control task, the gain is a capacity effect.

Adapting "type" to sentence-level probing
-----------------------------------------
Hewitt & Liang assign one random label per *word type*. Our probes read the
activation at the final token of a statement, so the default type is the last
word of the statement (punctuation stripped). Other choices are available:

    'last_word'   — default, closest analogue of H&L for last-token probing
    'first_word'  — sanity variant
    'statement'   — every statement is its own type (pure memorisation; test
                    accuracy is chance by construction, so read train accuracy)
    callable      — any text -> hashable function

Control labels are deterministic per type and balanced over types, so the
same type receives the same label in train and test (which is what makes the
control task learnable by memorisation).
"""
from __future__ import annotations

import re
from typing import Callable, Dict, Optional, Sequence, Union

import numpy as np

from decodability import Split, fit_and_score

_WORD = re.compile(r"[\wÀ-ɏ'-]+", re.UNICODE)


def _words(text: str):
    return _WORD.findall(str(text).lower())


TYPE_FUNCTIONS: Dict[str, Callable[[str], object]] = {
    "last_word": lambda s: (_words(s) or [""])[-1],
    "first_word": lambda s: (_words(s) or [""])[0],
    "statement": lambda s: str(s).strip().lower(),
}


def make_control_labels(texts: Sequence[str], labels: Optional[Sequence[int]] = None,
                        type_fn: Union[str, Callable[[str], object]] = "last_word",
                        seed: int = 0) -> tuple:
    """
    Return (control_labels, info). Each surface type receives one random label;
    the fraction of positive *types* matches the positive rate of `labels`
    (0.5 if no labels are given).
    """
    fn = TYPE_FUNCTIONS[type_fn] if isinstance(type_fn, str) else type_fn
    types = [fn(s) for s in texts]
    uniq = sorted(set(types), key=str)
    rate = 0.5 if labels is None else float(np.mean(labels))
    rng = np.random.RandomState(seed)
    n_pos = int(round(rate * len(uniq)))
    pos_types = set(np.array(uniq, dtype=object)[rng.permutation(len(uniq))[:n_pos]].tolist())
    ctrl = np.array([1 if ty in pos_types else 0 for ty in types], dtype=int)
    counts = np.unique(types, return_counts=True)[1] if len(types) else np.array([0])
    info = {
        "type_fn": type_fn if isinstance(type_fn, str) else getattr(type_fn, "__name__", "custom"),
        "n_types": len(uniq),
        "mean_examples_per_type": float(np.mean(counts)),
        "control_positive_rate": float(ctrl.mean()) if len(ctrl) else 0.0,
    }
    if labels is not None:
        # how much of the real label is recoverable from the type alone
        info["agreement_with_task_labels"] = float(np.mean(ctrl == np.asarray(labels)))
    return ctrl, info


def control_split(split: Split, texts_train, texts_val, texts_test, type_fn="last_word",
                  seed: int = 0) -> tuple:
    """
    Build the control-task version of a split (labels assigned over all texts
    jointly). In paper mode (split.val_idx set) the validation texts are a
    subset of the training texts and `texts_val` is ignored.
    """
    if split.val_idx is not None:
        texts_val, y_val = [], np.array([], dtype=int)
    else:
        y_val = split.y_val
    texts = list(texts_train) + list(texts_val) + list(texts_test)
    labels = np.concatenate([split.y_train, y_val, split.y_test])
    ctrl, info = make_control_labels(texts, labels, type_fn, seed)
    n_tr, n_va = len(split.y_train), len(texts_val)
    return split.relabel(ctrl[:n_tr], ctrl[n_tr:n_tr + n_va], ctrl[n_tr + n_va:]), info


def selectivity_report(task_scores: Dict[str, dict], control_scores: Dict[str, dict],
                       linear_name: str, nonlinear_names: Sequence[str]) -> dict:
    """
    Selectivity per probe and selectivity-adjusted gain per MLP capacity.

    Both test and train accuracies are reported for the control task: for the
    'statement' type the control test accuracy is chance by construction, and
    memorisation shows up only in train accuracy.
    """
    sel = {}
    for name in task_scores:
        if name in control_scores:
            sel[name] = {
                "task_test_acc": task_scores[name]["test_acc"],
                "control_test_acc": control_scores[name]["test_acc"],
                "control_train_acc": control_scores[name]["train_acc"],
                "selectivity": task_scores[name]["test_acc"] - control_scores[name]["test_acc"],
            }
    adjusted = {}
    for nl in nonlinear_names:
        if nl in sel and linear_name in sel:
            task_gain = sel[nl]["task_test_acc"] - sel[linear_name]["task_test_acc"]
            ctrl_gain = sel[nl]["control_test_acc"] - sel[linear_name]["control_test_acc"]
            adjusted[nl] = {
                "task_gain": task_gain,
                "control_gain": ctrl_gain,
                "selectivity_adjusted_gain": task_gain - ctrl_gain,
                "control_train_gain": sel[nl]["control_train_acc"] - sel[linear_name]["control_train_acc"],
            }
    adj_vals = [v["selectivity_adjusted_gain"] for v in adjusted.values()]
    return {
        "linear_reference": linear_name,
        "per_probe": sel,
        "per_capacity": adjusted,
        "mean_selectivity_adjusted_gain": float(np.mean(adj_vals)) if adj_vals else None,
    }


def run_control_task(split: Split, texts_train, texts_val, texts_test, fit_fns, linear_name: str,
                     nonlinear_names, task_scores: Dict[str, dict], seeds=(0, 1, 2),
                     type_fn="last_word", label_seed: int = 0) -> dict:
    """Convenience wrapper: build control labels, fit all probes, report selectivity."""
    ctrl, info = control_split(split, texts_train, texts_val, texts_test, type_fn, label_seed)
    control_scores = fit_and_score(fit_fns, ctrl, seeds)
    rep = selectivity_report(task_scores, control_scores, linear_name, nonlinear_names)
    rep["control_labels"] = info
    return rep
