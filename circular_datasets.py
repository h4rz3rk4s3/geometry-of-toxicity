"""
circular_datasets.py — Months / weekdays positive-control datasets built from
the calendar-arithmetic prompts of Engels et al. (2025), "Not All Language
Model Features Are One-Dimensionally Linear" (months_of_year_task.py,
days_of_week_task.py in their replication package).

Prompt and readout
------------------
Engels et al.:  "Let's do some calendar math. {N} months from {start} is"
                "Let's do some days of the week math. {N} days from {start} is"
with N = 1..12 (months) or 1..7 (days). They show that at the final token
("is") the model represents the TARGET (start + N) on a circle. Our
generate_acts.py reads exactly that last token, so all labels are defined on
the target position by default (`variable="start"` is available as a variant).
Do NOT run generate_acts.py with --noperiod on these files.

Labels (binary, balanced, like toxic/non-toxic or true/false)
-------------------------------------------------------------
A circle has no natural binary label, so we use two partitions of it:

  alternating  odd vs. even position (Jan, Mar, May, ... / Mon, Wed, Fri):
               needs many cuts of the circle -> NOT linearly separable in the
               circle plane -> POSITIVE control
  first_half   a contiguous arc (Jan–Jun / Mon–Thu):
               one cut -> linearly separable -> matched NEGATIVE control on
               the very same representation

Months: 6 vs. 6 positions, and every target occurs equally often, so both
tasks are exactly balanced. Days: 7 positions cannot be split evenly
(3 vs. 4), so rows of the 4-position class are subsampled, equally per
position, until the classes have the same size. Because the subsample depends
on the task, every task is written to its own file:

  months_alternating.csv  months_first_half.csv
  days_alternating.csv    days_first_half.csv

Each file has `statement`, `label`, and metadata: template_id, start_idx,
duration, target_idx, answer (the correct month/day; use it to check whether
a model actually solves the task), group (= circle position of the labelled
variable, used by --subspace circle), engels_template (True for their exact
prompt).

Size
----
Engels' grid alone has only 144 (months) / 49 (days) prompts, i.e. ~22 / ~7
test examples, too few for a confidence bound. We therefore add paraphrased
templates (template 0 is Engels' prompt verbatim, including their "One months"
phrasing) and, for days, optionally longer durations. Use
`engels_only=True` for a subset identical to their grid.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

NUMBER_WORDS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine",
                "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen",
                "Seventeen", "Eighteen", "Nineteen", "Twenty", "Twenty-one"]

# {n} = number word (capitalised), {u} = unit ("months"/"month"), {s} = start
MONTH_TEMPLATES = [
    "Let's do some calendar math. {n} months from {s} is",       # Engels et al., verbatim
    "Let's do some calendar math. {n} {u} after {s} is",
    "Here is a calendar question. {n} {u} from {s} is",
    "Calendar arithmetic: {n} {u} from {s} is",
    "Let's count months. Starting in {s}, {n_l} {u} later it is",
    "A quick question about the calendar. {n} {u} after {s} comes",
    "Think about the months of the year. {n} {u} from {s} is",
    "Month puzzle: if it is {s} now, then in {n_l} {u} it will be",
]
DAY_TEMPLATES = [
    "Let's do some days of the week math. {n} {u} from {s} is",  # Engels et al., verbatim
    "Let's do some days of the week math. {n} {u} after {s} is",
    "Here is a question about weekdays. {n} {u} from {s} is",
    "Weekday arithmetic: {n} {u} from {s} is",
    "Let's count days. Starting on {s}, {n_l} {u} later it is",
    "A quick question about the week. {n} {u} after {s} comes",
    "Think about the days of the week. {n} {u} from {s} is",
    "Weekday puzzle: if today is {s}, then in {n_l} {u} it will be",
]


def _unit(base: str, n: int, template_id: int) -> str:
    # Engels' month prompt always says "months" (also "One months"); their day
    # prompt uses "One day". Paraphrases use correct grammar.
    if base == "month" and template_id == 0:
        return "months"
    return base if n == 1 else base + "s"


def generate_prompts(kind: str, durations: Optional[List[int]] = None,
                     engels_only: bool = False, variable: str = "target") -> pd.DataFrame:
    """All (template, start, duration) prompts with circle metadata (no labels yet)."""
    if kind == "months":
        names, templates, base, default_dur = MONTHS, MONTH_TEMPLATES, "month", range(1, 13)
    elif kind == "days":
        names, templates, base, default_dur = DAYS, DAY_TEMPLATES, "day", range(1, 8)
    else:
        raise ValueError(kind)
    durations = list(durations or default_dur)
    if engels_only:
        templates, durations = templates[:1], list(default_dur)
    G = len(names)
    rows = []
    for t_id, tpl in enumerate(templates):
        for s in range(G):
            for n in durations:
                tgt = (s + n) % G
                rows.append({
                    "statement": tpl.format(n=NUMBER_WORDS[n], n_l=NUMBER_WORDS[n].lower(),
                                            u=_unit(base, n, t_id), s=names[s]),
                    "template_id": t_id, "engels_template": t_id == 0,
                    "start_idx": s, "start": names[s], "duration": n,
                    "target_idx": tgt, "answer": names[tgt],
                })
    df = pd.DataFrame(rows)
    df["group"] = df["target_idx"] if variable == "target" else df["start_idx"]
    df["circle_variable"] = variable
    return df


def partition(kind: str, task: str) -> set:
    """Positions with label 1."""
    G = 12 if kind == "months" else 7
    if task == "alternating":
        return {p for p in range(G) if p % 2 == 0}      # months 6/6, days {Mon, Wed, Fri, Sun} 4/3
    if task == "first_half":
        return set(range(G // 2 + (G % 2)))             # months Jan–Jun 6/6, days Mon–Thu 4/3
    raise ValueError(task)


def balance_by_position(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """
    Subsample the larger class so both classes have equal size, removing the
    same number of rows from every circle position of that class (so no
    position is under-represented and the circle stays complete).
    """
    counts = df["label"].value_counts()
    if counts.min() == counts.max():
        return df.reset_index(drop=True)
    big, n_target = counts.idxmax(), counts.min()
    rng = np.random.RandomState(seed)
    big_df = df[df["label"] == big]
    positions = sorted(big_df["group"].unique())
    per = [n_target // len(positions) + (1 if i < n_target % len(positions) else 0)
           for i in range(len(positions))]
    keep = [g.iloc[rng.choice(len(g), k, replace=False)]
            for (_, g), k in zip(big_df.groupby("group"), per)]
    out = pd.concat([df[df["label"] != big]] + keep)
    return out.sort_index().reset_index(drop=True)


def build_task(kind: str, task: str, seed: int = 0, **kw) -> pd.DataFrame:
    df = generate_prompts(kind, **kw)
    pos = partition(kind, task)
    df["label"] = df["group"].isin(pos).astype(int)
    df["task"] = task
    df = balance_by_position(df, seed)
    cols = ["statement", "label", "task", "group", "circle_variable", "template_id",
            "engels_template", "start_idx", "start", "duration", "target_idx", "answer"]
    return df[cols]


def build_all(seed: int = 0, day_durations: Optional[List[int]] = None, engels_only: bool = False,
              variable: str = "target") -> Dict[str, pd.DataFrame]:
    out = {}
    for kind in ("months", "days"):
        kw = {"engels_only": engels_only, "variable": variable}
        if kind == "days" and day_durations:
            kw["durations"] = day_durations
        for task in ("alternating", "first_half"):
            out[f"{kind}_{task}"] = build_task(kind, task, seed, **kw)
    return out
