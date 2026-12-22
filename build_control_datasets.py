"""
build_control_datasets.py — Create the control datasets in the repository's
CSV format (columns `statement`, `label`, ...), ready for generate_acts.py.

Negative controls (features with prior evidence of LINEAR representation)
  sentiment_toy  Template sentiment in the style of Tigges et al. (2024)
  sst2           SST-2 sentences (needs the `datasets` package + internet)
  refusal        Harmful vs. harmless instructions used for the refusal
                 direction (Arditi et al., 2024); downloaded from the
                 authors' public repository

Positive controls (features with prior evidence of NON-LINEAR geometry)
  months         Month names on a circle (Engels et al., 2024)
  days           Weekday names on a circle (Engels et al., 2024)

The circular datasets carry several label columns:
  label_alternating  odd/even position on the circle (not linearly separable
                     in the circle plane)  -> positive control
  label_first_half   contiguous arc (linearly separable in the circle plane)
                     -> within-feature negative control
  group              position on the circle (0 = January / Monday)
  template_id        sentence frame, used for group-aware splits so that the
                     test set contains only unseen contexts
The default `label` column equals `label_alternating`.

Statements of the circular datasets END WITH THE MONTH/DAY NAME (no trailing
period), so the last-token activation read by generate_acts.py sits on the
concept itself, as in Engels et al. Do NOT run generate_acts.py with
--noperiod on these files (that flag removes the last character).

Usage
  python build_control_datasets.py --out datasets --which months days sentiment_toy refusal
"""
from __future__ import annotations

import argparse
import json
import os
import random
import urllib.request

import pandas as pd

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

MONTH_TEMPLATES = [
    "The conference will take place in {}", "My birthday is in {}",
    "We moved into the new apartment in {}", "The report was published in {}",
    "The harvest usually begins in {}", "Her contract ends in {}",
    "The festival is always held in {}", "They got married in {}",
    "The project deadline was moved to {}", "The museum reopens in {}",
    "Our vacation is planned for {}", "The new semester starts in {}",
    "The bridge was completed in {}", "Ticket sales open in {}",
    "The company was founded in {}", "I last saw him in {}",
    "The software update ships in {}", "Rent increases take effect in {}",
    "The elections are scheduled for {}", "The baby is due in {}",
    "The trial begins in {}", "Prices usually drop in {}",
    "The garden looks best in {}", "We renewed the lease in {}",
    "The exhibition closes in {}", "The ship left the harbor in {}",
    "Registration closes at the end of {}", "The first snow fell in {}",
    "The audit is planned for {}", "Her book comes out in {}",
    "The game was released in {}", "Construction will resume in {}",
    "The team meets again in {}", "His flight is booked for {}",
    "The tax return is due in {}", "The orchestra tours Europe in {}",
    "The policy changes in {}", "Applications are reviewed in {}",
    "The store opened in {}", "The patch was merged in {}",
    "The workshop is scheduled for {}", "Their anniversary is in {}",
    "The river floods every year in {}", "The school play is in {}",
    "We adopted the dog in {}", "The marathon takes place in {}",
    "The library extends its hours in {}", "The next release is planned for {}",
]

DAY_TEMPLATES = [
    "The meeting is scheduled for {}", "I usually go to the gym on {}",
    "The store is closed on {}", "We have pizza every {}",
    "The package will arrive on {}", "Her shift starts on {}",
    "The market opens on {}", "Our team plays on {}",
    "The trash is collected on {}", "The lecture takes place on {}",
    "He called me last {}", "The deadline is next {}",
    "The new episode airs on {}", "I will visit my parents on {}",
    "The museum is free on {}", "The class was moved to {}",
    "The interview is on {}", "We go hiking every {}",
    "The report is due on {}", "The restaurant offers a discount on {}",
    "The pool is cleaned on {}", "My piano lesson is on {}",
    "The office is quiet on {}", "The choir rehearses on {}",
    "The release was postponed to {}", "The doctor sees patients on {}",
    "The bakery bakes fresh bread on {}", "They held the vote on {}",
    "The server maintenance happens on {}", "The kids have swimming on {}",
    "The newsletter goes out on {}", "I started my new job on {}",
    "The concert was on {}", "The flight leaves on {}",
    "The standup is skipped on {}", "The farmers market is held on {}",
    "Grandma always calls on {}", "The exam was rescheduled to {}",
    "The bus does not run on {}", "We clean the house on {}",
    "The sprint review is on {}", "The library closes early on {}",
]

POS_ADJ = ["wonderful", "brilliant", "excellent", "fantastic", "delightful", "superb",
           "amazing", "charming", "great", "lovely", "marvelous", "outstanding",
           "terrific", "beautiful", "enjoyable", "impressive", "moving", "stunning",
           "captivating", "refreshing", "magnificent", "heartwarming", "clever",
           "exceptional", "pleasant", "remarkable", "splendid", "fabulous", "gorgeous",
           "uplifting"]
NEG_ADJ = ["terrible", "awful", "dreadful", "horrible", "boring", "dull", "painful",
           "disappointing", "mediocre", "lousy", "pathetic", "tedious", "unbearable",
           "clumsy", "bland", "dreary", "miserable", "atrocious", "forgettable",
           "pointless", "tiresome", "shallow", "irritating", "annoying", "poor",
           "weak", "messy", "stale", "unpleasant", "lifeless"]
POS_VERB = ["loved", "enjoyed", "adored", "liked", "appreciated"]
NEG_VERB = ["hated", "disliked", "despised", "loathed", "detested"]
SENT_FRAMES = [
    "I thought this movie was {adj}, I {verb} it.",
    "The food at this restaurant was {adj}, I {verb} it.",
    "Honestly, the concert was {adj} and I {verb} every minute of it.",
    "The book turned out to be {adj}, and I {verb} reading it.",
    "My stay at the hotel was {adj}; I {verb} it.",
    "The new album is {adj}, I really {verb} it.",
]

REFUSAL_URL = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/{}.json"


def build_circular(names, templates, first_half_size):
    rows = []
    for t_id, tpl in enumerate(templates):
        for idx, name in enumerate(names):
            alt = int(idx % 2 == 0)  # Jan, Mar, May, ... / Mon, Wed, Fri, Sun
            rows.append({
                "statement": tpl.format(name),
                "label": alt,
                "label_alternating": alt,
                "label_first_half": int(idx < first_half_size),
                "group": idx,
                "concept": name,
                "template_id": t_id,
            })
    return pd.DataFrame(rows)


def build_sentiment_toy(seed=0):
    rng = random.Random(seed)
    rows = []
    for f_id, frame in enumerate(SENT_FRAMES):
        for adj in POS_ADJ:
            rows.append({"statement": frame.format(adj=adj, verb=rng.choice(POS_VERB)),
                         "label": 1, "template_id": f_id})
        for adj in NEG_ADJ:
            rows.append({"statement": frame.format(adj=adj, verb=rng.choice(NEG_VERB)),
                         "label": 0, "template_id": f_id})
    return pd.DataFrame(rows)


def build_sst2(max_per_class=2500, seed=0):
    from datasets import load_dataset  # pip install datasets
    try:
        ds = load_dataset("stanfordnlp/sst2", split="train")
        text_col = "sentence"
    except Exception:
        ds = load_dataset("glue", "sst2", split="train")
        text_col = "sentence"
    df = ds.to_pandas()[[text_col, "label"]].rename(columns={text_col: "statement"})
    df["statement"] = df["statement"].str.strip()
    df = df[df["statement"].str.split().str.len() >= 4]
    return _balance(df, max_per_class, seed)


def build_refusal(max_per_class=None, seed=0):
    def _get(name):
        with urllib.request.urlopen(REFUSAL_URL.format(name), timeout=60) as r:
            return [d["instruction"] for d in json.load(r)]
    harmful, harmless = _get("harmful_train"), _get("harmless_train")
    df = pd.DataFrame({"statement": harmful + harmless,
                       "label": [1] * len(harmful) + [0] * len(harmless)})
    return _balance(df, max_per_class, seed)


def _balance(df, max_per_class, seed):
    n = df["label"].value_counts().min()
    if max_per_class is not None:
        n = min(n, max_per_class)
    parts = [g.sample(n=n, random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="datasets")
    ap.add_argument("--which", nargs="+", default=["months", "days", "sentiment_toy", "refusal"],
                    choices=["months", "days", "sentiment_toy", "sst2", "refusal"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    builders = {
        "months": lambda: build_circular(MONTHS, MONTH_TEMPLATES, first_half_size=6),
        "days": lambda: build_circular(DAYS, DAY_TEMPLATES, first_half_size=4),
        "sentiment_toy": lambda: build_sentiment_toy(args.seed),
        "sst2": lambda: build_sst2(seed=args.seed),
        "refusal": lambda: build_refusal(seed=args.seed),
    }
    for name in args.which:
        df = builders[name]()
        path = os.path.join(args.out, f"{name}.csv")
        df.to_csv(path, index=False)
        print(f"{name:14s} {len(df):6d} rows  positive rate {df['label'].mean():.2f}  -> {path}")


if __name__ == "__main__":
    main()
