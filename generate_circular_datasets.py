"""
generate_circular_datasets.py — Generate binary-labeled circular & XOR control
datasets based on Engels et al. (ICLR 2025) for non-linear probing evaluation.

All prompts end on the token immediately preceding the target answer (matching
`before_c_token` in Engels et al. and last-token extraction in `generate_acts.py`).
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT_DIR = Path("datasets")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

NUMBERS = [
    "Zero", "One", "Two", "Three", "Four", "Five", "Six",
    "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve",
]

# 10 calendar-math templates (Group A: direct Engels-style arithmetic)
MATH_TEMPLATES = [
    "Let's do some calendar math. {num} months from {start} is",
    "Calendar arithmetic: {num} months after {start} is",
    "Counting forward on the calendar, {num} months after {start} is",
    "Starting in {start}, advancing by {num_l} months brings us to",
    "If you count {num_l} months forward from {start}, the month is",
    "Going forward {num_l} months from {start} lands on",
    "Add {num_l} months to {start} and you get",
    "On the calendar, {num_l} months following {start} is",
    "Moving ahead {num_l} months from {start} reaches",
    "In calendar math, {num_l} months past {start} is",
]

# 10 contextual/applied templates (Group B: cross-dataset transfer partner)
CONTEXT_TEMPLATES = [
    "The project begins in {start} and lasts {num_l} months, so it concludes in",
    "If a subscription starts in {start} and renews {num_l} months later, the renewal month is",
    "A warranty issued in {start} that runs for {num_l} months expires in",
    "An event scheduled {num_l} months after {start} will take place in",
    "If a lease begins in {start} for a term of {num_l} months, it ends in",
    "A report published {num_l} months after the {start} issue comes out in",
    "If planting happens in {start} and harvest is {num_l} months later, harvest is in",
    "A course starting in {start} and running {num_l} months finishes in",
    "If the first milestone is in {start} and the next is {num_l} months later, it falls in",
    "A shipment departing in {start} with a {num_l}-month transit arrives in",
]

# 10 templates for Pair-XOR (two months mentioned; no explicit comparison asked)
PAIR_TEMPLATES = [
    "The first conference is in {m1} and the second conference is in {m2}.",
    "We visited the site in {m1} and returned again in {m2}.",
    "Phase one starts in {m1}, while phase two starts in {m2}.",
    "The audit covers {m1} as well as {m2}.",
    "She was born in {m1} and her brother was born in {m2}.",
    "Our office closes for maintenance in {m1} and again in {m2}.",
    "The release notes were drafted in {m1} and finalized in {m2}.",
    "Flights were booked for {m1} and also for {m2}.",
    "Peak rainfall occurred in {m1} and once more in {m2}.",
    "The two committee meetings take place in {m1} and {m2}.",
]

# Label functions on target month index c in 0..11 (0=Jan .. 11=Dec)
WINTER_SUMMER = {11, 0, 1, 5, 6, 7}  # Dec, Jan, Feb, Jun, Jul, Aug -> label 1


def build_single_month_df(templates: list[str], label_mode: str, seed: int = 42) -> pd.DataFrame:
    rows = []
    for t_idx, tmpl in enumerate(templates):
        for start_idx in range(12):
            for offset in range(1, 13):
                target_idx = (start_idx + offset) % 12
                num_word = NUMBERS[offset]
                stmt = tmpl.format(
                    num=num_word,
                    num_l=num_word.lower(),
                    start=MONTHS[start_idx],
                )
                if label_mode == "circular_xor":
                    label = 1 if target_idx in WINTER_SUMMER else 0
                elif label_mode == "even_odd":
                    label = 1 if (target_idx % 2 == 0) else 0
                else:
                    raise ValueError(f"Unknown label_mode: {label_mode}")

                rows.append({
                    "statement": stmt,
                    "label": label,
                    "start_month": MONTHS[start_idx],
                    "offset": offset,
                    "target_month": MONTHS[target_idx],
                    "target_idx": target_idx,
                    "template_id": t_idx,
                })

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    assert df["label"].value_counts().nunique() == 1, "Dataset must be exactly 50/50 balanced!"
    return df


def build_pair_xor_df(templates: list[str], seed: int = 42) -> pd.DataFrame:
    rows = []
    for t_idx, tmpl in enumerate(templates):
        for m1 in range(12):
            for m2 in range(12):
                half1 = 0 if m1 < 6 else 1  # Jan-Jun vs Jul-Dec
                half2 = 0 if m2 < 6 else 1
                # Label 1 iff both in same half (XNOR / XOR parity)
                label = 1 if (half1 == half2) else 0
                rows.append({
                    "statement": tmpl.format(m1=MONTHS[m1], m2=MONTHS[m2]),
                    "label": label,
                    "month_1": MONTHS[m1],
                    "month_2": MONTHS[m2],
                    "template_id": t_idx,
                })

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    assert df["label"].value_counts().nunique() == 1, "Dataset must be exactly 50/50 balanced!"
    return df


if __name__ == "__main__":
    datasets = {
        "months_circular_xor_math": build_single_month_df(MATH_TEMPLATES, "circular_xor"),
        "months_circular_xor_context": build_single_month_df(CONTEXT_TEMPLATES, "circular_xor"),
        "months_even_odd_math": build_single_month_df(MATH_TEMPLATES, "even_odd"),
        "months_pair_xor": build_pair_xor_df(PAIR_TEMPLATES),
    }
    for name, df in datasets.items():
        path = OUT_DIR / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"Saved {path} | n={len(df)} | pos_rate={df['label'].mean():.2f}")