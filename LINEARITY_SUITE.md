# Linearity suite: ε-linear decodability, controls, and MDL

These additions to the replication package test whether the MLP-over-LR gain
reflects decodable non-linear structure or a property of the probes. They
follow the protocol of `generalization_final.ipynb` (section 2), so the
paper's NL_mean / NL_C are reproduced and extended rather than replaced.

| File | What it adds |
|---|---|
| `probe_adapters.py` | A shared fit/predict interface for all probes and a convex, tuned logistic-regression baseline (`SklearnLRProbe`) |
| `decodability.py` | The notebook's split, ε-linear decodability (certified lower bound on the gap, per pair and pooled), McNemar / bootstrap / Wilcoxon tests, BH/Holm correction, NL_mean, NL_C |
| `control_tasks.py` | Hewitt & Liang (2019) control tasks and the selectivity-adjusted gain |
| `mdl_probing.py` | Voita & Titov (2020) online-code MDL and the MDL gain in bits |
| `planted_structure.py` | Planted linear/XOR/band/radial labels on real activations, used to measure sensitivity and specificity |
| `positive_controls.py` | The circular-feature positive control (Engels et al., 2024): circle-plane identification and a cyclic-order check |
| `build_control_datasets.py` | Builds `months`, `days`, `sentiment_toy`, `refusal` and (optionally) `sst2` as CSVs |
| `run_linearity_suite.py` | Command-line runner (`features`, `planted`, `summarize`) |
| `check_probe_convergence.py` | Audits the probes you have already trained, from `training_info` in the notebook's results JSON |
| `tests/` | 18 synthetic tests with known ground truth (`python -m pytest tests -q`) |

`probes_with_dynamic_hidden.py`, `utils.py` and the notebook are unchanged.

## 1. Formal statement for the paper

> **Definition (ε-linear decodability).** Let $R_\ell$ be the residual-stream
> activation at layer $\ell$ and $Y\in\{0,1\}$ the feature label on an evaluation
> distribution $\mathcal D$. Let $A^*_\ell=\sup_f P_{\mathcal D}(f(R_\ell)=Y)$ be the
> Bayes accuracy, and let $L$ be a linear probing procedure that maps a training
> sample $S$ to a linear classifier $L(S)$. The *linear gap* is
> $\Delta_\ell(L)=A^*_\ell-A(L(S))$. The feature is *ε-linearly decodable* at $\ell$
> if $\Delta_\ell(L)\le\varepsilon$.
>
> **Proposition.** For any classifier $h$ trained and selected without access
> to the test set, $A(h)\le A^*_\ell$. Hence $\Delta_\ell(L)\ge A(h)-A(L(S))=:\gamma$.
> If $\gamma_{\mathrm{LCB}}$ is a one-sided $(1-\alpha)$ lower confidence bound
> on $\gamma$, then rejecting ε-linear decodability whenever
> $\gamma_{\mathrm{LCB}}>\varepsilon$ has type-I error at most $\alpha$
> (asymptotically, for the paired bootstrap).

The proposition holds per evaluation distribution, so it covers the cross-dataset
pairs too (training on HateCheck, testing on TextDetox). State these
qualifications alongside it:

1. The gap is defined relative to the linear *procedure*, not the
   population-optimal hyperplane. The suite therefore also uses the strongest
   linear procedure we have: a convex logistic regression with an intercept,
   solved by L-BFGS, with C tuned on validation data (`SklearnLRProbe`).
2. Both probes are selected on **validation** data. Here that is the 20 %
   early-stopping split every probe holds out internally, so no extra data is
   taken from training.
3. The bound is conservative, since it misses $A^*-A(h)$. It certifies that
   linear methods *miss decodable signal*, not that the model *uses* it.

## 2. How the runner maps onto `generalization_final.ipynb`

| Notebook | Runner |
|---|---|
| `DataManager.add_dataset(split=0.85, seed=42)`: random 85/15 per dataset | `datamanager_split_mask`, bit-identical (tested), so the test sets are the paper's |
| probe-internal stratified 80/20 early-stopping split (`_split`, val_seed 42) | `es_holdout_indices`, bit-identical (tested). This split also selects the best linear and the best MLP. `SklearnLRProbe` trains on the same 80 % and tunes C on the same 20 % |
| `TRAIN_MEDLEYS` × `VAL_DATASETS`: in-medley → 15 % test part, otherwise the full dataset | `--medleys` × `--eval_datasets`: identical. Example-set keys `ds:test` / `ds:full` |
| label `is_toxic` | `--label_column auto`: `is_toxic` if present, else `label` (truthfulness) |
| `compute_scores`: accuracy per hidden dim averaged over all (medley, eval) pairs, minus the LR mean | `analysis.pooled.sweep_vs_reference`, identical (tested) |
| one run, global seed 42 | `--seeds 0 1 2` (per-seed accuracies are stored) |
| per-dataset centring in `collect_acts` | same, but `--acts_dir` replaces the hard-coded path |

Feature groups from the notebook's analysis cell, as runner arguments:

```bash
--group general       --medleys hatecheck_balanced textdetox_en_balanced
--group multilingual  --medleys textdetox_de_Balanced textdetox_it_balanced textdetox_fr_balanced textdetox_es_balanced
--group software      --medleys code-review-dataset-larger gitter_ethereum-labeled-larger
--group truth         --medleys cities neg_cities sp_en_trans neg_sp_en_trans larger_than smaller_than companies_true_false
```

## 3. Workflow

```bash
# 0. audit the probes you already trained (no retraining, seconds)
python check_probe_convergence.py --results \
  all_toxicity_results/experimental_outputs/generalization_results_capacity_sweep_toxic_with_early_stopping.json

# 1. control datasets + activations (do NOT pass --noperiod for months/days)
python build_control_datasets.py --out datasets --which months days sentiment_toy refusal
python generate_acts.py --layers -1 --datasets months days sentiment_toy refusal --device cuda:0

# 2. main feature groups: certified gap + control tasks + MDL
python run_linearity_suite.py features --model Qwen3-4B --layers -1 --group general \
    --medleys hatecheck_balanced textdetox_en_balanced --tests decodability controls mdl \
    --acts_dir data/acts --device cuda:0 --out results/lin_qwen3-4b.jsonl

# 3. negative controls (expect: no certified gap)
python run_linearity_suite.py features --model Qwen3-4B --layers -1 --group sentiment \
    --medleys sentiment_toy --out results/controls.jsonl
python run_linearity_suite.py features --model Qwen3-4B --layers -1 --group refusal \
    --medleys refusal --out results/controls.jsonl

# 4. positive control (months, unseen templates in test, circle plane) and its
#    matched within-circle negative control (contiguous arc)
for LAB in label_alternating label_first_half; do
  python run_linearity_suite.py features --model Qwen3-4B --layers -1 --group months_$LAB \
      --medleys months --label_column $LAB --split_mode grouped --group_split_column template_id \
      --subspace circle --mlp_lr 1e-3 --mlp_max_epochs 300 --out results/controls.jsonl
done
#    and once with --subspace none (see caveat 5.3)

# 5. planted structure on real activations (+ XOR dose-response)
python run_linearity_suite.py planted --model Qwen3-4B --layers 0 9 18 27 35 \
    --dataset hatecheck_balanced --xor_quantiles 0.5 0.7 0.85 0.95 --task_seeds 0 1 2 \
    --out results/planted_qwen3-4b.jsonl

# 6. tables: one row per (model, group, layer) + one row per (medley -> eval) pair
python run_linearity_suite.py summarize --inputs results/*.jsonl --out results/summary.csv
```

### Compute

For each layer and medley, `features` fits `LRProbe` (one per seed),
`SklearnLRProbe` (once, with 7 values of C) and 7 MLPs × seeds. That is
roughly 3× the notebook's cost with three seeds. `controls` doubles it. `mdl`
adds about 10 prefix fits per probe and data ordering, so keep it to a few
probes (`--mdl_hidden_dims 16 128 512`, the default) and, if needed, one
layer per depth decile.

## 4. Reading the outputs

| Column (`summary.csv`) | Meaning | What supports the claim |
|---|---|---|
| `NL_mean_paper`, `NL_C_paper` | the notebook's measures (vs. `LRProbe`) | reproduces the submitted figures (up to seeds) |
| `NL_mean_tuned`, `NL_C_tuned` | the same measures vs. the val-selected best linear probe | same sign and depth pattern as `_paper` |
| `linear_baseline_shortfall` | best linear − `LRProbe` accuracy, averaged over pairs | ≈ 0. A large value means part of the paper's gain is an LR optimisation effect |
| `pooled_gap`, `pooled_lcb` | certified gap for the feature group (mean over pairs) | `pooled_lcb` > ε, `p_boot_eps0_bh` < 0.05 |
| `p_wilcoxon_pairs_bh` | signed-rank test over the (medley → eval) pair gaps | < 0.05: the gain is not carried by one pair |
| `selectivity_adjusted_gain` | (MLP − LR) on the task minus (MLP − LR) on the control task | > 0. If ≈ 0, the gain is memorisation capacity |
| `mdl_gain_rel_MLP_*` | relative codelength saved by the MLP (online code) | > 0, with `mdl_positive_all_orders` True |
| `cyclic_order_score` | circle quality of the month centroids (1 = perfect) | interpret the positive control only where this is high |

`summary_pairs.csv` has one row per (medley → eval) pair, with an
`in_distribution` flag. Use it to report in-distribution and transfer gaps
separately (caveat 5.2).

## 5. Caveats (please read)

### 5.1 `LRProbe` may stop early, which affects early layers

`LRProbe.from_data` is full-batch. One "epoch" is therefore **one** AdamW
step, and early stopping (patience 20, `min_steps` 10) can end training after
a few dozen steps. The MLP takes about n/32 steps per epoch. On a perfectly
separable 2-d task, `LRProbe` stopped at step 31 at chance accuracy. In the
circle test, NL_C against `LRProbe` was 56–58 pp on a linearly separable task,
against 0–0.3 pp versus the tuned LR. How far each logit moves per step scales
with activation magnitude, which is smallest in the earliest layers, exactly
where the paper reports its largest gains. The notebook output already shows
LR best epochs of 44–74 *steps* in the first layers of Qwen3-0.6B. Run
`check_probe_convergence.py` first. Then compare `NL_*_paper` with
`NL_*_tuned`, or check `linear_baseline_shortfall`, by depth.

### 5.2 NL_mean mixes in-distribution and transfer accuracy

The notebook averages over every (medley, eval) pair. For general toxicity,
half of those pairs are cross-dataset transfer (HateCheck → TextDetox and the
reverse). A transfer gap can come from dataset shift (the MLP generalising
differently) rather than from representational geometry. The pooled
certified gap keeps the paper's definition, and `summary_pairs.csv` lets you
show both. State this in the paper, because reviewers will ask.

### 5.3 Low-cardinality concepts are linearly decodable in the full space

With 12 months, the 12 clusters are linearly separable under any labelling in
d ≫ 12 dimensions, so the positive control is meaningful only in the circle
plane (`--subspace circle`). That plane is identified from each month's circle
position, never from the task label, using training data only. Toxicity has
thousands of distinct inputs, so this failure mode does not apply to the main
results.

### 5.4 Circle-plane runs: MLP training and control tasks

On 2-d inputs the paper's MLP recipe underfits (80 % train accuracy, versus
98 % with `--mlp_lr 1e-3 --mlp_max_epochs 300`). Report the override. Do not
run control tasks on months/days: with the `last_word` type, the control type
*is* the month.

### 5.5 Smaller discrepancies between paper, notebook and code

- The paper says the 85/15 split is stratified. `DataManager` uses
  `t.randperm(n) < int(0.85 n)`, which is random. Only the inner 80/20
  early-stopping split is stratified. The effective split is 68/17/15, not
  70/15/15. Correct the text, or stratify the code and rerun.
- `get_all_layers` iterates `range(0, last_layer)`, so the **final layer is
  never probed**. The notebook then sets `n_layers` = max probed layer + 1,
  so the second-to-last layer is plotted at relative depth 1.0. The runner
  probes every stored layer and uses the true depth, so its relative depths
  differ slightly from the figures.
- The Figure 3 confidence band is computed across models within a family (one
  run each), not across seeds or examples. The new per-layer tests are the
  inferential statements. Describe the band accordingly.
- `generate_acts.py` batches 25 statements and reads `[:, -1, :]`. That is the
  last real token only with left padding. Verify once with
  `print(model.tokenizer.padding_side)`.
- `utils.collect_acts` hard-codes `/Volumes/Samsung SSD 990 PRO 4TB/...`, and
  `utils.get_pcs` / `get_umap` hard-code `mps`. Fix both before releasing the
  replication package.
