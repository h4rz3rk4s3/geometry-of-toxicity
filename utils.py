import torch as t
import pandas as pd
import numpy as np
import os
from umap import UMAP
from glob import glob
import random

ROOT = os.path.dirname(os.path.abspath(__file__))
ACTS_BATCH_SIZE = 25


def get_pcs(X, k=2, offset=0):
    """
    Performs Principal Component Analysis (PCA) on the n x d data matrix X. 
    Returns the k principal components, the corresponding eigenvalues and the projected data.
    """

    # Subtract the mean to center the data
    X = X - t.mean(X, dim=0)
    
    # Compute the covariance matrix
    cov_mat = t.mm(X.t(), X) / (X.size(0) - 1)

    # Create a copy of the covariance matrix on the CPU
    # As of June 10th The operator 'aten::_linalg_eigh.eigenvalues'
    # is not yet implemented for the MPS device.
    cov_mat_cpu = cov_mat.cpu()
    
    # Perform eigen decomposition
    eigenvalues, eigenvectors = t.linalg.eigh(cov_mat_cpu)

    # Create a copy to "move" data back on to the GPU
    eigenvalues = eigenvalues.to("mps")
    eigenvectors = eigenvectors.to("mps")
    
    # Since the eigenvalues and vectors are not necessarily sorted, we do that now
    sorted_indices = t.argsort(eigenvalues, descending=True)
    eigenvectors = eigenvectors[:, sorted_indices]
    
    # Select the pcs
    eigenvectors = eigenvectors[:, offset:offset+k]
    
    return eigenvectors

def get_umap(acts: t.Tensor, umap_args: dict, output_dim: int, dim_offset: int) -> list:
    """
    Docstring für get_umap
    
    :param acts: Beschreibung
    :type acts: t.Tensor
    :param umap_Args: Beschreibung
    :type umap_Args: dict
    :param output_dims: Beschreibung
    :type output_dims: int
    :param dim_offset: Beschreibung
    :type dim_offset: int
    :return: Beschreibung
    :rtype: list[Any]
    """

    projections = UMAP(**umap_args).fit_transform(acts)
    projections = t.from_numpy(projections).to("mps")
    #output_projections = projections[:, output_dim:output_dim+dim_offset]

    return projections

def dict_recurse(d, f):
    """
    Recursively applies a function to a dictionary.
    """
    if isinstance(d, dict):
        out = {}
        for key in d:
            out[key] = dict_recurse(d[key], f)
        return out
    else:
        return f(d)

def collect_acts(dataset_name, model, layer, head=-1, noperiod=False, center=True, scale=False, device='cpu'):
    """
    Collects activations from a dataset of statements, returns as a tensor of shape [n_activations, activation_dimension].
    """
    directory = os.path.join("/Volumes/Samsung SSD 990 PRO 4TB/geometry-of-toxicity/data/acts", model)
    if noperiod:
        directory = os.path.join(directory, 'noperiod')
    directory = os.path.join(directory, dataset_name)
    print(f"Directory: {directory}")
    if head >= 0:
        activation_files = glob(os.path.join(directory, f'layer_{layer}_{head}_*.pt'))
        if len(activation_files) == 0:
            print(layer)
            raise ValueError(f"Dataset {dataset_name} not found.")
        acts = [t.load(os.path.join(directory, f'layer_{layer}_{head}_{i}.pt')).to(device) for i in range(0, ACTS_BATCH_SIZE * len(activation_files), ACTS_BATCH_SIZE)]
    else:
        activation_files = glob(os.path.join(directory, f'layer_{layer}_*.pt'))
        if len(activation_files) == 0:
            print(layer)
            raise ValueError(f"Dataset {dataset_name} not found.")
        #print(f'layer_{layer}_{i}.pt' for i in range(0, ACTS_BATCH_SIZE * len(activation_files), ACTS_BATCH_SIZE))
        acts = [t.load(os.path.join(directory, f'layer_{layer}_{i}.pt')).to(device) for i in range(0, ACTS_BATCH_SIZE * len(activation_files), ACTS_BATCH_SIZE)]
    #print(len(acts))
    acts = t.cat(acts, dim=0).float().to(device)
    if center:
        acts = acts - t.mean(acts, dim=0)
    if scale:
        acts = acts / t.std(acts, dim=0)
    return acts

def cat_data(d):
    """
    Given a dict of datasets (possible recursively nested), returns the concatenated activations and labels.
    """
    all_acts, all_labels = [], []
    for dataset in d:
        if isinstance(d[dataset], dict):
            if len(d[dataset]) != 0: # disregard empty dicts
                acts, labels = cat_data(d[dataset])
                all_acts.append(acts), all_labels.append(labels)
        else:
            acts, labels = d[dataset]
            all_acts.append(acts), all_labels.append(labels)
    return t.cat(all_acts, dim=0), t.cat(all_labels, dim=0)


def _detect_label_col(df: pd.DataFrame, preferred: str = "label") -> str:
    if preferred and preferred in df.columns:
        return preferred
    for col in ("is_toxic", "label", "toxic", "target"):
        if col in df.columns:
            return col
    raise KeyError(f"Label column {preferred!r} not found. Columns: {list(df.columns)}")


def _stratified_row_split(labels: np.ndarray, train_frac: float, seed: int):
    """Stratified train/val index split at the row level."""
    rng = np.random.RandomState(seed)
    labels_int = np.asarray(labels).astype(int)
    tr_parts, va_parts = [], []

    for cls in np.unique(labels_int):
        idx = np.where(labels_int == cls)[0]
        rng.shuffle(idx)
        n_tr = max(1, min(len(idx) - 1, int(round(len(idx) * train_frac))))
        tr_parts.append(idx[:n_tr])
        va_parts.append(idx[n_tr:])

    return np.sort(np.concatenate(tr_parts)), np.sort(np.concatenate(va_parts))


def _stratified_group_split(
    labels: np.ndarray, groups: np.ndarray, train_frac: float, seed: int
):
    """
    Stratified train/val index split at the GROUP level (e.g., `pair_id`).
    Guarantees zero group overlap between train and val while preserving
    class balance across both splits.
    """
    rng = np.random.RandomState(seed)
    df_tmp = pd.DataFrame({"label": np.asarray(labels).astype(int), "group": groups})
    # Assign each unique group its majority/first label for stratification
    grp_df = df_tmp.groupby("group", sort=True)["label"].agg(lambda s: int(s.mode().iloc[0])).reset_index()

    tr_groups, va_groups = [], []
    for cls in sorted(grp_df["label"].unique()):
        g_vals = grp_df.loc[grp_df["label"] == cls, "group"].values.copy()
        rng.shuffle(g_vals)
        n_tr = max(1, min(len(g_vals) - 1, int(round(len(g_vals) * train_frac))))
        tr_groups.append(g_vals[:n_tr])
        va_groups.append(g_vals[n_tr:])

    tr_set = set(np.concatenate(tr_groups))
    va_set = set(np.concatenate(va_groups))
    assert tr_set.isdisjoint(va_set), "Group leakage detected between train and val!"

    tr_idx = np.where(df_tmp["group"].isin(tr_set).values)[0]
    va_idx = np.where(df_tmp["group"].isin(va_set).values)[0]
    return tr_idx, va_idx


class DataManager:
    """
    Class for storing activations and labels from datasets of statements.
    """
    def __init__(self):
        self.data = {
            "train": {},
            "val": {},
        }
        self.proj = None
        self.split_info = {}  # records whether each dataset used group or row splitting

    def add_dataset(
        self,
        dataset_name,
        model_size,
        layer,
        head=-1,
        label="label",
        split=False,
        seed=None,
        train_indices=None,
        test_indices=None,
        noperiod=False,
        center=True,
        scale=False,
        group_col="pair_id",
        stratified=True,
        device="cpu",
    ):
        """
        Add a dataset to the DataManager.

        If `split` is a float (e.g., 0.85):
          - Uses stratified group splitting on `group_col` when that column is
            present in the CSV (blocking pair memorization across templates).
          - Otherwise falls back to a stratified row split by `label`.
          - Centers/scales using ONLY the training-split statistics to prevent
            train/val leakage.
        If `split` is None or False:
          - Stores the full dataset under self.data[dataset_name].
        """
        df = pd.read_csv(os.path.join(ROOT, "datasets", f"{dataset_name}.csv"))
        label_col = _detect_label_col(df, preferred=label)
        labels = t.tensor(df[label_col].values, dtype=t.float32, device=device)

        do_split = split is not None and split is not False
        acts = collect_acts(
            dataset_name,
            model_size,
            layer,
            head=head,
            noperiod=noperiod,
            center=(center and not do_split),
            scale=(scale and not do_split),
            device=device,
        )

        if not do_split:
            self.data[dataset_name] = (acts, labels)
            return

        if seed is None:
            seed = random.randint(0, 1000)

        if train_indices is not None and test_indices is not None and len(train_indices) > 0:
            tr_idx = np.asarray(train_indices)
            va_idx = np.asarray(test_indices)
            mode = "explicit_indices"
        elif group_col and group_col in df.columns:
            tr_idx, va_idx = _stratified_group_split(
                df[label_col].values, df[group_col].values, float(split), seed
            )
            mode = f"group:{group_col}"
        elif stratified:
            tr_idx, va_idx = _stratified_row_split(
                df[label_col].values, float(split), seed
            )
            mode = "stratified_row"
        else:
            t.manual_seed(seed)
            perm = t.randperm(len(df)).numpy()
            cut = int(float(split) * len(df))
            tr_idx, va_idx = perm[:cut], perm[cut:]
            mode = "random_row"

        tr_acts, va_acts = acts[tr_idx], acts[va_idx]
        tr_labels, va_labels = labels[tr_idx], labels[va_idx]

        # Leak-free centering/scaling using training statistics only
        if center:
            mean = tr_acts.mean(dim=0, keepdim=True)
            tr_acts = tr_acts - mean
            va_acts = va_acts - mean
        if scale:
            std = tr_acts.std(dim=0, keepdim=True).clamp_min(1e-8)
            tr_acts = tr_acts / std
            va_acts = va_acts / std

        self.data["train"][dataset_name] = (tr_acts, tr_labels)
        self.data["val"][dataset_name] = (va_acts, va_labels)
        self.split_info[dataset_name] = {
            "mode": mode,
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
        }

    def get(self, datasets):
        """
        Output the concatenated activations and labels for the specified datasets.
        """
        if datasets == "all":
            data_dict = self.data
        elif datasets == "train":
            data_dict = self.data["train"]
        elif datasets == "val":
            data_dict = self.data["val"]
        elif isinstance(datasets, list):
            data_dict = {}
            for dataset in datasets:
                if dataset.endswith(".train"):
                    data_dict[dataset] = self.data["train"][dataset[:-6]]
                elif dataset.endswith(".val"):
                    data_dict[dataset] = self.data["val"][dataset[:-4]]
                else:
                    data_dict[dataset] = self.data[dataset]
        elif isinstance(datasets, str):
            data_dict = {datasets: self.data[datasets]}
        else:
            raise ValueError(
                f"datasets must be 'all', 'train', 'val', list, or str, not {datasets}"
            )
        return cat_data(data_dict)

    def set_pca(self, datasets, k=3, dim_offset=0):
        """
        Sets the projection matrix for dimensionality reduction by doing PCA on the specified datasets.
        """
        acts, _ = self.get(datasets)
        self.proj = get_pcs(acts, k=k, offset=dim_offset)
        self.data = dict_recurse(self.data, lambda x: (t.mm(x[0], self.proj), x[1]))
    




