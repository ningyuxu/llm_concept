from typing import Tuple, List, Union
from omegaconf import DictConfig
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, kendalltau, norm, pointbiserialr
import scipy.stats as stats

from exps import logger, OUTPUT, CORPUS


CORR_TYPES = [
    "spearman",
    "pearson",
    "pearson_Fisher",
    "kendall",
    "OC",
]


def compute_oc(vec1: np.ndarray, vec2: np.ndarray) -> np.float64:
    n = vec1.shape[0]
    vec1_rows = np.tile(vec1, (n, 1))
    vec1_cols = np.tile(vec1.reshape(-1, 1), (1, n))
    vec1_bigger = vec1_rows <= vec1_cols

    vec2_rows = np.tile(vec2, (n, 1))
    vec2_cols = np.tile(vec2.reshape(-1, 1), (1, n))
    vec2_bigger = vec2_rows <= vec2_cols

    mask = np.zeros_like(vec1_rows)
    mask[np.triu_indices_from(mask)] = True
    np.fill_diagonal(mask, 0)
    mask = mask.astype(bool)

    half_vec1 = vec1_bigger[mask]
    half_vec2 = vec2_bigger[mask]

    val = np.sum(half_vec1 == half_vec2) / math.comb(n, 2)
    return val


def convert_to_bool_array(arr) -> List:
    unique_values = sorted(set(arr))
    lower_value = unique_values[0]
    bool_array = [x if x != lower_value else 0 for x in arr]
    return bool_array


def calculate_cos(vec1: np.ndarray, vec2: np.ndarray):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))


def compute_corr(
    vec1: np.ndarray, vec2: np.ndarray, corr_type: str = "spearman"
) -> Tuple[np.float64, bool]:
    to_log = False
    if corr_type == "spearman":
        corr, p = spearmanr(vec1, vec2)
    elif corr_type == "pearson":
        corr, p = pearsonr(vec1, vec2)
    elif corr_type == "pearson_Fisher":
        corr, p = pearsonr(vec1, vec2)
        corr = np.clip(corr, -0.9999, 0.9999)
        corr = np.arctanh(corr)
    elif corr_type == "kendall":
        unique_values = set(vec1)
        if len(unique_values) < 3:
            # logger.info("Using point biserial correlation")
            corr, p = pointbiserialr(convert_to_bool_array(vec1), vec2)
            to_log = True
        else:
            corr, p = kendalltau(vec1, vec2)
    elif corr_type == "OC":
        corr = compute_oc(vec1, vec2)
    else:
        raise ValueError(f"Unknown corr_type: {corr_type}")
    return corr, to_log


def corr_significance_test(vec1: np.ndarray, vec2: np.ndarray, n_perms: int = 10000) -> pd.DataFrame:
    n = len(vec1)
    t = np.full((6, len(CORR_TYPES)), np.nan)
    for m, meas_type in enumerate(CORR_TYPES):
        t[0, m], to_log = compute_corr(vec1, vec2, meas_type)
        if to_log:
            logger.info("Using point biserial correlation")
    # Permutations
    if n_perms > 0:
        perm_vals = np.full((n_perms, len(CORR_TYPES)), np.nan)
        for p in range(n_perms):
            inds = np.random.permutation(n)  # shuffle vecs1 randomly
            for m, meas_type in enumerate(CORR_TYPES):
                perm_vals[p, m], _ = compute_corr(vec1[inds], vec2, meas_type)

        t[1, :] = np.mean(perm_vals, axis=0)
        t[2, :] = np.std(perm_vals, axis=0)

        # p-values
        for m in range(len(CORR_TYPES)):
            params = norm.fit(perm_vals[:, m])
            t[3, m] = (t[0, m] - params[0]) / params[1]
            t[4, m] = 1 - norm.cdf(t[0, m], loc=params[0], scale=params[1])

            # If the distribution is not normal, use this instead of the two lines above
            t[5, m] = (
                np.sum(perm_vals[:, m] > t[0, m]) + 0.5 * np.sum(perm_vals[:, m] == t[0, m])
            ) / n_perms

    t_df = pd.DataFrame(
        t,
        columns=CORR_TYPES,
        index=[
            "value",
            "permutation_M",
            "permutation_SD",
            "z_score",
            "pValuePermutationTest",
            "pValueNonparametricTest",
        ],
    )
    return t_df


def fdr_correct(p_vals: np.ndarray | List, alpha: float = 0.05):
    """
    This function performs FDR-correction for a group of p-values.

    Parameters:
    p_vals: A vector of p-values

    Returns:
    qVals: A vector of FDR-corrected p-values (q-values)
    reject: A vector with 0s and 1s for hypotheses that are non-rejected and rejected, respectively (for q < 0.05)
    """
    p_vals = np.array(p_vals)
    m = len(p_vals)

    # Constant for Benjamini-Hochberg-Yekutieli method
    c_m = np.sum(1.0 / np.arange(1, m + 1))

    # Sort the p-values and get the sorted indices
    sorted_indices = np.argsort(p_vals)
    sorted_p_vals = np.sort(p_vals)

    # Calculate the BHY critical values
    bhy_critical_values = np.arange(1, m + 1) * alpha / (m * c_m)

    # Find the largest p-value that is less than or equal to its BHY critical value
    below_critical = sorted_p_vals <= bhy_critical_values
    if np.any(below_critical):
        max_below_critical = np.max(np.where(below_critical))
    else:
        max_below_critical = -1  # No p-values are below the critical value

    # Reject null hypotheses for all p-values up to that point
    reject = np.zeros(m, dtype=bool)
    if max_below_critical >= 0:
        reject[sorted_indices[: max_below_critical + 1]] = True

    # Compute the q-values
    q_vals = np.zeros(m)
    min_adjusted_p_value = 1.0
    for i in reversed(range(m)):
        adjusted_p_value = sorted_p_vals[i] * m * c_m / (i + 1)
        min_adjusted_p_value = min(min_adjusted_p_value, adjusted_p_value)
        q_vals[sorted_indices[i]] = min_adjusted_p_value

    return q_vals, reject


def fisher_transformation(r):
    return 0.5 * np.log((1 + r) / (1 - r))


def inverse_fisher_transformation(z):
    return (np.exp(2 * z) - 1) / (np.exp(2 * z) + 1)


def correlation_confidence_interval(r, n, confidence=0.95):
    z = fisher_transformation(r)
    se_z = 1 / np.sqrt(n - 3)
    z_critical = stats.norm.ppf(1 - (1 - confidence) / 2)

    z_lower = z - z_critical * se_z
    z_upper = z + z_critical * se_z

    r_lower = inverse_fisher_transformation(z_lower)
    r_upper = inverse_fisher_transformation(z_upper)

    return r_lower, r_upper


def bootstrap_corr_confidence_interval(
    vec1: np.ndarray | List,
    vec2: np.ndarray | List,
    num_bootstrap_samples: int = 10000,
    confidence: float = 0.95,
) -> pd.DataFrame:
    assert len(vec1) == len(vec2), "Mismatch between vector lengths"
    n = len(vec1)
    indices = np.arange(n)
    rec = np.full((2, len(CORR_TYPES)), np.nan)
    bootstrap_correlations = np.full((len(CORR_TYPES), num_bootstrap_samples), np.nan)

    for i in range(num_bootstrap_samples):
        # Resample the indices with replacement
        bootstrap_indices = np.random.choice(indices, n, replace=True)
        bootstrap_vec1 = vec1[bootstrap_indices]
        bootstrap_vec2 = vec2[bootstrap_indices]

        # Calculate the correlation coefficient for the bootstrap sample
        for m, meas_type in enumerate(CORR_TYPES):
            bootstrap_corr, to_log = compute_corr(bootstrap_vec1, bootstrap_vec2, meas_type)
            bootstrap_correlations[m, i] = bootstrap_corr

    lower_percentile = (1 - confidence) / 2 * 100
    upper_percentile = (1 + confidence) / 2 * 100

    for m, meas_type in enumerate(CORR_TYPES):
        curr_bootstrap_correlations = bootstrap_correlations[m, :]
        lower_bound = np.percentile(curr_bootstrap_correlations, lower_percentile)
        upper_bound = np.percentile(curr_bootstrap_correlations, upper_percentile)
        rec[0, m] = lower_bound
        rec[1, m] = upper_bound

    rec_df = pd.DataFrame(
        rec,
        columns=CORR_TYPES,
        index=["lower_bound", "upper_bound"],
    )
    return rec_df


def get_embedding_file(
    cfg: DictConfig,
    model_name: str,
) -> Path:
    model = cfg[model_name].local_dir
    task = cfg.get("task", "d2w")
    label = cfg.get("label", "digital")
    path = OUTPUT / "reverse_dictionary" / "project_semantic" / model
    path.mkdir(parents=True, exist_ok=True)
    file = f"{model.replace('/', '-')}_{task}_{label}.pkl"
    return path / file


def get_result_path(
    cfg: DictConfig,
    rep_type: str = "llm",
) -> Path | str:
    ana_type = cfg.get("ana_type", "representation")
    if rep_type == "llm":
        model = cfg[cfg.model].local_dir
    else:
        model = rep_type
    if cfg.get("remove_extremes", False):
        logger.info("Remove extreme feature values")
        result_path = OUTPUT / cfg.experiment / "rm_extremes" / ana_type / model.replace("/", "-")
    else:
        result_path = OUTPUT / cfg.experiment / ana_type / model.replace("/", "-")
    result_path.mkdir(exist_ok=True, parents=True)
    return result_path


def get_proj_path(
    rep_type: str = "fasttext",
) -> Union[Path, str]:
    """
    Get the path for storing projection results based on the representation type.
    """
    assert rep_type != "llm", "LLM embeddings do not require projection."
    proj_path = CORPUS / "semantic_proj" / rep_type.lower()
    proj_path.mkdir(exist_ok=True, parents=True)
    return proj_path
