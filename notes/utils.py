from typing import List, Union
import numpy as np
import torch
from scipy.stats import norm
from scipy.stats import spearmanr, pearsonr
from sklearn.utils import resample


# ------- Plot legend label for correlation analysis -------
def get_legend_label(corr, p, corr_type="spearman"):
    corrsymbol = "\\rho" if corr_type == "spearman" else "r"
    if p < 0.001:
        legend_label = r"${} = {:2.3f}$".format(corrsymbol, corr) + "\n" + r"$P = {:s}$".format(as_si(p, 1))
    else:
        legend_label = r"${} = {:2.3f}$".format(corrsymbol, corr) + "\n" + r"$P = {:2.3f}$".format(p)
    return legend_label


def as_si(x, ndp):
    """Convert humber to latex-style x10 scientific notation string"""
    s = "{x:0.{ndp:d}e}".format(x=x, ndp=ndp)
    m, e = s.split("e")
    return r"{m:s}\times 10^{{{e:d}}}".format(m=m, e=int(e))


# ------- Compute confidence intervals -------
def compute_95_ci(
    data: Union[np.ndarray, List],
) -> float:
    # mean = np.mean(data)
    std_dev = np.std(data, ddof=1)  # Use ddof=1 for sample standard deviation
    n = len(data)
    z = norm.ppf(0.975)  # Z-score for 95% CI
    se = std_dev / np.sqrt(n)  # Standard Error
    margin_of_error = z * se
    # lower_bound = mean - margin_of_error
    # upper_bound = mean + margin_of_error
    return margin_of_error


def spearman_ci(x, y, n_bootstrap=10000, confidence=0.95):
    # Step 1: Calculate the original Spearman correlation
    original_corr, _ = spearmanr(x, y)

    # Step 2: Bootstrap
    bootstrapped_corrs = []
    for _ in range(n_bootstrap):
        x_sample, y_sample = resample(x, y)
        boot_corr, _ = spearmanr(x_sample, y_sample)
        bootstrapped_corrs.append(boot_corr)

    # Step 3: Calculate confidence intervals
    lower_bound = np.percentile(bootstrapped_corrs, (1 - confidence) / 2 * 100)
    upper_bound = np.percentile(bootstrapped_corrs, (1 + confidence) / 2 * 100)

    return original_corr, (lower_bound, upper_bound)


def bootstrap_ci(data, num_bootstrap=10000, ci_percentile=95):
    """
    Compute bootstrapped confidence intervals for a given list of values.

    Parameters:
    - data: List or array of values to bootstrap.
    - num_bootstrap: Number of bootstrap samples to generate (default 10000).
    - ci_percentile: Percentile for the confidence interval (default 95).

    Returns:
    - A tuple (lower bound, upper bound) of the bootstrap confidence interval.
    """
    # Convert data to a numpy array
    data = np.array(data)

    # Generate bootstrap samples
    bootstrap_samples = np.random.choice(data, (num_bootstrap, len(data)), replace=True)

    # Compute the statistic of interest (e.g., mean) for each bootstrap sample
    bootstrap_statistics = np.mean(bootstrap_samples, axis=1)

    # Compute the desired percentiles (e.g., 2.5th and 97.5th percentiles for 95% CI)
    lower_bound = np.percentile(bootstrap_statistics, (100 - ci_percentile) / 2)
    upper_bound = np.percentile(bootstrap_statistics, 100 - (100 - ci_percentile) / 2)

    return lower_bound, upper_bound


# ------- FDR correction -------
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


# ------- MRI analysis -------
def neg2zero(x: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    x[x < 0] = 0
    return x
