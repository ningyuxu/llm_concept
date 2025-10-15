from pathlib import Path

from omegaconf import DictConfig
from typing import List, Tuple, Union

from .utils import get_result_path

import numpy as np
import torch
from scipy.stats import pearsonr

from exps import logger
from exps.utils.config import merge_config
from exps.utils.log import progress_bar
from exps.utils.parallel import device


def corr_ana(cfg: DictConfig) -> None:
    cfg = merge_config(config_path=str(Path(__file__).parent), config_file="config.yaml", cfg=cfg)
    if cfg.get("loop_over_subs", False):
        for sub in cfg.subs:
            cfg.sub = sub
            if cfg.get("loop_over_runs", False) and cfg.rep_type not in [
                "spose",
                "fasttext",
            ]:
                logger.info(f"Looping over runs: {[i for i in cfg.run_ids]}")
                for run in cfg.run_ids:
                    cfg.n_runs = run
                    compute_corr_and_p_values(cfg, sub=sub, session=cfg.session)
            else:
                compute_corr_and_p_values(cfg, sub=sub, session=cfg.session)
    else:
        if cfg.get("loop_over_runs", False) and cfg.rep_type not in [
            "spose",
            "fasttext",
        ]:
            logger.info(f"Looping over runs: {[i for i in cfg.run_ids]}")
            for run in cfg.run_ids:
                cfg.n_runs = run
                compute_corr_and_p_values(cfg, sub=cfg.sub, session=cfg.session)
        else:
            compute_corr_and_p_values(cfg, sub=cfg.sub, session=cfg.session)


def compute_corr_and_p_values(cfg: DictConfig, sub: str, session: str = "all") -> None:
    dn = f"sub{sub}_session-{session}"
    result_path = get_result_path(cfg, dn=dn, result_dir="analysis_things")
    n_permutations = cfg.analysis.get("n_permutations", 10000)
    logger.info(f"----------- Subject: {sub} Session: {session} Permutations: {n_permutations}-----------")
    logger.info(f"Logging to result directory: {result_path}")
    encoding_results_dir = get_result_path(cfg, dn=dn, result_dir="encoding_things")
    logger.info(f"Loading encoding results from {encoding_results_dir}")

    pred_recs, target_recs, uid_recs = get_prediction_records(encoding_results_dir, k_fold=cfg.reg.k_fold)
    pred_recs = torch.from_numpy(pred_recs.T).to(device())
    target_recs = torch.from_numpy(target_recs.T).to(device())
    corr_rec, p_values_rec = compute_corr_p_value_torch(
        predictions=pred_recs, targets=target_recs, num_permutations=n_permutations
    )
    # corr_rec, p_values_rec = get_corr_and_ps(
    #     pred_recs=pred_recs, target_recs=target_recs, n_permutations=n_permutations
    # )
    corr_p_file = result_path / f"cv_{cfg.reg.k_fold}fold_corr_p_values_{n_permutations}perms.npz"
    with open(corr_p_file, "wb") as f:
        np.savez_compressed(
            f, correlations=corr_rec.detach().cpu().numpy(), p_values=p_values_rec.detach().cpu().numpy()
        )


def get_corr_and_ps(
    pred_recs: np.ndarray, target_recs: np.ndarray, n_permutations: int = 10000
) -> Tuple[np.ndarray, np.ndarray]:
    num_dims = pred_recs.shape[1]
    num_observations = pred_recs.shape[0]
    p_values_rec = []
    corr_rec = []
    for i in progress_bar(logger, range(num_dims), leave=True):
        preds = pred_recs[:, i]
        gold = target_recs[:, i]
        assert len(preds) == len(gold) == num_observations
        corr, p_value_param = pearsonr(preds, gold)
        corr_rec.append(corr)
        perm_corr_recs = []
        for perm in range(n_permutations):
            perm_targets = np.random.permutation(gold)
            perm_corr, _ = pearsonr(preds, perm_targets)
            perm_corr_recs.append(perm_corr)
        p_value_perm = np.mean(np.stack(perm_corr_recs) >= corr)
        p_values_rec.append(p_value_perm)
    corr_rec = np.stack(corr_rec)
    p_values_rec = np.stack(p_values_rec)
    return corr_rec, p_values_rec


def get_prediction_records(
    encoding_results_dir: Path | str, k_fold: int = 20
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_recs = []
    target_recs = []
    uid_recs = []
    for i in progress_bar(logger, range(1, k_fold + 1), leave=True):
        predictions_f = encoding_results_dir / f"cv_20fold_reg_predictions_group{i}.npz"
        assert predictions_f.is_file(), f"File {predictions_f} does not exist"
        predictions_rec = np.load(predictions_f)
        predictions = predictions_rec["predictions"]
        targets = predictions_rec["targets"]
        uids = predictions_rec["uids"]
        pred_recs.append(predictions)
        target_recs.append(targets)
        uid_recs.extend(uids)
    return np.vstack(pred_recs), np.vstack(target_recs), np.stack(uid_recs)


def pearson_corr_torch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Compute the Pearson correlation coefficient between two tensors along the last dimension.

    :param x: Tensor of shape [num_voxels, num_timepoints]
    :param y: Tensor of shape [num_voxels, num_timepoints]
    :return: Pearson correlation coefficients for each voxel
    """
    # Subtract the mean along the time axis
    x_mean = torch.mean(x, dim=1, keepdim=True)
    y_mean = torch.mean(y, dim=1, keepdim=True)

    x_centered = x - x_mean
    y_centered = y - y_mean

    # Compute covariance (dot product of centered vectors)
    cov_xy = torch.sum(x_centered * y_centered, dim=1)

    # Compute standard deviations
    std_x = torch.sqrt(torch.sum(x_centered**2, dim=1))
    std_y = torch.sqrt(torch.sum(y_centered**2, dim=1))

    # Compute Pearson correlation coefficient
    corr = cov_xy / (std_x * std_y)
    return corr


def compute_corr_p_value_torch(
    predictions: torch.Tensor, targets: torch.Tensor, num_permutations: int = 10000
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute p-values using GPU by comparing the observed correlation between predictions and actual_data
    with a null distribution created by permuting the actual_data.

    :param predictions: Tensor of predicted fMRI responses (size: [num_voxels, num_timepoints]) (on GPU)
    :param targets: Tensor of actual fMRI responses (size: [num_voxels, num_timepoints]) (on GPU)
    :param num_permutations: Number of random permutations to create the null distribution
    :return: p_values: Tensor of p-values for each voxel (on GPU)
    """
    num_voxels, num_samples = targets.shape

    # Compute the observed correlation for each voxel
    observed_correlations = pearson_corr_torch(predictions, targets)

    # Initialize null distribution on GPU
    null_distributions = torch.zeros((num_voxels, num_permutations), device=targets.device)

    # Generate the null distribution by permuting the actual data on GPU
    for perm in progress_bar(logger, range(num_permutations), leave=True):
        # Shuffle the actual data along the time axis for each voxel on GPU
        permuted_data = targets[:, torch.randperm(num_samples)]

        # Compute correlation for each voxel with the permuted data
        null_correlations = pearson_corr_torch(predictions, permuted_data)

        # Store in the null distribution (on GPU)
        null_distributions[:, perm] = null_correlations

    # Compute p-values by comparing the observed correlations to the null distribution (on GPU)
    p_values = torch.mean((null_distributions >= observed_correlations[:, None]).float(), dim=1)

    return observed_correlations, p_values


def var_part_ortho_shared(
    comb_predictions: torch.Tensor,
    predictions_a: torch.Tensor,
    predictions_b: torch.Tensor,
    targets: torch.Tensor,
    targets_a: torch.Tensor,
    targets_b: torch.Tensor,
    num_permutations: int = 10000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Shared variance permutation test with orthogonalization applied to each of the A and B models.

    Parameters
    ----------
    comb_predictions : [n_vox, n_time]  - predictions from the joint (A+B) model
    predictions_a    : [n_vox, n_time]  - predictions from the partial model A
    predictions_b    : [n_vox, n_time]  - predictions from the partial model B
    targets          : [n_vox, n_time]  - empirical BOLD responses
    targets_a        : [n_vox, n_time]  - empirical BOLD responses for model A (no B)
    targets_b        : [n_vox, n_time]  - empirical BOLD responses for model B (no A)
    num_permutations : number of target shuffles for the null distribution

    Returns
    -------
    observed_shared  : [n_vox]          - observed R²_shared per voxel
    p_values         : [n_vox]          - permutation p (fraction of null ≥ observed)
    """
    num_voxels, num_samples = targets.shape

    # ----- observed statistics -----
    r_comb = pearson_corr_torch(comb_predictions, targets)
    r_a = pearson_corr_torch(predictions_a, targets_a)
    r_b = pearson_corr_torch(predictions_b, targets_b)
    observed_shared = neg2zero(r_comb).pow(2) - neg2zero(r_a).pow(2) - neg2zero(r_b).pow(2)
    # observed_shared = neg2zero(r2_shared)

    # Initialize null values (GPU) – shape [n_vox, n_perm]
    null_distributions = torch.empty((num_voxels, num_permutations), device=targets.device)

    for perm in progress_bar(logger, range(num_permutations), leave=True):
        # Shuffle the actual data along the time axis for each voxel
        perm_idx = torch.randperm(num_samples, device=targets.device)
        # Compute correlation for each voxel with the permuted data
        r_comb_null = pearson_corr_torch(comb_predictions, targets[:, perm_idx])
        r_a_null = pearson_corr_torch(predictions_a, targets_a[:, perm_idx])
        r_b_null = pearson_corr_torch(predictions_b, targets_b[:, perm_idx])
        # Store in the null distribution
        null_distributions[:, perm] = (
            neg2zero(r_comb_null).pow(2) - neg2zero(r_a_null).pow(2) - neg2zero(r_b_null).pow(2)
        )

    # one-sided p: proportion of null ≥ observed
    # (small p ⇒ observed unique variance is reliably > 0)
    p_values = torch.mean((null_distributions >= observed_shared[:, None]).float(), dim=1)

    return neg2zero(observed_shared), p_values


def var_part_corr_p_value(
    comb_predictions: torch.Tensor,
    part_predictions: torch.Tensor,
    targets: torch.Tensor,
    num_permutations: int = 10000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Unique-variance permutation test for traditional approach to variance partitioning

    Parameters
    ----------
    comb_predictions : [n_vox, n_time]  - predictions from the joint (A+B) model
    part_predictions : [n_vox, n_time]  - predictions from the partial model A
    targets          : [n_vox, n_time]  - empirical BOLD responses
    num_permutations : number of target shuffles for the null distribution

    Returns
    -------
    observed_unique  : [n_vox]          - observed R²_uniq per voxel
    p_values         : [n_vox]          - permutation p (fraction of null ≥ observed)
    """
    num_voxels, num_samples = targets.shape

    # ----- observed statistics -----
    r_comb = pearson_corr_torch(comb_predictions, targets)
    r_part = pearson_corr_torch(part_predictions, targets)
    observed_unique = neg2zero(r_comb).pow(2) - neg2zero(r_part).pow(2)

    # Initialize null values (GPU) – shape [n_vox, n_perm]
    null_distributions = torch.empty((num_voxels, num_permutations), device=targets.device)

    for perm in progress_bar(logger, range(num_permutations), leave=True):
        # Shuffle the actual data along the time axis for each voxel
        permuted_data = targets[:, torch.randperm(num_samples, device=targets.device)]
        # Compute correlation for each voxel with the permuted data
        r_comb_null = pearson_corr_torch(comb_predictions, permuted_data)
        r_part_null = pearson_corr_torch(part_predictions, permuted_data)
        # Store in the null distribution
        null_distributions[:, perm] = neg2zero(r_comb_null).pow(2) - neg2zero(r_part_null).pow(2)

    # one-sided p: proportion of null ≥ observed
    # (small p ⇒ observed unique variance is reliably > 0)
    p_values = torch.mean((null_distributions >= observed_unique[:, None]).float(), dim=1)

    return observed_unique, p_values


def var_shared_corr_p_value(
    comb_predictions: torch.Tensor,
    predictions_a: torch.Tensor,
    predictions_b: torch.Tensor,
    targets: torch.Tensor,
    num_permutations: int = 10000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Unique-variance permutation test (one-sided, H0: R²_uniq ≤ 0)

    Parameters
    ----------
    comb_predictions : [n_vox, n_time]  - predictions from the joint (A+B) model
    predictions_a    : [n_vox, n_time]  - predictions from the partial model A
    predictions_b    : [n_vox, n_time]  - predictions from the partial model B
    targets          : [n_vox, n_time]  - empirical BOLD responses
    num_permutations : number of target shuffles for the null distribution

    Returns
    -------
    observed_unique  : [n_vox]          - observed R²_uniq per voxel
    p_values         : [n_vox]          - permutation p (fraction of null ≥ observed)
    """
    num_voxels, num_samples = targets.shape

    # ----- observed statistics -----
    r_comb = pearson_corr_torch(comb_predictions, targets)
    r_a = pearson_corr_torch(predictions_a, targets)
    r_b = pearson_corr_torch(predictions_b, targets)
    observed_shared = neg2zero(r_a).pow(2) + neg2zero(r_b).pow(2) - neg2zero(r_comb).pow(2)

    # Initialize null values (GPU) – shape [n_vox, n_perm]
    null_distributions = torch.empty((num_voxels, num_permutations), device=targets.device)

    for perm in progress_bar(logger, range(num_permutations), leave=True):
        # Shuffle the actual data along the time axis for each voxel
        permuted_data = targets[:, torch.randperm(num_samples, device=targets.device)]
        # Compute correlation for each voxel with the permuted data
        r_comb_null = pearson_corr_torch(comb_predictions, permuted_data)
        r_a_null = pearson_corr_torch(predictions_a, permuted_data)
        r_b_null = pearson_corr_torch(predictions_a, permuted_data)
        # Store in the null distribution
        null_distributions[:, perm] = (
            neg2zero(r_a_null).pow(2) + neg2zero(r_b_null).pow(2) - neg2zero(r_comb_null).pow(2)
        )

    # one-sided p: proportion of null ≥ observed
    # (small p ⇒ observed unique variance is reliably > 0)
    p_values = torch.mean((null_distributions >= observed_shared[:, None]).float(), dim=1)

    return observed_shared, p_values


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


def neg2zero(x: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
    x[x < 0] = 0
    return x
