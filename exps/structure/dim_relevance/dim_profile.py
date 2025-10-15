from typing import List, Tuple, Mapping, Optional, Union
from pathlib import Path

from exps import logger
from exps.utils.log import progress_bar

import pandas as pd
import numpy as np
import torch

from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests


def get_dim_relevance_df(
    result_file: Optional[Union[Path, str]] = None,
    dim_rel_result: Optional[Mapping[str, np.ndarray]] = None,
    rel_prefix: str = "rel_d",
    layout: str = "wide",
    n_dims: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load dimension relevance results and return a DataFrame.
    """
    if dim_rel_result is None:
        assert result_file is not None and Path(result_file).is_file(), (
            "Either result_file or dim_rel_result must be provided."
        )
        result = np.load(result_file, allow_pickle=True)
    else:
        result = dim_rel_result

    triplets = np.asarray(result["triplets"])
    if triplets.ndim == 2 and triplets.shape[1] == 3:
        a_id, b_id, c_id = triplets.T
        triplet_id = [f"{a}_{b}_{c}" for a, b, c in triplets]
    else:  # already string IDs
        triplet_id = triplets.astype(str)
        a_id = b_id = c_id = None  # skip individual cols

    p_base = result["p_base"]
    p_delta = result["p_delta"]

    if n_dims is None:
        n_dims = p_delta.shape[1] if p_delta.ndim > 1 else 1

    df = pd.DataFrame(
        {
            "triplet_id": triplet_id,
            "llm_correct": result["llm_correct"].astype(int),
            "spose_correct": result["spose_correct"].astype(int),
            "top_dim": result["top_dim"].astype(int),
            "rel_entropy": result["rel_entropy"].astype(float),
            "rel_dominance": result["rel_dominance"].astype(float),
            "p_base": p_base,
        }
    )
    df["error"] = 1 - df["llm_correct"]

    if a_id is not None:
        df.insert(1, "a_id", a_id)
        df.insert(2, "b_id", b_id)
        df.insert(3, "c_id", c_id)
    # ---------- attach p_delta ---------------------------------------
    if layout == "wide":
        # add n columns: p_delta_d001 … p_delta_dn
        delta_cols = {
            f"{rel_prefix}{d:03d}": p_delta[:, d - 1]  # d = 1..n
            for d in range(1, n_dims + 1)
        }
        df = pd.concat([df, pd.DataFrame(delta_cols)], axis=1)

    elif layout == "long":
        # melt into tidy format: (N × 66) rows
        delta_cols = [f"d{d:03d}" for d in range(1, n_dims + 1)]
        delta_df = (
            pd.DataFrame(p_delta, columns=delta_cols)
            .assign(triplet_id=triplet_id)
            .melt(id_vars="triplet_id", var_name="dim_id", value_name="rel")
        )
        df = df.merge(delta_df, on="triplet_id", how="right")

    else:
        raise ValueError("layout must be 'wide' or 'long'")

    return df


def dim_error_profile(
    df: pd.DataFrame,
    rel_prefix: str = "rel_d",
    n_dims: int = 66,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute fail_rate and lift for every SPoSE dimension.

    Parameters
    ----------
    df : DataFrame for dimension relevance, must contain:
         • 'error' column  (1 = LLM incorrect, 0 = correct)
         • relevance columns rel_d001 … rel_d066   (signed Δp)
    rel_prefix : Prefix of the relevance columns (default "rel_d").
    n_dims : Number of dimensions for analysis (default 66).

    Returns
    -------
    err_stats_df : DataFrame with index = dim_id (1…66) and columns
                   ['n_triplets', 'fail_rate', 'lift']
                   fail_rate = mean(error | dimension is max relevance)
                   lift      = mean(rel_d | error==1) - mean(rel_d | error==0)
    df : DataFrame with additional column 'rel_max_dim'
    """
    # Gather relevance columns
    rel_cols: List[str] = [f"{rel_prefix}{d:03d}" for d in range(1, n_dims + 1)]
    dim_rel_scores = df[rel_cols].to_numpy()  # (N, 66)

    # Dimension that carries the *largest positive* relevance
    # (-inf sentinel makes argmax ignore ≤0 rows)
    pos_only = np.clip(dim_rel_scores, a_min=0.0, a_max=None)
    sentinel_val = -np.inf
    pos_with_inf = np.where(pos_only > 0, pos_only, sentinel_val)
    rel_max_dim = pos_with_inf.argmax(axis=1) + 1  # 1…66

    df = df.copy()
    df["rel_max_dim"] = rel_max_dim  # add to frame

    # FAIL RATE  P(error | rel_max_dim = d)
    fail_rate = (
        df.groupby("rel_max_dim", observed=True)["error"].mean().reindex(range(1, n_dims + 1))
    )  # include dims with 0 rows

    n_triplets = (
        df.groupby("rel_max_dim", observed=True)["error"].size().reindex(range(1, n_dims + 1), fill_value=0)
    )

    # LIFT  Δ mean relevance between error vs correct rows
    err1_means = df.loc[df.error == 1, rel_cols].mean()
    err0_means = df.loc[df.error == 0, rel_cols].mean()
    lift = err1_means - err0_means
    # map index rel_dXYZ → dimension id
    lift.index = lift.index.str.extract(r"(\d+)").astype(int)[0]

    # Combine into one dataframe
    err_profile_df = pd.DataFrame(
        {
            "dim_id": list(range(1, n_dims + 1)),
            "n_triplets": n_triplets,
            "fail_rate": fail_rate,
            "lift": lift,
        }
    ).astype(
        {
            "dim_id": "int64",
            "n_triplets": "int64",
            "fail_rate": "float64",
            "lift": "float64",
        }
    )
    # err_profile_df = err_profile_df.set_index("dim_id", drop=False)
    return err_profile_df, df


def dim_error_stats(
    df: pd.DataFrame,
    rel_prefix: str = "rel_d",
    n_dims: int = 66,
    n_perm: int = 10000,
    batch_size: int = 2048,
    device: Optional[Union[str, torch.device]] = None,
):
    """
    Return two dataframes:
        • fail_df  (binomial test & Wilson CI)
        • lift_df  (Welch t-test & bootstrap CI)
    Requires:
        df['error']          : 0 / 1
        df['rel_max_dim']    : arg-max dimension (1…66, -1 or NaN if none)
        df[rel_prefix+'001' …] : signed Δp relevance columns
    """
    global_err = df["error"].mean()
    fail_rows, lift_rows = [], []

    for d in progress_bar(logger, range(1, n_dims + 1), desc="Dimension stats", leave=True):
        dim_col = f"{rel_prefix}{d:03d}"

        # Fail-rate test
        mask_max = df["rel_max_dim"] == d
        n = int(mask_max.sum())

        if n > 0:
            k = int(df.loc[mask_max, "error"].sum())
            fr = k / n
            p_fail = binomtest(k, n, p=global_err, alternative="greater").pvalue
        else:  # dimension never decisive ⇒ undefined
            k = fr = p_fail = np.nan

        fail_rows.append(
            dict(
                dim_id=d,
                n_triplets=n,
                errors=k,
                fail_rate=fr,
                p_raw=p_fail,
            )
        )

        # Lift test
        err_vals = df.loc[df.error == 1, dim_col].dropna().values
        cor_vals = df.loc[df.error == 0, dim_col].dropna().values

        # permutation + bootstrap
        if len(err_vals) > 1 and len(cor_vals) > 1:
            p_lift, lift_val = _perm_test_lift(
                err_vals=err_vals, cor_vals=cor_vals, n_perm=n_perm, batch_size=batch_size, device=device
            )
        else:
            p_lift = lift_val = np.nan

        lift_rows.append(dict(dim_id=d, lift=lift_val, p_raw=p_lift))

    fail_df = pd.DataFrame(fail_rows)  # .set_index("dim_id", drop=False)
    lift_df = pd.DataFrame(lift_rows)  # .set_index("dim_id", drop=False)

    # Multiple-testing correction
    fail_df["p_adj"] = multipletests(fail_df["p_raw"], method="fdr_bh")[1]
    lift_df["p_adj"] = multipletests(lift_df["p_raw"], method="fdr_bh")[1]

    return fail_df, lift_df


def _perm_test_lift(
    err_vals: Union[torch.Tensor, np.ndarray],
    cor_vals: Union[torch.Tensor, np.ndarray],
    n_perm: int = 10000,
    batch_size: int = 2048,
    device: Optional[Union[str, torch.device]] = None,
    backend: str = "torch",
) -> Tuple[float, float]:
    """
    Two-group permutation test for the difference in means.

    Returns
    -------
    p_perm : permutation p-value (two-sided)
    delta  : observed difference (err - correct)
    """
    if backend == "torch":
        if device is None:
            device = err_vals.device if isinstance(err_vals, torch.Tensor) else "cpu"
        device = torch.device(device)

        # Convert to 1-D float tensor
        err = torch.as_tensor(err_vals, dtype=torch.float32, device=device).flatten()
        cor = torch.as_tensor(cor_vals, dtype=torch.float32, device=device).flatten()
        x = torch.cat([err, cor])  # (n_total,)
        n1, n_total = err.numel(), err.numel() + cor.numel()

        delta_obs = err.mean() - cor.mean()

        # --------  Permutation loop  ----------
        extreme = 0
        processed = 0
        while processed < n_perm:
            cur_bs = min(batch_size, n_perm - processed)
            # random permutations of indices for this batch
            idx = torch.argsort(torch.rand(cur_bs, n_total, device=device), dim=1)

            # Select two groups
            g1 = x[idx[:, :n1]]  # (cur_bs, n1)
            g2 = x[idx[:, n1:]]  # (cur_bs, n2)

            diffs = g1.mean(dim=1) - g2.mean(dim=1)
            extreme += (diffs.abs() >= delta_obs.abs()).sum().item()
            processed += cur_bs

        p_perm = (extreme + 1) / (n_perm + 1)
        return float(p_perm), delta_obs.item()

    else:
        # NumPy fallback
        x = np.concatenate([err_vals, cor_vals]).astype(np.float32)
        n1 = err_vals.size
        n_total = x.size

        delta_obs = x[:n1].mean() - x[n1:].mean()

        extreme = 0
        processed = 0
        while processed < n_perm:
            cur_bs = min(batch_size, n_perm - processed)
            idx = np.argsort(np.random.rand(cur_bs, n_total), axis=1)
            g1 = x[idx[:, :n1]]
            g2 = x[idx[:, n1:]]
            diffs = g1.mean(axis=1) - g2.mean(axis=1)
            extreme += np.count_nonzero(np.abs(diffs) >= abs(delta_obs))
            processed += cur_bs

        p_perm = (extreme + 1) / (n_perm + 1)
        return float(p_perm), delta_obs.item()
