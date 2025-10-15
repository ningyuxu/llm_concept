import json
from omegaconf import DictConfig
from pathlib import Path
from typing import Union, Dict

from exps import CORPUS, logger
from exps.utils.config import merge_config
from exps.utils.log import progress_bar
from exps.utils.parallel import device

from .utils import (
    get_sorted_spose,
    get_result_path,
    save_result_as_npz,
)
from .things_ooo import get_triplet_judgment, get_choice_from_dist_mat
from .dim_relevance import (
    jackknife_dim_relevance,
    relevance_summary,
    get_dim_relevance_df,
    dim_error_profile,
    dim_error_stats,
)

import pandas as pd
import numpy as np
import torch


def run_error_analysis(cfg: DictConfig) -> None:
    cfg = merge_config(config_path=str(Path(__file__).parent), config_file="config.yaml", cfg=cfg)
    if cfg.loop_over_runs:
        for run in cfg.run_ids:
            cfg.n_runs = run
            error_analysis_ooo(cfg)
    else:
        error_analysis_ooo(cfg=cfg)


def error_analysis_ooo(cfg: DictConfig):
    result_path = get_result_path(cfg=cfg, dn="things_ooo", result_dir="error_ana")
    triplet_filename = Path(cfg.triplet_file).stem
    result_file = result_path / f"spose_dim_relevance_{cfg.n_runs}_{triplet_filename}.npz"

    if result_file.is_file():
        logger.info(f"Loading results for Jackknife analysis from {result_file}")
        result = np.load(result_file, allow_pickle=True)

    else:
        logger.info(f"Logging results for Jackknife analysis to {result_file}")

        ooo_result_path = get_result_path(cfg=cfg, dn="things_ooo", result_dir="similarity")
        triplet_filename = Path(cfg.triplet_file).stem
        ooo_record_file = ooo_result_path / f"record_{cfg.n_runs}_{triplet_filename}.json"
        if not ooo_record_file.is_file():
            logger.info(f"Record file {ooo_record_file} does not exist. Generating it now.")
            get_triplet_judgment(cfg=cfg)
        record = load_triplet_choices(record_file=ooo_record_file)
        logger.info(f"Loaded {len(record)} records from {ooo_record_file}")
        sorted_spose = get_sorted_spose(cfg=cfg)

        n_dims = sorted_spose.shape[1]

        spose_dist_mat = -sorted_spose.dot(sorted_spose.T)

        triplet_recs = []
        spose_correct_recs = []
        llm_correct_recs = []

        for triplet_symbol, rec in progress_bar(logger, record.items(), leave=True, desc="Error analysis"):
            triplet = list(map(int, triplet_symbol.split("_")))
            triplet = rec["triplet"]
            assert triplet == list(map(int, triplet_symbol.split("_"))), (
                f"Triplet mismatch: {triplet} != {triplet_symbol}"
            )
            human_choice = rec["human_choice"]
            # human_choice_count = rec["human_choice_counts"]

            spose_choice = get_choice_from_dist_mat(spose_dist_mat, triplet)
            if spose_choice[-1] == human_choice:
                spose_correct = True
            else:
                spose_correct = False

            # Move the gold odd_one_out to the last position
            triplet.remove(human_choice)
            triplet.append(human_choice)
            triplet_recs.append(np.asarray(triplet, dtype=int))
            spose_correct_recs.append(spose_correct)
            llm_correct_recs.append(rec["spearman_correct"])

        triplet_recs = np.vstack(triplet_recs)
        spose_correct = np.asarray(spose_correct_recs, dtype=bool)
        llm_correct = np.asarray(llm_correct_recs, dtype=bool)

        p_base, p_delta, top_dim = jackknife_dim_relevance(
            embs=torch.from_numpy(sorted_spose).to(device()),
            triplets=torch.from_numpy(triplet_recs).to(device()),
            ooo_index=0,
            apply_relu=True,
            device=device(),
        )
        _, _, rel_entropy, rel_dominance = relevance_summary(rel=p_delta)

        result = {
            "triplets": triplet_recs,
            "p_base": p_base.detach().cpu().numpy(),
            "p_delta": p_delta.detach().cpu().numpy(),
            "top_dim": top_dim.detach().cpu().numpy(),
            "rel_entropy": rel_entropy.detach().cpu().numpy(),
            "rel_dominance": rel_dominance.detach().cpu().numpy(),
            "spose_correct": spose_correct,
            "llm_correct": llm_correct,
        }
        if cfg.get("save_triplet_results", False):
            save_result_as_npz(result=result, filename=result_file)
            logger.info(f"Results for Jackknife analysis saved to {result_file}")

    label_map = _dim_to_label(cfg=cfg)

    triplet_df = get_dim_relevance_df(
        result_file=result_file,
        dim_rel_result=result,
        rel_prefix="rel_d",
        layout="wide",
        n_dims=n_dims,
    )
    err_profile_df, triplet_df = dim_error_profile(df=triplet_df, rel_prefix="rel_d", n_dims=n_dims)
    err_profile_df = _attach_label_to_df(df=err_profile_df, label_map=label_map)
    err_profile_df.to_csv(result_path / f"error_profile_{cfg.n_runs}_{triplet_filename}.csv", index=True)
    logger.info("Error profiling results saved to .csv files")

    fail_df, lift_df = dim_error_stats(
        df=triplet_df,
        rel_prefix="rel_d",
        n_dims=n_dims,
        n_perm=cfg.get("n_permutations", 10000),
        batch_size=cfg.get("batch_size", 2048),
        device=device(),
    )
    fail_df = _attach_label_to_df(df=fail_df, label_map=label_map)
    lift_df = _attach_label_to_df(df=lift_df, label_map=label_map)
    fail_df.to_csv(result_path / f"fail_rate_{cfg.n_runs}_{triplet_filename}.csv", index=True)
    lift_df.to_csv(result_path / f"lift_{cfg.n_runs}_{triplet_filename}.csv", index=True)
    logger.info("Statistical testing results saved to .csv files")


def load_triplet_choices(record_file: Union[Path, str]) -> None:
    assert record_file.is_file(), f"Record file {record_file} does not exist."

    with open(record_file, mode="r") as file:
        data = json.load(file)

    for symbol, rec in data.items():
        for fld in ("human_choice", "cosine_choice", "spearman_choice"):
            rec[fld] = int(rec[fld])

        rec["human_choice_counts"] = {int(k): int(v) for k, v in rec["human_choice_counts"].items()}
        rec["cosine_correct"] = bool(rec["cosine_correct"])
        rec["spearman_correct"] = bool(rec["spearman_correct"])

    return data


def _dim_to_label(cfg: DictConfig) -> Dict[int, str]:
    """
    Reads label names from a file specified in the configuration and returns a dictionary
    mapping each dimension index (1-based) to its corresponding label.
    """
    label_file = CORPUS / "hmnrep" / cfg.spose_label_file
    dim_labels = []
    with open(label_file, mode="r") as f:
        lines = f.readlines()
        for line in lines:
            label = line.strip()
            dim_labels.append(label)
    label_map = {d + 1: lbl for d, lbl in enumerate(dim_labels)}
    return label_map


def _attach_label_to_df(df: pd.DataFrame, label_map: Dict[int, str]) -> pd.DataFrame:
    """
    Attach labels to the DataFrame based on the label_map.
    """
    # err_profile_df["label"] = err_profile_df["dim_id"].map(label_map)
    df["label"] = df["dim_id"].map(label_map)
    # bring the label up front
    cols = df.columns.tolist()
    return df[["dim_id", "label"] + [c for c in cols if c not in ["dim_id", "label"]]]
