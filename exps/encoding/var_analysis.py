# This file is no longer used in the new version of the codebase.
# The function can be achieved using `varpart.py` and `varpart_comp.py` files.

from pathlib import Path
from omegaconf import DictConfig

import numpy as np
import torch

from exps import logger
from exps.utils.config import merge_config
from exps.utils.parallel import device

from .utils import get_result_path
from .analysis import compute_corr_p_value_torch, get_prediction_records


R2_FILES = [
    "r2u_comb",
    "r2u_fasttext",
    "r2u_llm",
]


def run_var_ana(cfg: DictConfig) -> None:
    cfg = merge_config(config_path=str(Path(__file__).parent), config_file="config.yaml", cfg=cfg)
    if cfg.get("loop_over_subs", False):
        for sub in cfg.subs:
            cfg.sub = sub
            if cfg.get("loop_over_runs", False):
                logger.info(f"Looping over runs: {[i for i in cfg.run_ids]}")
                for run in cfg.run_ids:
                    cfg.n_runs = run
                    for r2_file in R2_FILES:
                        compute_corr_and_p_values(
                            cfg, sub=sub, session=cfg.session, result_file_name=r2_file
                        )
            else:
                for r2_file in R2_FILES:
                    compute_corr_and_p_values(cfg, sub=sub, session=cfg.session, result_file_name=r2_file)
    else:
        if cfg.get("loop_over_runs", False):
            logger.info(f"Looping over runs: {[i for i in cfg.run_ids]}")
            for run in cfg.run_ids:
                cfg.n_runs = run
                for r2_file in R2_FILES:
                    compute_corr_and_p_values(
                        cfg, sub=cfg.sub, session=cfg.session, result_file_name=r2_file
                    )
        else:
            for r2_file in R2_FILES:
                compute_corr_and_p_values(cfg, sub=cfg.sub, session=cfg.session, result_file_name=r2_file)


def compute_corr_and_p_values(
    cfg: DictConfig,
    sub: str,
    session: str = "all",
    result_file_name: str | None = None,
) -> None:
    dn = f"sub{sub}_session-{session}"
    baseline = cfg.var_part.ortho_model.name
    if cfg.var_part.dim_reduction:
        result_path = get_result_path(
            cfg, dn=dn, result_dir=f"var_part_dim{cfg.var_part.llm_n_components[baseline]}/analysis"
        )
    else:
        result_path = get_result_path(cfg, dn=dn, result_dir="var_part/analysis")

    result_path = result_path / baseline

    if result_file_name is not None:
        result_path = result_path / result_file_name
        result_path.mkdir(exist_ok=True, parents=True)
    n_permutations = cfg.analysis.get("n_permutations", 10000)
    logger.info(f"----------- Subject: {sub} Session: {session} Permutations: {n_permutations}-----------")
    logger.info(f"Logging to result directory: {result_path}")

    if cfg.var_part.dim_reduction:
        var_part_results_dir = get_result_path(
            cfg, dn=dn, result_dir=f"var_part_dim{cfg.var_part.llm_n_components[baseline]}"
        )
    else:
        var_part_results_dir = get_result_path(cfg, dn=dn, result_dir="var_part")

    var_part_results_dir = var_part_results_dir / baseline
    var_part_results_dir.mkdir(parents=True, exist_ok=True)
    if result_file_name is not None:
        var_part_results_dir = var_part_results_dir / result_file_name
    logger.info(f"Loading encoding results from {var_part_results_dir}")

    pred_recs, target_recs, uid_recs = get_prediction_records(var_part_results_dir, k_fold=cfg.reg.k_fold)
    pred_recs = torch.from_numpy(pred_recs.T).to(device())
    target_recs = torch.from_numpy(target_recs.T).to(device())
    corr_rec, p_values_rec = compute_corr_p_value_torch(
        predictions=pred_recs, targets=target_recs, num_permutations=n_permutations
    )
    corr_p_file = result_path / f"cv_{cfg.reg.k_fold}fold_corr_p_values_{n_permutations}perms.npz"
    with open(corr_p_file, "wb") as f:
        np.savez_compressed(
            f, correlations=corr_rec.detach().cpu().numpy(), p_values=p_values_rec.detach().cpu().numpy()
        )
