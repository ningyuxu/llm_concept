from omegaconf import DictConfig
from pathlib import Path
from typing import List, Tuple

from exps import logger
from exps.utils.parallel import device
from exps.utils.config import merge_config
from exps.utils.log import progress_bar

from .models import RegModel
from .utils import get_result_path
from .data import get_sorted_embs, get_sorted_spose
from .utils import get_embedding_file, parsing_parameters
from .analysis import compute_corr_p_value_torch

import numpy as np
import torch
from sklearn.model_selection import LeaveOneGroupOut, KFold


def sim_reg(cfg: DictConfig) -> None:
    cfg = merge_config(config_path=str(Path(__file__).parent), config_file="config.yaml", cfg=cfg)
    if cfg.get("loop_over_runs", False):
        logger.info(f"Looping over runs: {[i for i in cfg.run_ids]}")
        for run in cfg.run_ids:
            cfg.n_runs = run
            run_sim_reg(cfg)
    else:
        run_sim_reg(cfg)


def run_sim_reg(
    cfg: DictConfig,
) -> None:
    if cfg.sim_reg.dim_reduction:
        result_path = get_result_path(
            cfg, dn=f"spose_dim{cfg.sim_reg.llm_n_components}", result_dir="reg_ana"
        )
    else:
        result_path = get_result_path(cfg, dn="spose", result_dir="reg_ana")
    logger.info(f"Logging to result directory: {result_path}")
    sorted_reps, sorted_spose, uids, groups = load_reg_data(cfg=cfg)
    cv_reg_model(
        cfg=cfg, reps=sorted_reps, targets=sorted_spose, groups=groups, uids=uids, result_path=result_path
    )


def cv_reg_model(
    cfg: DictConfig,
    reps: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray | List,
    uids: np.ndarray | List,
    result_path: Path | str,
) -> None:
    predict_records = []
    gold_records = []
    uid_records = []
    # Use leave-one-group-out cross-validation
    logo = LeaveOneGroupOut()
    for i, (train_index, test_index) in progress_bar(
        logger, list(enumerate(logo.split(reps, targets, groups=groups)))
    ):
        group = groups[test_index][0]
        x_train, x_test = reps[train_index], reps[test_index]
        y_train, y_test = targets[train_index], targets[test_index]
        uid_train, uid_test = [uids[idx] for idx in train_index], [uids[idx] for idx in test_index]

        # Get K folds for training data
        n_samples = len(x_train)
        kf = KFold(n_splits=cfg.reg.train_k_fold, shuffle=True)
        within_train_groups = np.zeros(n_samples, dtype=int)
        for wt_group_number, (_, idx) in enumerate(kf.split(x_train), start=1):
            within_train_groups[idx] = wt_group_number
        # group_train = groups[train_index]
        model = RegModel(k_folds=cfg.get("k_folds", 0))
        model.train(x_train, y_train, groups=within_train_groups)

        predict_ys = model.test(x_test)

        predict_records.append(predict_ys)
        gold_records.append(y_test)
        uid_records.extend(uid_test)

    predict_records = np.vstack(predict_records)
    gold_records = np.vstack(gold_records)
    uid_records = np.stack(uid_records)

    pred_recs = torch.from_numpy(predict_records.T).to(device())
    target_recs = torch.from_numpy(gold_records.T).to(device())
    n_permutations = cfg.analysis.get("n_permutations", 10000)
    corr_rec, p_values_rec = compute_corr_p_value_torch(
        predictions=pred_recs,
        targets=target_recs,
        num_permutations=n_permutations,
    )
    corr_p_file = result_path / f"cv_{cfg.reg.k_fold}fold_corr_p_values_{n_permutations}perms.npz"

    with open(corr_p_file, "wb") as f:
        np.savez_compressed(
            f, correlations=corr_rec.detach().cpu().numpy(), p_values=p_values_rec.detach().cpu().numpy()
        )


def load_reg_data(
    cfg: DictConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = parsing_parameters(cfg)
    emb_file = get_embedding_file(
        cfg=cfg,
        model_name=cfg.model,
        task=p.task,
        s_corpus=p.s_corpus,
        q_corpus=p.q_corpus,
        baseline=p.baseline,
        n_demos=p.n_demos[0],
        n_queries=p.n_queries,
        run_id=p.n_runs,
    )
    logger.info(f"Load embeddings from {emb_file}")
    sorted_reps, _, _, _ = get_sorted_embs(cfg=cfg, embedding_file=emb_file)
    sorted_spose = get_sorted_spose(cfg=cfg)
    n_concepts = len(sorted_spose)
    logger.info(f"Number of examples (concepts): {n_concepts} \nK folds: {cfg.reg.k_fold}")
    kf = KFold(n_splits=cfg.reg.k_fold, shuffle=True)
    group_assignments = np.zeros(n_concepts, dtype=int)
    for group_number, (_, test_index) in enumerate(kf.split(sorted_spose), start=1):
        group_assignments[test_index] = group_number
    return sorted_reps, sorted_spose, np.arange(len(sorted_spose)), group_assignments
