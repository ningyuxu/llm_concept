from omegaconf import DictConfig
from pathlib import Path
from typing import List

from exps import logger
from exps.utils.config import merge_config
from exps.utils.log import progress_bar

from .models import RegModel
from .utils import get_result_path
from .analysis import compute_corr_and_p_values
from .data import load_model_brain_reps

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, KFold


def encoding(cfg: DictConfig) -> None:
    cfg = merge_config(
        config_path=str(Path(__file__).parent),
        config_file="config.yaml",
        cfg=cfg
    )
    if cfg.get("loop_over_subs", False):
        for sub in cfg.subs:
            cfg.sub = sub
            if (cfg.get("loop_over_runs", False)
                    and cfg.rep_type not in ["spose", "fasttext",]):
                logger.info(f"Looping over runs: {[i for i in cfg.run_ids]}")
                for run in cfg.run_ids:
                    cfg.n_runs = run
                    sub_encode(cfg, sub=sub, session=cfg.session)
                    compute_corr_and_p_values(cfg, sub=sub, session=cfg.session)
            else:
                sub_encode(cfg, sub=sub, session=cfg.session)
                compute_corr_and_p_values(cfg, sub=sub, session=cfg.session)
    else:
        if (cfg.get("loop_over_runs", False)
                and cfg.rep_type not in ["spose", "fasttext"]):
            logger.info(f"Looping over runs: {[i for i in cfg.run_ids]}")
            for run in cfg.run_ids:
                cfg.n_runs = run
                sub_encode(cfg, sub=cfg.sub, session=cfg.session)
                compute_corr_and_p_values(cfg, sub=cfg.sub, session=cfg.session)
        else:
            sub_encode(cfg, sub=cfg.sub, session=cfg.session)
            compute_corr_and_p_values(cfg, sub=cfg.sub, session=cfg.session)


def sub_encode(
        cfg: DictConfig, sub: str, session: str = "all"
) -> None:
    dn = f"sub{sub}_session-{session}"
    result_path = get_result_path(cfg, dn=dn, result_dir="encoding_things")
    logger.info(f"----------- Subject: {sub} Session: {session} -----------")
    logger.info(f"Logging to result directory: {result_path}")
    reps, betas, uids, _, groups = load_model_brain_reps(cfg=cfg, sub=sub, session=session)
    cv_reg_model(
        cfg=cfg, reps=reps, targets=betas, groups=groups, uids=uids,
        result_path=result_path
    )


def cv_reg_model(
        cfg: DictConfig, reps: np.ndarray, targets: np.ndarray, groups: np.ndarray | List,
        uids: np.ndarray | List, result_path: Path | str,
) -> None:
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

        if cfg.reg.save_params:
            param_file = result_path / f"cv_{cfg.reg.k_fold}fold_reg_params_group{group}.npz"
            with open(param_file, "wb") as f:
                np.savez_compressed(
                    f, weights=model.params["weights"],
                    regularization_params=model.params["regularization_params"]
                )
        predict_ys = model.test(x_test)

        if cfg.reg.save_predictions:
            pred_file = result_path / f"cv_{cfg.reg.k_fold}fold_reg_predictions_group{group}.npz"
            with open(pred_file, "wb") as f:
                np.savez_compressed(
                    f, predictions=predict_ys, targets=y_test, uids=uid_test,
                )
