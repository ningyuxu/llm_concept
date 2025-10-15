from omegaconf import DictConfig, OmegaConf
from pathlib import Path
from typing import List, Tuple

from exps import logger
from exps.utils.parallel import device
from exps.utils.config import merge_config
from exps.utils.log import progress_bar

from .models import RegModel
from .utils import get_result_path, save_result_as_npz
from .data import (
    load_model_brain_reps,
    get_sorted_ft,
    get_sorted_spose,
    get_sorted_sensevec,
    match_data_with_sensevec,
    get_sorted_llm_reps,
)
from .analysis import compute_corr_p_value_torch, get_prediction_records, var_part_ortho_shared, neg2zero

import numpy as np
import torch
from sklearn.model_selection import LeaveOneGroupOut, KFold
from sklearn.decomposition import TruncatedSVD


def run_var_part(cfg: DictConfig) -> None:
    cfg = merge_config(config_path=str(Path(__file__).parent), config_file="config.yaml", cfg=cfg)
    if cfg.get("loop_over_subs", False):
        for sub in cfg.subs:
            cfg.sub = sub
            if cfg.get("loop_over_runs", False):
                logger.info(f"Looping over runs: {[i for i in cfg.run_ids]}")
                for run in cfg.run_ids:
                    cfg.n_runs = run
                    var_part(cfg, sub=sub, session=cfg.session)
            else:
                var_part(cfg, sub=sub, session=cfg.session)
    else:
        if cfg.get("loop_over_runs", False):
            logger.info(f"Looping over runs: {[i for i in cfg.run_ids]}")
            for run in cfg.run_ids:
                cfg.n_runs = run
                var_part(cfg, sub=cfg.sub, session=cfg.session)
        else:
            var_part(cfg, sub=cfg.sub, session=cfg.session)


def var_part(cfg: DictConfig, sub: str, session: str = "all") -> None:
    dn = f"sub{sub}_session-{session}"
    llm_reps, betas, uids, _, groups = load_model_brain_reps(cfg=cfg, sub=sub, session=session)

    baseline_model = cfg.var_part.ortho_model.name
    logger.info(f"Using {baseline_model} for comparison.")

    if baseline_model in ["fasttext", "spose"]:
        if baseline_model == "fasttext":
            sorted_ft = get_sorted_ft(cfg=cfg)
        else:
            sorted_ft = get_sorted_spose(cfg=cfg)
        ft_reps = sorted_ft[uids]
    elif baseline_model == "sensevec":
        sorted_sensevec, sensevec_dict, org2new_ids, missing_ids = get_sorted_sensevec(cfg=cfg)
        betas, llm_reps, ft_reps, groups, uids, missing_ids = match_data_with_sensevec(
            betas=betas,
            model_reps=llm_reps,
            uids=uids,
            group_assignments=groups,
            sensevec_dict=sensevec_dict,
            sensevec_missing_ids=missing_ids,
        )
    elif baseline_model.startswith("llm"):
        n_demo = int(baseline_model.split("_")[-1].strip("demos").strip("demo"))
        sorted_ft = get_sorted_llm_reps(cfg=cfg, n_demo=n_demo)
        ft_reps = sorted_ft[uids]
    else:
        raise ValueError(f"Unknown ortho_model: {baseline_model}")

    res_path_name = cfg.var_part.get("results_path", "var_part")
    if cfg.var_part.dim_reduction:
        n_components = ft_reps.shape[1]
        result_path = get_result_path(cfg, dn=dn, result_dir=f"{res_path_name}_dim{n_components}")
        llm_reps = dim_reduction(xs=llm_reps, n_components=n_components)
        logger.info(f"llm_reps shape: {llm_reps.shape}")
        logger.info(f"{cfg.rep_type} shape: {ft_reps.shape}")
    else:
        result_path = get_result_path(cfg, dn=dn, result_dir=res_path_name)
    logger.info(f"----------- Subject: {sub} Session: {session} -----------")
    result_path = result_path / baseline_model
    result_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Logging to result directory: {result_path}")
    result_file = result_path / f"cv_{cfg.reg.k_fold}fold_reg_r2_var_part.npz"

    # if result_file.is_file():
    #     logger.info(f"Results file already exists: {result_file}")
    #     return

    x_comb = np.concatenate([llm_reps, ft_reps], axis=-1)  # combined model
    logger.info(f"Shape of `x_comb`: {x_comb.shape}")

    logger.info("Orthogonalizing X")
    x_ft_r = regress_out(cfg=cfg, xs=llm_reps, ys=ft_reps)
    x_llm_r = regress_out(cfg=cfg, xs=ft_reps, ys=llm_reps)
    y_no_ft = regress_out(cfg=cfg, xs=ft_reps, ys=betas)
    y_no_llm = regress_out(cfg=cfg, xs=llm_reps, ys=betas)

    logger.info("Estimating unique variance for Baseline model")
    pred_ft, target_ft = cv_reg_model(
        cfg=cfg,
        reps=x_ft_r,
        targets=y_no_llm,
        groups=groups,
        uids=uids,
        result_path=result_path,
        result_file_name="r2u_fasttext",
    )
    corr_u_ft, p_value_u_ft = compute_corr_p_value_torch(
        predictions=torch.from_numpy(pred_ft.T).to(device()),
        targets=torch.from_numpy(target_ft.T).to(device()),
        num_permutations=cfg.analysis.get("n_permutations", 10000),
    )

    logger.info("Estimating unique variance for LLM")
    pred_llm, target_llm = cv_reg_model(
        cfg=cfg,
        reps=x_llm_r,
        targets=y_no_ft,
        groups=groups,
        uids=uids,
        result_path=result_path,
        result_file_name="r2u_llm",
    )
    corr_u_llm, p_value_u_llm = compute_corr_p_value_torch(
        predictions=torch.from_numpy(pred_llm.T).to(device()),
        targets=torch.from_numpy(target_llm.T).to(device()),
        num_permutations=cfg.analysis.get("n_permutations", 10000),
    )

    logger.info("Fitting combined model")
    pred_comb, target_comb = cv_reg_model(
        cfg=cfg,
        reps=x_comb,
        targets=betas,
        groups=groups,
        uids=uids,
        result_path=result_path,
        result_file_name="r2u_comb",
    )
    r2_shared, p_value_shared = var_part_ortho_shared(
        comb_predictions=torch.from_numpy(pred_comb.T).to(device()),
        predictions_a=torch.from_numpy(pred_ft.T).to(device()),
        predictions_b=torch.from_numpy(pred_llm.T).to(device()),
        targets=torch.from_numpy(target_comb.T).to(device()),
        targets_a=torch.from_numpy(target_ft.T).to(device()),
        targets_b=torch.from_numpy(target_llm.T).to(device()),
        num_permutations=cfg.analysis.get("n_permutations", 10000),
    )
    result = {
        "corr_u_ft": corr_u_ft.detach().cpu().numpy(),
        "corr_u_llm": corr_u_llm.detach().cpu().numpy(),
        "r2_u_ft": neg2zero(corr_u_ft).pow(2).detach().cpu().numpy(),
        "r2_u_llm": neg2zero(corr_u_llm).pow(2).detach().cpu().numpy(),
        "r2_shared": r2_shared.detach().cpu().numpy(),
        "p_value_u_ft": p_value_u_ft.detach().cpu().numpy(),
        "p_value_u_llm": p_value_u_llm.detach().cpu().numpy(),
        "p_value_shared": p_value_shared.detach().cpu().numpy(),
    }
    save_result_as_npz(result=result, filename=result_file)
    logger.info(f"Results saved to: {result_file}")


def regress_out(cfg: DictConfig, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    n_samples = len(xs)
    kf = KFold(n_splits=cfg.reg.train_k_fold, shuffle=True)
    within_train_groups = np.zeros(n_samples, dtype=int)
    for w_group_number, (_, idx) in enumerate(kf.split(xs), start=1):
        within_train_groups[idx] = w_group_number
    model = RegModel(k_folds=0)  # k_folds=cfg.get("k_folds", 0)
    model.train(xs, ys, groups=within_train_groups, params=OmegaConf.to_object(cfg.var_part.reg_params))
    pred_ys = model.test(xs)
    resid = ys - pred_ys
    return resid


def cv_reg_model(
    cfg: DictConfig,
    reps: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray | List,
    uids: np.ndarray | List,
    result_path: Path | str,
    result_file_name: str | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if result_file_name is not None:
        result_path = result_path / result_file_name
        result_path.mkdir(exist_ok=True, parents=True)

    results_exist = True
    for i in range(1, cfg.reg.train_k_fold + 1):
        predictions_f = result_path / f"cv_{cfg.reg.k_fold}fold_reg_predictions_group{i}.npz"
        if not predictions_f.is_file():
            results_exist = False
            break

    results_exist = False
    if results_exist:
        logger.info(f"Loading results from: {result_path}")
        pred_recs, target_recs, uid_recs = get_prediction_records(result_path, k_fold=cfg.reg.k_fold)

    else:
        pred_recs = []
        target_recs = []
        uid_recs = []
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
            model = RegModel(cfg.get("k_folds", 0))
            model.train(
                x_train,
                y_train,
                groups=within_train_groups,
                params=OmegaConf.to_object(cfg.var_part.reg_params),
            )
            predict_ys = model.test(x_test)

            if cfg.reg.save_predictions:
                pred_file = result_path / f"cv_{cfg.reg.k_fold}fold_reg_predictions_group{group}.npz"
                with open(pred_file, "wb") as f:
                    np.savez_compressed(
                        f,
                        predictions=predict_ys,
                        targets=y_test,
                        uids=uid_test,
                    )
            pred_recs.append(predict_ys)
            target_recs.append(y_test)
            uid_recs.append(uid_test)

        pred_recs = np.vstack(pred_recs)
        target_recs = np.vstack(target_recs)
        # uid_recs = np.stack(uid_recs)

    return pred_recs, target_recs


def dim_reduction(xs: np.ndarray, n_components: int) -> np.ndarray:
    # Initialize SVD and fit on the training data
    svd = TruncatedSVD(n_components=xs.shape[-1] - 1)
    svd_xs = svd.fit_transform(xs)
    return svd_xs[:, :n_components]
