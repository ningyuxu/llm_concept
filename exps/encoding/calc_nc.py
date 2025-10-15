from omegaconf import DictConfig
from pathlib import Path

from exps import logger, OUTPUT, CORPUS
from exps.utils.config import merge_config
from exps.utils.log import progress_bar

from .data import get_ses_betas, get_uid2idx

import numpy as np
import pandas as pd
from scipy.stats import zscore


def calc_nc(cfg: DictConfig) -> None:
    cfg = merge_config(config_path=str(Path(__file__).parent), config_file="config.yaml", cfg=cfg)
    if cfg.get("loop_over_subs", False):
        for sub in cfg.subs:
            cfg.sub = sub
            calc_sub_nc(cfg, sub=sub)
    else:
        calc_sub_nc(cfg, sub=cfg.sub)


def calc_sub_nc(
    cfg: DictConfig,
    sub: str,
) -> None:
    nc_data_dir = OUTPUT / cfg.experiment / "nc_dataset" / f"sub{sub}-{cfg.corpus}"
    nc_data_dir.mkdir(exist_ok=True, parents=True)
    nc_data_file = nc_data_dir / f"sub{sub}_noise_ceiling.npy"

    if nc_data_file.is_file():
        logger.info(f"Noise ceilings already computed for sub{sub} at {nc_data_file}")
        return

    logger.info("Use data from all sessions.")
    # collect fMRI data
    voxels_file = OUTPUT / "encoding" / "voxel_selection" / f"sub{sub}_voxels" / f"gray_matter_sub{sub}.npy"
    selected_voxels = np.load(voxels_file)
    # get fMRI data
    betas_vol_dir = CORPUS / "mri" / cfg.mri_betas_dir
    betas_dir = CORPUS / "mri" / "betas_csv"
    stimdata = pd.read_csv(betas_dir / f"sub-{sub}_StimulusMetadata.csv")
    uid2idx = get_uid2idx(cfg)
    betas_rec = []
    uids_rec = []
    # loop over sessions to get all data
    for i in progress_bar(logger, range(1, 13)):
        session = "0" + str(i) if i < 10 else str(i)
        ses_stimdata = stimdata[
            (stimdata["subject_id"] == int(sub)) & (stimdata["session"] == int(session))
        ]
        ses_betas, ses_uids, ses_groups, train_mask, test_mask = get_ses_betas(
            betas_dir=betas_vol_dir, sub=sub, session=session, uid2idx=uid2idx, ses_stimdata=ses_stimdata
        )
        roi_betas = ses_betas[:, selected_voxels]
        betas_rec.append(roi_betas[train_mask])
        uinds = np.stack([uid2idx[uid] for uid in ses_uids])
        uids_rec.extend(uinds[train_mask].tolist())
        assert ses_betas.shape[0] == roi_betas.shape[0] == len(uinds), (
            f"Mismatch between ses_betas ({ses_betas.shape[0]}), roi_betas ({roi_betas.shape[0]}), "
            f"and uids ({len(uinds)})"
        )

    betas_rec = np.vstack(betas_rec)
    uid2betas = dict()
    for i in range(len(uids_rec)):
        beta = betas_rec[i]
        if uids_rec[i] not in uid2betas:
            uid2betas[uids_rec[i]] = []
        uid2betas[uids_rec[i]].append(beta)

    betas_final = np.stack([uid2betas[uid] for uid in uid2betas.keys()])
    transposed_betas = np.transpose(betas_final, (2, 1, 0))
    logger.info(f"Shape of transposed betas: {transposed_betas.shape}")
    assert transposed_betas.shape == (betas_rec.shape[-1], 12, len(uid2betas)), (
        f"Shape of transposed betas: {transposed_betas.shape}"
    )
    nc = compute_nc(transposed_betas)

    np.save(nc_data_file, nc)


def compute_nc(data: np.ndarray, n: int = None, ignore_nans=False) -> np.ndarray:
    """
    Calculate the noise ceiling following the NSD paper (Allen et al., 2021)

    Arguments:
        data: np.ndarray
            Should be shape (ntargets, nrepetitions, nobservations)
        n: int or None
            Number of trials averaged to calculate the noise ceiling. If None, n will be the number of repetitions.
        ignore_nans: bool
            If True, ignore nans in data normalization and variance calculation.
    returns:
        nc: np.ndarray of shape (ntargets)
            Noise ceiling without considering trial averaging.
    """
    if not n:
        n = data.shape[-2]
    nanpol = "omit" if ignore_nans else "propagate"
    normalized = zscore(data, axis=-1, nan_policy=nanpol)
    if ignore_nans:
        normalized = np.nan_to_num(normalized)
        noisesd = np.sqrt(np.nanmean(np.nanvar(normalized, axis=-2, ddof=1), axis=-1))
    else:
        noisesd = np.sqrt(np.mean(np.var(normalized, axis=-2, ddof=1), axis=-1))
    sigsd = np.sqrt(np.clip(1 - noisesd**2, 0.0, None))
    ncsnr = sigsd / noisesd
    nc = 100 * ((ncsnr**2) / ((ncsnr**2) + (1 / n)))
    return nc
