from omegaconf import DictConfig
from pathlib import Path

import numpy as np

from exps import logger, OUTPUT
from exps.utils.config import merge_config

from .utils import get_sorted_embs
from .metrics import compute_rsa_torch


def run_alignment_demos(cfg: DictConfig) -> None:
    cfg = merge_config(
        config_path=str(Path(__file__).parent),
        config_file="config.yaml",
        cfg=cfg
    )
    logger.info(f"{len(cfg.target_llms)} Target LLMs: {cfg.target_llms}")
    sim_func = cfg.get("sim_func", "spearman")
    logger.info(f"Using {sim_func} as similarity function")
    model_name = cfg.get("model", "llama3_70b")
    result_file = get_result_file(
        cfg, model_name, dn=f"{cfg.corpus}_rsa_{cfg.n_runs}runs",
        result_dir=f"alignment_{sim_func}/demos"
    )
    if result_file.is_file():
        logger.info(f"`{result_file.name}` already exists.")
    else:
        logger.info(f"Logging to result_file: {result_file}")
        result = get_alignment_between_demos(cfg, model_name, sim_func=sim_func)
        np.save(result_file, result)


def get_alignment_between_demos(
        cfg: DictConfig, model_name: str, sim_func: str = "spearman",
) -> np.ndarray:
    alignment_recs = np.full((len(cfg.demos_list) * len(cfg.run_ids), len(cfg.demos_list) * len(cfg.run_ids)), np.nan)
    model_sorted_embs = []
    for demos in cfg.demos_list:
        for run in cfg.run_ids:
            cfg.n_demos = demos
            m_embs, m_uids = get_sorted_embs(cfg=cfg, model_name=model_name, n_run=run)
            model_sorted_embs.append(m_embs)
    for i in range(len(model_sorted_embs)):
        for j in range(i + 1, len(model_sorted_embs)):
            a = model_sorted_embs[i]
            b = model_sorted_embs[j]
            alignment_score, p = compute_rsa_torch(a, b, sim_func=sim_func)
            alignment_recs[i, j] = alignment_score
            alignment_recs[j, i] = alignment_score
    np.fill_diagonal(alignment_recs, 1.0)
    return alignment_recs


def get_result_file(
        cfg: DictConfig,
        model_name: str,
        dn: str,
        result_dir: str,
) -> Path:
    path = OUTPUT / cfg.experiment / result_dir / dn
    path.mkdir(parents=True, exist_ok=True)
    stem = f"{model_name}_{cfg.task}_{cfg.s_corpus}_{cfg.q_corpus}"
    result_file = path / f"{stem}.npy"
    return result_file
