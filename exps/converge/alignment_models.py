import json
from typing import Dict
from omegaconf import DictConfig
from pathlib import Path

import numpy as np

from exps import logger, OUTPUT
from exps.utils.config import merge_config
from exps.utils.log import progress_bar

from .metrics import compute_rsa_torch
from .utils import get_sorted_embs, match_rep_space



def run_alignment(cfg: DictConfig) -> None:
    cfg = merge_config(
        config_path=str(Path(__file__).parent),
        config_file="config.yaml",
        cfg=cfg
    )
    logger.info(f"{len(cfg.target_llms)} Target LLMs: {cfg.target_llms}")
    sim_func = cfg.get("sim_func", "spearman")
    for i in progress_bar(logger, range(len(cfg.target_llms))):
        m_model_name = cfg.target_llms[i]
        for j in range(i + 1, len(cfg.target_llms)):
            n_model_name = cfg.target_llms[j]
            result_file = get_result_file(
                cfg, m_model_name, n_model_name, dn=f"{cfg.corpus}_rsa_{cfg.n_runs}runs",
                result_dir=f"alignment_{sim_func}"
            )
            if result_file.is_file():
                logger.info(f"`{result_file.name}` already exists. Skip to next pair")
                continue
            else:
                logger.info(f"Logging to result_file: {result_file}")
                result = get_alignment_between_models(cfg, m_model_name, n_model_name, sim_func=sim_func)
                logger.info(f"Alignment (RSA) between {m_model_name} and {n_model_name}: {result['spearmanr']}")

                with open(result_file, mode="w") as outfile:
                    json.dump(result, outfile)


def get_alignment_between_models(
        cfg: DictConfig, m_model_name: str, n_model_name: str, sim_func: str = "spearman"
) -> Dict:
    corr_rec = []
    p_rec = []
    for run in range(cfg.n_runs):
        m_embs, m_uids = get_sorted_embs(cfg=cfg, model_name=m_model_name, n_run=run)
        n_embs, n_uids = get_sorted_embs(cfg=cfg, model_name=n_model_name, n_run=run)
        m_embs_final, n_embs_final = match_rep_space(m_embs, m_uids, n_embs, n_uids)
        rho, p = compute_rsa_torch(m_embs_final, n_embs_final, sim_func=sim_func)
        corr_rec.append(rho)
        p_rec.append(p)
    result = {
        "spearmanr": np.mean(corr_rec).item(),
        "corr_rec": np.stack(corr_rec).tolist(),
        "p_rec": np.stack(p_rec).tolist(),
    }
    return result


def get_result_file(
        cfg: DictConfig,
        m_model_name: str,
        n_model_name: str,
        dn: str,
        result_dir: str,
) -> Path:
    path = OUTPUT / cfg.experiment / result_dir / dn
    path.mkdir(parents=True, exist_ok=True)
    stem = f"{m_model_name}_{n_model_name}_{cfg.task}_{cfg.s_corpus}_{cfg.q_corpus}"
    result_file = path / f"{stem}.json"
    return result_file
