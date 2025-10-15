from omegaconf import DictConfig
from pathlib import Path
from tqdm import tqdm

from exps import logger, OUTPUT
from exps.utils.config import merge_config
from exps.utils.log import progress_bar
from exps.utils.parallel import device

from .utils import get_sorted_embs

import numpy as np
import torch


def run_alignment_ps(cfg: DictConfig) -> None:
    cfg = merge_config(
        config_path=str(Path(__file__).parent),
        config_file="config.yaml",
        cfg=cfg
    )
    logger.info(f"{len(cfg.target_llms)} Target LLMs: {cfg.target_llms}")

    for i in progress_bar(logger, range(len(cfg.target_llms))):
        model_name = cfg.target_llms[i]
        result_file = get_result_file(
            cfg, model_name, dn=f"{cfg.corpus}_ps_{cfg.n_runs}runs",
            result_dir=f"alignment_ps/demos"
        )
        if result_file.is_file():
            logger.info(f"`{result_file.name}` already exists. Skip to next model")
            continue
        else:
            logger.info(f"Logging to result_file: {result_file}")
            result = get_ps_between_demos(cfg, model_name)
            np.save(result_file, result)


def get_ps_between_demos(
        cfg: DictConfig, model_name: str,
) -> np.ndarray:
    ps_recs = np.full((len(cfg.demos_list) * len(cfg.run_ids), len(cfg.demos_list) * len(cfg.run_ids)), np.nan)
    chunk_size = cfg.get("chunk_size", 400)  # adjust based on memory constraints
    model_sorted_embs = []
    for demos in cfg.demos_list:
        for run in cfg.run_ids:
            cfg.n_demos = demos
            m_embs, m_uids = get_sorted_embs(cfg=cfg, model_name=model_name, n_run=run)
            model_sorted_embs.append(m_embs)

    for i in tqdm(range(len(model_sorted_embs))):
        for j in range(i + 1, len(model_sorted_embs)):
            a = model_sorted_embs[i]
            b = model_sorted_embs[j]
            ns, dim = a.shape
            a = torch.from_numpy(a).to(device=device(), dtype=torch.float32)
            b = torch.from_numpy(b).to(device=device(), dtype=torch.float32)
            sum_cosine = 0.0
            count = 0
            for start_i in range(0, ns, chunk_size):
                end_i = min(start_i + chunk_size, ns)
                a_chunk = a[start_i:end_i]  # (chunk_i, D)
                b_chunk = b[start_i:end_i]  # (chunk_i, D)

                for start_j in range(start_i+1, ns, chunk_size):
                    end_j = min(start_j + chunk_size, ns)
                    a_chunk_j = a[start_j:end_j]
                    b_chunk_j = b[start_j:end_j]

                    a_diff = a_chunk.unsqueeze(1) - a_chunk_j.unsqueeze(0)  # (chunk_i, chunk_j, D)
                    b_diff = b_chunk.unsqueeze(1) - b_chunk_j.unsqueeze(0)  # (chunk_i, chunk_j, D)
                    # Compute norms
                    eps = 1e-8
                    a_norm = a_diff.norm(dim=-1) + eps
                    b_norm = b_diff.norm(dim=-1) + eps

                    # Dot products
                    dot_products = (a_diff * b_diff).sum(dim=-1)
                    cosine_sim = dot_products / (a_norm * b_norm)

                    sum_cosine += cosine_sim.sum().item()
                    count += cosine_sim.numel()
            mean_cosine = sum_cosine / count
            ps_recs[i, j] = mean_cosine
            ps_recs[j, i] = mean_cosine
    np.fill_diagonal(ps_recs, 1.0)
    return ps_recs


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
