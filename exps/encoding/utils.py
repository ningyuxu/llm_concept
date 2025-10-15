from omegaconf import DictConfig, OmegaConf
from typing import Dict, Union
from pathlib import Path
from exps import OUTPUT

import numpy as np
import torch


def get_embedding_file(
    cfg: DictConfig,
    model_name: str,
    task: str,
    s_corpus: str,
    q_corpus: str,
    n_demos: int,
    n_queries: int,
    run_id: int,
    baseline: str = None,
) -> Path:
    model = cfg[model_name].local_dir
    path = OUTPUT / "reverse_dictionary" / "embed_concept" / model
    path.mkdir(parents=True, exist_ok=True)
    file = f"{model.replace('/', '-')}_{task}_{s_corpus}_{q_corpus}_{baseline}_{n_demos}_{n_queries}_{run_id}.pkl"
    return path / file


def parsing_parameters(cfg: DictConfig) -> DictConfig:
    p = OmegaConf.create()
    # - models
    model_names = cfg.get("model", "llama3_70b")
    if isinstance(model_names, str):
        model_names = [model_names]
    p.model_names = model_names
    # - task
    task = cfg.get("task", "d2w")
    assert task in ["d2w", "w2w", "ld2w"]
    p.task = task
    # - support corpus
    s_corpus = cfg.get("s_corpus", "things")
    assert s_corpus in ["things", "wordnet"]
    p.s_corpus = s_corpus
    # - query corpus
    q_corpus = cfg.get("q_corpus", "things_all")
    assert q_corpus in [
        "things",
        "things_all",
        "things_gpt",
        "things_category",
        "wordnet",
        "wn_noun",
        "wn_verb",
        "wn_adj",
        "wn_adv",
        "simlex999",
        "mturk771",
        "hyperlex",
    ]
    p.q_corpus = q_corpus

    # - baseline
    baseline = cfg.get("baseline", None)
    assert baseline in ["random", "mismatch", "shuffle-30", "shuffle-60", "shuffle-100", None]
    p.baseline = baseline
    # - demos
    n_demos = cfg.get("n_demos", 24)
    if isinstance(n_demos, int):
        n_demos = [n_demos]
    p.n_demos = n_demos
    # - query
    n_queries = cfg.get("n_queries", 0)
    p.n_queries = n_queries
    # - runs
    n_runs = cfg.get("n_runs", 1)
    p.n_runs = n_runs
    return p


def get_result_path(
    cfg: DictConfig,
    dn: str,
    result_dir: str,
) -> Path | str:
    if cfg.rep_type in ["general", "model", "llm"]:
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
        file_name = "".join(str(emb_file).split("/")[-1].split(".")[:-1])
    else:
        file_name = cfg.rep_type
    path = OUTPUT / cfg.experiment / result_dir / dn
    path.mkdir(exist_ok=True, parents=True)
    stem = ""
    stem += f"{file_name}"
    result_path = path / stem
    result_path.mkdir(exist_ok=True, parents=True)
    return result_path


def save_result_as_npz(result: Dict, filename: Union[str, Path]) -> None:
    """
    Takes a dict whose values are torch.Tensors (or anything convertible
    to np.ndarray) and writes them all into a single .npz file.
    """
    to_save = {}
    for key, val in result.items():
        if isinstance(val, torch.Tensor):
            # move to CPU and convert
            to_save[key] = val.detach().cpu().numpy()
        else:
            # assume it's already array-like
            to_save[key] = np.asarray(val)
    np.savez_compressed(filename, **to_save)
