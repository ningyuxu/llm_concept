from omegaconf import DictConfig, OmegaConf
from pathlib import Path
from typing import List, Tuple, Dict
import pickle
import json

from exps import OUTPUT, CORPUS, logger

import numpy as np


def get_sorted_embs(cfg: DictConfig, model_name: str, n_run: int) -> Tuple[np.ndarray, List]:
    p = parsing_parameters(cfg)
    emb_file = get_embedding_file(
        cfg=cfg,
        model_name=model_name,
        task=p.task,
        s_corpus=p.s_corpus,
        q_corpus=p.q_corpus,
        baseline=p.baseline,
        n_demos=p.n_demos[0],
        n_queries=p.n_queries,
        run_id=n_run,
    )
    assert emb_file.is_file(), f"Check embedding file at {emb_file}"
    logger.info(f"Loading embedding from {emb_file}")
    word_list, synset_list, emb_list, generation_list = get_emb_info(embedding_file=emb_file)
    sorted_embs, uids = sort_emb_by_word_id(cfg, word_list, synset_list, emb_list)
    return sorted_embs, uids


def match_rep_space(
    m_embs: np.ndarray, m_uids: List, n_embs: np.ndarray, n_uids: List
) -> Tuple[np.ndarray, np.ndarray]:
    m_embs_final = []
    n_embs_final = []
    for i in range(1854):
        if i in m_uids and i in n_uids:
            m_embs_final.append(m_embs[m_uids.index(i)])
            n_embs_final.append(n_embs[n_uids.index(i)])
    m_embs_final = np.vstack(m_embs_final)
    n_embs_final = np.vstack(n_embs_final)
    return m_embs_final, n_embs_final


def sort_emb_by_word_id(
    cfg: DictConfig, word_list: List, synset_list: List, emb_list: List, synset2uid: Dict = None
) -> Tuple[np.ndarray, List]:
    unique_id_file = CORPUS / "hmnrep" / cfg.unique_id_file
    assert unique_id_file.is_file(), f"Check unique_id_file at {unique_id_file}"
    # get word_synset_to_uid file
    ws2uid_file = CORPUS / "hmnrep" / cfg.ws2uid_file
    assert ws2uid_file.is_file(), f"Check unique_id_file at {ws2uid_file}"
    with open(ws2uid_file, mode="r") as f:
        ws2uid = json.load(f)

    # get unique word ids from word_list and synset_list
    uid_list = []
    for i in range(len(word_list)):
        ws = "_".join((word_list[i].replace(" ", "_"), synset_list[i]))
        if ws in ws2uid:
            uid = ws2uid[ws]
        else:
            assert synset2uid is not None, "Need to provide synset2uid"
            uid = synset2uid[synset_list[i]]
        uid_list.append(uid)
    # get sorted unique word ids
    with open(unique_id_file, mode="r") as f:
        lines = f.readlines()
    sorted_uids = []
    for i in range(len(lines)):
        sorted_uids.append(lines[i].strip("\n"))
    # get sorted embeddings
    sorted_emb_list = []
    uid_recs = []
    count = 0
    for i in range(len(sorted_uids)):
        w = sorted_uids[i]
        if w not in uid_list:
            continue
        else:
            idx = uid_list.index(w)
            sorted_emb_list.append(emb_list[idx])
            uid_recs.append(i)
            count += 1
    assert count == len(word_list)
    sorted_embs = np.stack(sorted_emb_list, axis=0).astype(np.float64)
    return sorted_embs, uid_recs


def get_emb_info(embedding_file: str | Path) -> Tuple[List, List, List, List]:
    emb_list = []
    word_list = []
    synset_list = []
    generation_list = []
    with open(embedding_file, mode="rb") as fp:
        results = pickle.load(fp)
        for i in range(len(results)):
            assert len(results[i]["embeddings"]) == 1, "Length of `embeddings` != 1"
            embs_for_ana = results[i]["embeddings"][0][-1]
            emb_list.append(embs_for_ana)
            word_list.append(results[i]["query_data"]["word"])
            synset_list.append(results[i]["query_data"]["synset"])
            generation_list.append(results[i]["generations"][0])
    return word_list, synset_list, emb_list, generation_list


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
    model_names = cfg.get("model", "llama3_8b")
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
    q_corpus = cfg.get("q_corpus", "things")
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
