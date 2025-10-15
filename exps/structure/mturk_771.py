import json
from omegaconf import DictConfig
from pathlib import Path
import pickle
from typing import Dict, List

from exps import logger, CORPUS
from exps.utils.config import merge_config
from .utils import get_embedding_file, get_result_path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine
from scipy.stats import spearmanr


def run_mturk_771(cfg: DictConfig):
    cfg = merge_config(config_path=str(Path(__file__).parent), config_file="config.yaml", cfg=cfg)
    if cfg.rep_type == "llm":
        if cfg.loop_over_runs:
            for run in cfg.run_ids:
                cfg.n_runs = run
                mturk_771(cfg=cfg)
        else:
            mturk_771(cfg=cfg)
    elif cfg.rep_type == "fasttext":
        mturk_771_ft(cfg=cfg)
    elif cfg.rep_type == "sensevec":
        mturk_771_sensevec(cfg=cfg)
    elif cfg.rep_type == "glove":
        mturk_771_glove(cfg=cfg)
    elif cfg.rep_type in ["w2v", "word2vec"]:
        mturk_771_w2v(cfg=cfg)
    elif cfg.rep_type == "bert" and cfg.get("loop_over_layers", True):
        for layer in cfg.bert_layers:
            cfg.bert_layer = layer
            mturk_771_bert(cfg=cfg)
    else:
        raise ValueError(f"Unknown representation type: {cfg.rep_type}")


def mturk_771(cfg: DictConfig) -> None:
    result_path = get_result_path(cfg=cfg, dn="mturk_771", result_dir="similarity")
    logger.info(f"Logging to result directory: {result_path}")
    if (result_path / f"results_{cfg.n_runs}.json").is_file():
        logger.info(f"Results already exist at {(result_path / f'results_{cfg.n_runs}.json')}")
        return
    else:
        word2emb = get_word2emb(cfg=cfg)
        mturk_771_file = CORPUS / cfg.mturk_771_file
        df = pd.read_csv(mturk_771_file, sep="\t", names=["word1", "word2", "sim"], header=None)

        cosine_sim_recs = []
        spearman_sim_recs = []
        hmn_sim_recs = []

        for i in range(len(df)):
            curr_df = df.loc[i]
            word1, word2 = curr_df.word1, curr_df.word2
            hmn_sim = curr_df.sim.item()
            emb1, emb2 = word2emb[word1], word2emb[word2]
            hmn_sim_recs.append(hmn_sim)

            llm_cosine_sim = 1 - cosine(emb1, emb2)
            cosine_sim_recs.append(float(llm_cosine_sim))

            llm_spearman_sim = spearmanr(emb1, emb2)[0]
            spearman_sim_recs.append(llm_spearman_sim.item())

        cosine_corr, cosine_p = spearmanr(cosine_sim_recs, hmn_sim_recs)
        spearman_corr, spearman_p = spearmanr(spearman_sim_recs, hmn_sim_recs)
        result = {
            "cosine_spearman_rho": cosine_corr.item(),
            "cosine_spearman_p_value": cosine_p.item(),
            "spearman_spearman_rho": spearman_corr.item(),
            "spearman_spearman_p_value": spearman_p.item(),
        }
        logger.info(f"Accuracy in MTurk-771 task (RUN: {cfg.n_runs}): {result}")
        with open(result_path / f"results_{cfg.n_runs}.json", mode="w") as outfile:
            json.dump(result, outfile)


def mturk_771_ft(cfg: DictConfig) -> None:
    result_path = get_result_path(cfg=cfg, dn="mturk_771", result_dir="similarity")
    logger.info(f"Logging to result directory: {result_path}")

    import fasttext

    ft_file = CORPUS / "static_wv" / cfg.fasttext_file
    ft = fasttext.load_model(str(ft_file))
    mturk_771_file = CORPUS / cfg.mturk_771_file
    df = pd.read_csv(mturk_771_file, sep="\t", names=["word1", "word2", "sim"], header=None)
    cosine_sim_recs = []
    spearman_sim_recs = []
    hmn_sim_recs = []
    for i in range(len(df)):
        row = df.iloc[i]
        word1_emb = ft.get_word_vector(row.word1)
        word2_emb = ft.get_word_vector(row.word2)

        cosine_sim = 1 - cosine(word1_emb, word2_emb).item()
        spearman_sim = spearmanr(word1_emb, word2_emb)[0].item()

        cosine_sim_recs.append(cosine_sim)
        spearman_sim_recs.append(spearman_sim)

        hmn_sim = row.sim.item()
        hmn_sim_recs.append(hmn_sim)

    cosine_corr_rank, cosine_p = spearmanr(cosine_sim_recs, hmn_sim_recs)
    spearman_corr_rank, spearman_p = spearmanr(spearman_sim_recs, hmn_sim_recs)
    result = {
        "cosine_spearman_rho": cosine_corr_rank.item(),
        "cosine_spearman_p_value": cosine_p.item(),
        "spearman_spearman_rho": spearman_corr_rank.item(),
        "spearman_spearman_p_value": spearman_p.item(),
    }
    logger.info(f"Accuracy in MTurk-771 task (fastText): {result}")
    with open(result_path / "results.json", mode="w") as outfile:
        json.dump(result, outfile)


def mturk_771_glove(cfg: DictConfig) -> None:
    result_path = get_result_path(cfg=cfg, dn="mturk_771", result_dir="similarity")
    logger.info(f"Logging to result directory: {result_path}")

    from gensim.models import KeyedVectors

    glove_file = CORPUS / "static_wv" / cfg.glove_file
    glove_kv = KeyedVectors.load_word2vec_format(str(glove_file), binary=False, no_header=True)

    mturk_771_file = CORPUS / cfg.mturk_771_file
    df = pd.read_csv(mturk_771_file, sep="\t", names=["word1", "word2", "sim"], header=None)
    cosine_sim_recs = []
    spearman_sim_recs = []
    hmn_sim_recs = []
    for i in range(len(df)):
        row = df.iloc[i]

        word1, word2 = row.word1, row.word2

        if word1 not in glove_kv or word2 not in glove_kv:
            logger.warning(f"Word '{word1}' or '{word2}' not found in GloVe vectors, skipping...")
            continue

        hmn_sim = row.sim.item()
        hmn_sim_recs.append(hmn_sim)

        word1_emb = glove_kv[word1]
        word2_emb = glove_kv[word2]

        cosine_sim = 1 - cosine(word1_emb, word2_emb).item()
        spearman_sim = spearmanr(word1_emb, word2_emb)[0].item()

        cosine_sim_recs.append(cosine_sim)
        spearman_sim_recs.append(spearman_sim)

    cosine_corr_rank, cosine_p = spearmanr(cosine_sim_recs, hmn_sim_recs)
    spearman_corr_rank, spearman_p = spearmanr(spearman_sim_recs, hmn_sim_recs)
    result = {
        "cosine_spearman_rho": cosine_corr_rank.item(),
        "cosine_spearman_p_value": cosine_p.item(),
        "spearman_spearman_rho": spearman_corr_rank.item(),
        "spearman_spearman_p_value": spearman_p.item(),
    }
    logger.info(f"Accuracy in MTurk-771 task (Glove): {result}")
    with open(result_path / "results.json", mode="w") as outfile:
        json.dump(result, outfile)


def mturk_771_w2v(cfg: DictConfig) -> None:
    result_path = get_result_path(cfg=cfg, dn="mturk_771", result_dir="similarity")
    logger.info(f"Logging to result directory: {result_path}")

    from gensim.models import KeyedVectors

    w2v_file = CORPUS / "static_wv" / cfg.word2vec_file
    w2v_kv = KeyedVectors.load_word2vec_format(w2v_file, binary=True)

    mturk_771_file = CORPUS / cfg.mturk_771_file
    df = pd.read_csv(mturk_771_file, sep="\t", names=["word1", "word2", "sim"], header=None)
    cosine_sim_recs = []
    spearman_sim_recs = []
    hmn_sim_recs = []
    for i in range(len(df)):
        row = df.iloc[i]
        word1, word2 = row.word1, row.word2

        if word1 not in w2v_kv or word2 not in w2v_kv:
            logger.warning(f"Word '{word1}' or '{word2}' not found in word2vec vectors, skipping...")
            continue

        hmn_sim = row.sim.item()
        hmn_sim_recs.append(hmn_sim)

        word1_emb = w2v_kv[word1]
        word2_emb = w2v_kv[word2]

        cosine_sim = 1 - cosine(word1_emb, word2_emb).item()
        spearman_sim = spearmanr(word1_emb, word2_emb)[0].item()

        cosine_sim_recs.append(cosine_sim)
        spearman_sim_recs.append(spearman_sim)

    cosine_corr_rank, cosine_p = spearmanr(cosine_sim_recs, hmn_sim_recs)
    spearman_corr_rank, spearman_p = spearmanr(spearman_sim_recs, hmn_sim_recs)
    result = {
        "cosine_spearman_rho": cosine_corr_rank.item(),
        "cosine_spearman_p_value": cosine_p.item(),
        "spearman_spearman_rho": spearman_corr_rank.item(),
        "spearman_spearman_p_value": spearman_p.item(),
    }
    logger.info(f"Accuracy in MTurk-771 task (word2vec): {result}")
    with open(result_path / "results.json", mode="w") as outfile:
        json.dump(result, outfile)


def mturk_771_bert(cfg: DictConfig) -> None:
    result_path = get_result_path(cfg=cfg, dn="mturk_771", result_dir="similarity")
    logger.info(f"Logging to result directory: {result_path}")

    from gensim.models import KeyedVectors

    bert_file = CORPUS / "static_wv" / cfg.bert_file
    bert_kv = KeyedVectors.load_word2vec_format(bert_file, binary=False)

    mturk_771_file = CORPUS / cfg.mturk_771_file
    df = pd.read_csv(mturk_771_file, sep="\t", names=["word1", "word2", "sim"], header=None)
    cosine_sim_recs = []
    spearman_sim_recs = []
    hmn_sim_recs = []
    for i in range(len(df)):
        row = df.iloc[i]
        word1, word2 = row.word1, row.word2

        if word1 not in bert_kv or word2 not in bert_kv:
            logger.warning(f"Word '{word1}' or '{word2}' not found in BERT vectors, skipping...")
            continue

        hmn_sim = row.sim.item()
        hmn_sim_recs.append(hmn_sim)

        word1_emb = bert_kv[word1]
        word2_emb = bert_kv[word2]

        cosine_sim = 1 - cosine(word1_emb, word2_emb).item()
        spearman_sim = spearmanr(word1_emb, word2_emb)[0].item()

        cosine_sim_recs.append(cosine_sim)
        spearman_sim_recs.append(spearman_sim)

    cosine_corr_rank, cosine_p = spearmanr(cosine_sim_recs, hmn_sim_recs)
    spearman_corr_rank, spearman_p = spearmanr(spearman_sim_recs, hmn_sim_recs)
    result = {
        "cosine_spearman_rho": cosine_corr_rank.item(),
        "cosine_spearman_p_value": cosine_p.item(),
        "spearman_spearman_rho": spearman_corr_rank.item(),
        "spearman_spearman_p_value": spearman_p.item(),
    }
    logger.info(f"Accuracy in MTurk-771 task (BERT): {result}")
    with open(result_path / f"results_layer{cfg.bert_layer}.json", mode="w") as outfile:
        json.dump(result, outfile)


def mturk_771_sensevec(cfg: DictConfig) -> None:
    from exps.models.sensevec import (
        load_sense_vectors,
        load_word2sense_map,
        get_all_sense_vectors,
    )

    result_path = get_result_path(cfg=cfg, dn="mturk_771", result_dir="similarity")
    logger.info(f"Logging to result directory: {result_path}")

    # Load sense vectors
    sv_file = CORPUS / "static_wv" / cfg.sensevec_file
    kv = load_sense_vectors(sv_file, use_mmap=False)

    mturk_771_file = CORPUS / cfg.mturk_771_file
    df = pd.read_csv(mturk_771_file, sep="\t", names=["word1", "word2", "sim"], header=None)

    cosine_sim_recs_init = []
    spearman_sim_recs_init = []
    cosine_sim_recs_max = []
    spearman_sim_recs_max = []
    cosine_sim_recs_mean = []
    spearman_sim_recs_mean = []
    hmn_sim_recs = []

    sense_list_file = CORPUS / "static_wv" / cfg.sense_list_file
    word_to_senses = load_word2sense_map(sense_list_file)

    def compute_pairwise_similarities(vecs1: List[np.ndarray], vecs2: List[np.ndarray], sim_func: str):
        """Compute all pairwise similarities between two sets of vectors."""
        similarities = []
        for v1 in vecs1:
            for v2 in vecs2:
                if sim_func == "cosine":
                    sim = 1 - cosine(v1, v2).item()
                elif sim_func == "spearman":
                    sim = spearmanr(v1, v2)[0].item()
                similarities.append(sim)
        return similarities

    for i in range(len(df)):
        row = df.iloc[i]
        word1, word2 = row.word1, row.word2

        # Get all sense vectors for both words
        word1_vectors = get_all_sense_vectors(word1, kv, word_to_senses=word_to_senses)
        word2_vectors = get_all_sense_vectors(word2, kv, word_to_senses=word_to_senses)

        if not word1_vectors or not word2_vectors:
            logger.warning(f"No sense vectors found for '{word1}' or '{word2}', skipping...")
            continue

        hmn_sim = row.sim.item()
        hmn_sim_recs.append(hmn_sim)

        # Method 1: First sense (init)
        word1_init = word1_vectors[0]
        word2_init = word2_vectors[0]

        cosine_sim_init = 1 - cosine(word1_init, word2_init).item()
        spearman_sim_init = spearmanr(word1_init, word2_init)[0].item()

        cosine_sim_recs_init.append(float(cosine_sim_init))
        spearman_sim_recs_init.append(float(spearman_sim_init))

        # Method 2: Maximum similarity
        cosine_similarities = compute_pairwise_similarities(word1_vectors, word2_vectors, "cosine")
        spearman_similarities = compute_pairwise_similarities(word1_vectors, word2_vectors, "spearman")

        cosine_sim_max = max(cosine_similarities)
        spearman_sim_max = max(spearman_similarities)

        cosine_sim_recs_max.append(float(cosine_sim_max))
        spearman_sim_recs_max.append(float(spearman_sim_max))

        # Method 3: Mean similarity
        cosine_sim_mean = np.mean(cosine_similarities)
        spearman_sim_mean = np.mean(spearman_similarities)

        cosine_sim_recs_mean.append(float(cosine_sim_mean))
        spearman_sim_recs_mean.append(float(spearman_sim_mean))

    # Compute correlations for all three methods
    # Method 1: Init
    cosine_corr_init, cosine_p_init = spearmanr(cosine_sim_recs_init, hmn_sim_recs)
    spearman_corr_init, spearman_p_init = spearmanr(spearman_sim_recs_init, hmn_sim_recs)

    # Method 2: Max
    cosine_corr_max, cosine_p_max = spearmanr(cosine_sim_recs_max, hmn_sim_recs)
    spearman_corr_max, spearman_p_max = spearmanr(spearman_sim_recs_max, hmn_sim_recs)

    # Method 3: Mean
    cosine_corr_mean, cosine_p_mean = spearmanr(cosine_sim_recs_mean, hmn_sim_recs)
    spearman_corr_mean, spearman_p_mean = spearmanr(spearman_sim_recs_mean, hmn_sim_recs)

    result = {
        "init": {
            "cosine_spearman_rho": cosine_corr_init.item(),
            "cosine_spearman_p_value": cosine_p_init.item(),
            "spearman_spearman_rho": spearman_corr_init.item(),
            "spearman_spearman_p_value": spearman_p_init.item(),
        },
        "max": {
            "cosine_spearman_rho": cosine_corr_max.item(),
            "cosine_spearman_p_value": cosine_p_max.item(),
            "spearman_spearman_rho": spearman_corr_max.item(),
            "spearman_spearman_p_value": spearman_p_max.item(),
        },
        "mean": {
            "cosine_spearman_rho": cosine_corr_mean.item(),
            "cosine_spearman_p_value": cosine_p_mean.item(),
            "spearman_spearman_rho": spearman_corr_mean.item(),
            "spearman_spearman_p_value": spearman_p_mean.item(),
        },
    }

    logger.info(f"Accuracy in MTurk-771 task (SenseVec): {result}")
    with open(result_path / "results.json", mode="w") as outfile:
        json.dump(result, outfile)


def get_word2emb(cfg: DictConfig) -> Dict:
    word2emb = dict()
    emb_file = get_embedding_file(
        cfg=cfg,
        model_name=cfg.model,
        task=cfg.get("task", "d2w"),
        s_corpus=cfg.get("s_corpus", "wordnet"),
        q_corpus=cfg.get("q_corpus", "mturk771"),
        baseline=cfg.get("baseline", None),
        n_demos=cfg.get("n_demos", 24),
        n_queries=cfg.get("n_queries", 0),
        run_id=cfg.get("n_runs", 0),
    )
    with open(emb_file, "rb") as f:
        emb_res = pickle.load(f)
        emb_res = emb_res["results"]
    for res in emb_res:
        word = res["query_data"]["word"]
        emb = res["embeddings"][0][-1].astype(np.float64)
        assert word not in word2emb, f"Duplicated word: {word}"
        word2emb[word] = emb
    return word2emb
