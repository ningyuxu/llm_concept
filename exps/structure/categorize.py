import json
from typing import List, Dict, Callable, Any
import pickle
from omegaconf import DictConfig
from pathlib import Path
from exps import logger, CORPUS
from exps.utils.config import merge_config

from .utils import (
    get_sorted_ft,
    get_sorted_embs,
    get_sense_vectors,
    get_sorted_glove,
    get_sorted_word2vec,
    get_sorted_bert,
    get_sorted_spose,
    get_embedding_file,
    parsing_parameters,
    get_result_path,
)
from .categorization import proto_categorize, ex_categorize, rel_categorize

import pandas as pd
import numpy as np


THINGS_RMCAT = [2, 5, 7, 8, 11, 14, 25]
# remove:
# - bird 2
# - clothing accessory 5
# - dessert 7
# - drink 8
# - fruit 11
# - insect 14
# - vegetable 25

THINGSPLUS_RMCAT = [
    "bird",
    "breakfast food",
    "candy",
    "condiment",
    "farm animal",
    "fruit",
    "insect",
    "mammal",
    "outerwear",
    "sea animal",
    "women's clothing",
]


def categorize(cfg: DictConfig) -> None:
    cfg = merge_config(config_path=str(Path(__file__).parent), config_file="config.yaml", cfg=cfg)
    if cfg.loop_over_runs and cfg.rep_type == "llm":
        for run in cfg.run_ids:
            cfg.n_runs = run
            run_categorize(cfg=cfg)
    elif cfg.rep_type == "bert" and cfg.get("loop_over_layers", True):
        for layer in cfg.bert_layers:
            cfg.bert_layer = layer
            run_categorize(cfg=cfg)
    else:
        run_categorize(cfg=cfg)


def run_categorize(cfg: DictConfig) -> None:
    if cfg.rep_type == "fasttext":
        sorted_embs = get_sorted_ft(cfg=cfg)
        missing_ids = []
        org2new_ids = None
    elif cfg.rep_type in ["sensevec", "glove", "w2v", "word2vec", "bert"]:
        LOADERS: dict[str, Callable[[Any], tuple]] = {
            "sensevec": get_sense_vectors,
            "glove": get_sorted_glove,
            "w2v": get_sorted_word2vec,
            "word2vec": get_sorted_word2vec,
            "bert": get_sorted_bert,
        }
        loader_fn = LOADERS[cfg.rep_type]
        logger.info(f"Loading {cfg.rep_type} vectors")
        sorted_embs, emb_dict, org2new_ids, missing_ids = loader_fn(cfg=cfg)
    elif cfg.rep_type == "spose":
        sorted_embs = get_sorted_spose(cfg=cfg)
        missing_ids = []
        org2new_ids = None
    else:
        assert cfg.rep_type == "llm", f"Unknown rep_type {cfg.rep_type}"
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
        sorted_embs, _, _, _ = get_sorted_embs(cfg=cfg, embedding_file=emb_file)
        missing_ids = []
        org2new_ids = None

    metric = cfg.get("metric", "spearman")
    for dn in cfg.cat_method:
        result_path = get_result_path(cfg=cfg, dn=dn, result_dir="categorization")  # categorization

        if cfg.rep_type == "bert":
            result_file = (
                result_path / f"accuracy_{metric}_layer{cfg.bert_layer}_{cfg.n_runs}_{cfg.cat_dataset}.json"
            )
        else:
            result_file = result_path / f"accuracy_{metric}_{cfg.n_runs}_{cfg.cat_dataset}.json"

        logger.info(f"Logging to result file: {result_file}")
        if result_file.is_file():
            logger.info(f">>> {result_file} exists. Skipping to next...")
        else:
            categories = _load_categories(cfg=cfg, dataset_name=cfg.cat_dataset)
            cat_mat = get_category_mat(cfg=cfg, exclude_mul=True, dataset_name=cfg.cat_dataset)
            # Filter out missing entries for word vectors (e.g., sensevec, word2vec, and glove)
            if missing_ids:
                logger.info(f"Filtering out {len(missing_ids)} missing entries")
                # Remove rows corresponding to missing IDs
                valid_indices = [i for i in cat_mat.index if i not in missing_ids]
                cat_mat = cat_mat.loc[valid_indices]

                remaining_categories = _get_remaining_categories(
                    cfg=cfg, categories=categories, cat_mat=cat_mat
                )

                # Get embeddings for valid indices only
                assert org2new_ids is not None, (
                    "org2new_ids should not be None when missing_ids are present"
                )
                # Map original indices to new indices for embeddings
                valid_emb_indices = [org2new_ids[i] for i in valid_indices if i in org2new_ids]
                embs = sorted_embs[valid_emb_indices]

            else:
                remaining_categories = _get_remaining_categories(
                    cfg=cfg, categories=categories, cat_mat=cat_mat
                )

                embs = sorted_embs[cat_mat.index]

            labels = np.where(cat_mat.to_numpy() == 1)[1]

            if dn.startswith("proto"):
                results = proto_categorize(embs=embs, labels=labels, metric=metric)
            elif dn.startswith("ex"):
                results = ex_categorize(embs=embs, labels=labels, metric=metric)
            elif dn.startswith("rel"):
                cat_embs = get_rel_cat_embs(cfg=cfg, categories=remaining_categories)
                results = rel_categorize(embs=embs, cat_embs=cat_embs, labels=labels, metric=metric)
            else:
                raise ValueError(f"Unknown category method: {dn}")

            with open(result_file, mode="w") as outfile:
                json.dump(results, outfile)


def get_category_mat(
    cfg: DictConfig, exclude_mul: bool = True, dataset_name: str = "things"
) -> pd.DataFrame:
    category_file = CORPUS / "hmnrep" / cfg.category_file[dataset_name]

    if dataset_name == "things":
        cat_df = pd.read_csv(category_file)
        # Remove categories that are subcategories of other categories
        cat_df = cat_df.drop(columns=[f"Var{c}" for c in THINGS_RMCAT])
    elif dataset_name == "thingsplus":
        cat_df = pd.read_csv(category_file, sep="\t")
        # Remove categories that are subcategories of other categories
        cat_df = cat_df.drop(columns=THINGSPLUS_RMCAT + ["uniqueID", "Word"])
    else:
        raise ValueError(f"Unknown category dataset {dataset_name}")

    # Exclude objects that are part of multiple categories (unless subcategory)
    if exclude_mul:
        cat_df[cat_df.sum(axis=1) > 1] = 0
    # Remove categories with too few items (less than 10)
    rec = cat_df.sum(axis=0) < 10
    rm_cat = rec[rec].index.to_list()
    cat_df[rm_cat] = 0
    # Reduce to relevant objects
    cat_df = cat_df.loc[:, (cat_df != 0).any(axis=0)]
    cat_df = cat_df.loc[(cat_df != 0).any(axis=1), :]
    return cat_df


def get_rel_cat_embs(cfg: DictConfig, categories: List) -> np.ndarray:
    if cfg.rep_type == "llm":
        cat2emb = get_category_embs(cfg=cfg)
        cat_embs = np.stack([cat2emb[cat] for cat in categories], axis=0)
    elif cfg.rep_type == "fasttext":
        import fasttext

        cat_embs = []
        ft_file = CORPUS / "static_wv" / cfg.fasttext_file
        ft = fasttext.load_model(str(ft_file))
        for cat in categories:
            cat_embs.append(ft.get_word_vector(cat))
        cat_embs = np.stack(cat_embs, axis=0)
    elif cfg.rep_type == "glove":
        from gensim.models import KeyedVectors

        cat_embs = []
        glove_file = CORPUS / "static_wv" / cfg.glove_file
        glove_kv = KeyedVectors.load_word2vec_format(str(glove_file), binary=False, no_header=True)
        for cat in categories:
            if cat in glove_kv:
                cat_embs.append(glove_kv[cat])
            else:
                logger.warning(f"Category '{cat}' not found in GloVe embeddings")
                # Use zero vector or skip - depending on your preference
                cat_embs.append(np.zeros(glove_kv.vector_size))
        cat_embs = np.stack(cat_embs, axis=0)
    elif cfg.rep_type in ["w2v", "word2vec"]:
        from gensim.models import KeyedVectors

        cat_embs = []
        w2v_file = CORPUS / "static_wv" / cfg.word2vec_file
        kv = KeyedVectors.load_word2vec_format(w2v_file, binary=True)
        for cat in categories:
            if cat in kv:
                cat_embs.append(kv[cat])
            else:
                logger.warning(f"Category '{cat}' not found in Word2Vec embeddings")
                # Use zero vector or skip - depending on your preference
                cat_embs.append(np.zeros(kv.vector_size))
        cat_embs = np.stack(cat_embs, axis=0)

    elif cfg.rep_type == "bert":
        from gensim.models import KeyedVectors

        cat_embs = []
        bert_file = CORPUS / "static_wv" / cfg.bert_file
        bert_kv = KeyedVectors.load_word2vec_format(bert_file, binary=False)
        for cat in categories:
            if cat in bert_kv:
                cat_embs.append(bert_kv[cat])
            elif cat.replace(" ", "_") in bert_kv:
                cat_embs.append(bert_kv[cat.replace(" ", "_")])
            else:
                logger.warning(f"Category '{cat}' not found in BERT embeddings")
                # Use zero vector or skip - depending on your preference
                cat_embs.append(np.zeros(bert_kv.vector_size))
        cat_embs = np.stack(cat_embs, axis=0)

    elif cfg.rep_type == "sensevec":
        from gensim.models import KeyedVectors
        from exps.models.sensevec import load_sense_vectors, load_word2sense_map, vector_by_word_and_index

        cat_embs = []
        sv_file = CORPUS / "static_wv" / cfg.sensevec_file
        kv = load_sense_vectors(sv_file, use_mmap=False)

        sense_list_file = CORPUS / "static_wv" / cfg.sense_list_file
        word_to_senses = load_word2sense_map(sense_list_file)

        def get_all_sense_vectors(word: str, kv: KeyedVectors):
            """Get all available sense vectors for a word using the sense list."""
            vectors = []
            if word in word_to_senses:
                for sense_idx in word_to_senses[word]:
                    vec = vector_by_word_and_index(kv, word=word, sense_idx=sense_idx)
                    if vec is not None:
                        vectors.append(vec)
            return vectors

        for cat in categories:
            # For sensevec, we need to find the appropriate sense key for each category
            # This might require additional mapping or using the first sense
            sense_vecs = get_all_sense_vectors(cat.replace(" ", "_"), kv)

            if len(sense_vecs) > 0:
                cat_embs.append(sense_vecs[0])
            else:
                logger.warning(f"Category '{cat}' not found in SenseVec embeddings")
                # Use zero vector or skip - depending on your preference
                cat_embs.append(np.zeros(kv.vectors.shape[1]))
        cat_embs = np.stack(cat_embs, axis=0)
    else:
        raise ValueError(f"Unknown rep_type: {cfg.rep_type}")
    return cat_embs


def get_category_embs(
    cfg: DictConfig,
) -> Dict[str, np.ndarray]:
    p = parsing_parameters(cfg)
    emb_file = get_embedding_file(
        cfg=cfg,
        model_name=cfg.model,
        task=p.task,
        s_corpus=p.s_corpus,
        q_corpus=cfg.category_emb_dir[cfg.cat_dataset],
        baseline=p.baseline,
        n_demos=p.n_demos[0],
        n_queries=p.n_queries,
        run_id=p.n_runs,
    )
    with open(emb_file, "rb") as f:
        results = pickle.load(f)
    cat2emb = dict()
    if "results" in results:
        results = results["results"]
    for i in range(len(results)):
        embs_for_ana = results[i]["embeddings"][0][-1].astype(np.float64)
        category = results[i]["query_data"]["word"]
        cat2emb[category] = embs_for_ana
    return cat2emb


def _load_categories(cfg: DictConfig, dataset_name: str = "things") -> List[str]:
    if dataset_name == "things":
        cat_file = CORPUS / "hmnrep" / "categories.txt"
        with open(cat_file, mode="r") as f:
            lines = f.readlines()
        categories = lines[0].strip("\n").split(",")
    elif dataset_name == "thingsplus":
        cat_file = CORPUS / "hmnrep" / cfg.category_file[dataset_name]
        cat_df = pd.read_csv(cat_file, sep="\t")
        cat_df = cat_df.drop(columns=["uniqueID", "Word"])
        categories = cat_df.columns.tolist()
    else:
        raise ValueError(f"Unknown category dataset {dataset_name}")
    return categories


def _get_remaining_categories(cfg: DictConfig, categories: List[str], cat_mat: pd.DataFrame) -> List[str]:
    # Update remaining categories after filtering
    if cfg.cat_dataset == "things":
        # For things dataset, we use Var1, Var2, ..., VarN
        remaining_categories = [
            category
            for idx, category in enumerate(categories)
            if f"Var{idx + 1}" in cat_mat.columns.tolist()
        ]
    elif cfg.cat_dataset == "thingsplus":
        # For thingsplus dataset, we use category names directly
        remaining_categories = [
            category for idx, category in enumerate(categories) if category in cat_mat.columns.tolist()
        ]
    else:
        raise ValueError(f"Unknown category dataset {cfg.cat_dataset}")
    return remaining_categories
