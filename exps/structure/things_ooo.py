import json
from omegaconf import DictConfig
from pathlib import Path
import itertools
from typing import List, Tuple, Dict, Union, Callable, Any
from collections import Counter

from exps import logger, CORPUS
from exps.utils.config import merge_config
from exps.utils.log import progress_bar

from .utils import (
    get_sorted_embs,
    get_sorted_ft,
    get_sense_vectors,
    get_sorted_glove,
    get_sorted_word2vec,
    get_sorted_bert,
    match_embs_with_sensevec,
    get_embedding_file,
    parsing_parameters,
    get_result_path,
)

import numpy as np

from sklearn.metrics.pairwise import cosine_distances
from scipy.stats import spearmanr


def run_odd_one_out(cfg: DictConfig) -> None:
    cfg = merge_config(config_path=str(Path(__file__).parent), config_file="config.yaml", cfg=cfg)
    if cfg.rep_type == "llm" and cfg.loop_over_runs:
        for run in cfg.run_ids:
            cfg.n_runs = run
            get_triplet_judgment(cfg=cfg)
    elif cfg.rep_type == "bert" and cfg.get("loop_over_layers", True):
        for layer in cfg.bert_layers:
            cfg.bert_layer = layer
            get_triplet_judgment(cfg=cfg)
    else:
        get_triplet_judgment(cfg=cfg)


def run_comparison_with_sensevec(cfg: DictConfig) -> None:
    cfg = merge_config(config_path=str(Path(__file__).parent), config_file="config.yaml", cfg=cfg)
    if cfg.loop_over_runs:
        for run in cfg.run_ids:
            cfg.n_runs = run
            compare_with_sensevec(cfg)
    else:
        compare_with_sensevec(cfg)


def compare_with_sensevec(cfg: DictConfig) -> None:
    cfg.rep_type = "llm"
    result_path = get_result_path(cfg=cfg, dn="things_ooo/llm_vs_sensevec", result_dir="similarity")
    triplet_filename = Path(cfg.triplet_file).stem
    result_file = result_path / f"results_{cfg.n_runs}_{triplet_filename}.json"
    # record_file = result_path / f"record_{cfg.n_runs}_{triplet_filename}.json"

    # if result_file.is_file():
    #     logger.info(f"Results and detailed records already exist at {result_path}. Skipping computation.")
    #     return

    logger.info(f"Logging to result directory: {result_path}")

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
    sorted_sensevec, sensevec_dict, org2new_ids, missing_ids = get_sense_vectors(cfg=cfg)
    matched_embs, matched_sensevecs, org2new_ids, missing_ids = match_embs_with_sensevec(
        sorted_embs=sorted_embs,
        sense_vec_dict=sensevec_dict,
    )
    llm_result, triplet_choices = get_triplet_judgment_from_filtered_embs(
        cfg=cfg, sorted_embs=matched_embs, org2new_ids=org2new_ids, missing_ids=missing_ids
    )

    with open(result_file, mode="w") as outfile:
        json.dump(llm_result, outfile, indent=4)


def get_triplet_judgment(cfg: DictConfig) -> None:
    result_path = get_result_path(cfg=cfg, dn="things_ooo", result_dir="similarity")
    triplet_filename = Path(cfg.triplet_file).stem

    if cfg.rep_type == "bert":
        result_file = result_path / f"results_layer{cfg.bert_layer}_{cfg.n_runs}_{triplet_filename}.json"
    else:
        result_file = result_path / f"results_{cfg.n_runs}_{triplet_filename}.json"

    # if result_file.is_file():
    #     logger.info(f"Results and detailed records already exist at {result_path}. Skipping computation.")
    #     return
    # else:
    logger.info(f"Logging to result directory: {result_path} ({result_file.stem})")
    if cfg.rep_type == "llm":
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
        result, triplet_choices = get_triplet_judgment_from_embs(cfg=cfg, sorted_embs=sorted_embs)

        if cfg.get("save_detailed_ooo_record", True):
            # Save detailed choices
            record_file = result_path / f"record_{cfg.n_runs}_{triplet_filename}.json"
            with open(record_file, mode="w") as record_outfile:
                json.dump(triplet_choices, record_outfile, indent=4)

    elif cfg.rep_type == "fasttext":
        sorted_embs = get_sorted_ft(cfg=cfg)
        logger.info(f"Load embeddings from {cfg.rep_type}")
        result, triplet_choices = get_triplet_judgment_from_embs(cfg=cfg, sorted_embs=sorted_embs)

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
        result, triplet_choices = get_triplet_judgment_from_filtered_embs(
            cfg=cfg, sorted_embs=sorted_embs, org2new_ids=org2new_ids, missing_ids=missing_ids
        )

    else:
        raise ValueError(f"Unknown representation type: {cfg.rep_type}")

    with open(result_file, mode="w") as outfile:
        json.dump(result, outfile, indent=4)


def get_triplet_judgment_from_embs(
    cfg: DictConfig, sorted_embs: np.ndarray
) -> Tuple[Dict[str, float], Dict[str, Dict]]:
    """
    Get triplet judgment results based on sorted embeddings.
    """
    logger.info("Compute cosine distance matrix")
    cosine_dist_mat = cosine_distances(sorted_embs)
    logger.info("Compute distance matrix based on Spearman's rho")
    spearman_dist_mat = spearman_distance_matrix(sorted_embs)

    triplets, triplet_dict = get_triplets_from_file(cfg=cfg)

    n_total = 0
    cosine_correct = 0
    spearman_correct = 0

    ind_n_total = 0
    ind_cosine_correct = 0
    ind_spearman_correct = 0

    # Dictionary to store detailed choices for each triplet
    triplet_choices = {}
    for triplet_symbol in progress_bar(logger, triplet_dict, desc="Processing triplets", leave=True):
        triplet = list(map(int, triplet_symbol.split("_")))

        # get model predictions
        cosine_choice = get_choice_from_dist_mat(cosine_dist_mat, triplet)
        spearman_choice = get_choice_from_dist_mat(spearman_dist_mat, triplet)

        # load human choices
        human_choices = triplet_dict[triplet_symbol]
        hmn_count = Counter(human_choices)
        hmn_ooo, _ = hmn_count.most_common(1)[0]

        # Store choices for this triplet
        triplet_choices[triplet_symbol] = {
            "triplet": [int(x) for x in triplet],
            "human_choice": int(hmn_ooo),
            "human_choice_counts": {int(k): int(v) for k, v in hmn_count.items()},
            "cosine_choice": int(cosine_choice[-1].item()),
            "spearman_choice": int(spearman_choice[-1]),
            "cosine_correct": bool(cosine_choice[-1] == hmn_ooo),
            "spearman_correct": bool(spearman_choice[-1] == hmn_ooo),
        }
        # compute accuracy
        if cosine_choice[-1] == hmn_ooo:
            cosine_correct += 1
        if spearman_choice[-1] == hmn_ooo:
            spearman_correct += 1
        n_total += 1
        # individual choices
        for hc in human_choices:
            if cosine_choice[-1] == hc:
                ind_cosine_correct += 1
            if spearman_choice[-1] == hc:
                ind_spearman_correct += 1
            ind_n_total += 1

    cosine_acc = cosine_correct / n_total  # n_samples
    spearman_acc = spearman_correct / n_total
    ind_cosine_acc = ind_cosine_correct / ind_n_total
    ind_spearman_acc = ind_spearman_correct / ind_n_total
    result = {
        "cosine_acc": cosine_acc,
        "corr_spearman_acc": spearman_acc,
        "n_total": n_total,
        "ind_cosine_acc": ind_cosine_acc,
        "ind_spearman_acc": ind_spearman_acc,
        "ind_n_total": ind_n_total,
    }
    logger.info(f"Accuracy in triplet judgments: {result}")
    return result, triplet_choices


def get_triplet_judgment_from_filtered_embs(
    cfg: DictConfig, sorted_embs: np.ndarray, org2new_ids: Dict[int, int], missing_ids: List[int]
) -> Tuple[Dict[str, float], Dict[str, Dict]]:
    """
    Get triplet judgment results based on filtered embeddings, omitting triplets with missing IDs.

    Args:
        cfg: Configuration
        sorted_embs: Filtered embeddings (only those with corresponding sense vectors)
        org2new_ids: Mapping from original indices to new filtered indices
        missing_ids: List of original indices that are missing sense vectors
    """
    logger.info("Compute cosine distance matrix")
    cosine_dist_mat = cosine_distances(sorted_embs)
    logger.info("Compute distance matrix based on Spearman's rho")
    spearman_dist_mat = spearman_distance_matrix(sorted_embs)

    triplets, triplet_dict = get_triplets_from_file(cfg=cfg)

    # Filter out triplets containing missing IDs
    missing_ids_set = set(missing_ids)
    filtered_triplet_dict = {}

    for triplet_symbol, human_choices in triplet_dict.items():
        triplet = list(map(int, triplet_symbol.split("_")))
        # Check if any element in triplet is in missing_ids
        if not any(idx in missing_ids_set for idx in triplet):
            filtered_triplet_dict[triplet_symbol] = human_choices

    logger.info(f"Original triplets: {len(triplet_dict)}, Filtered triplets: {len(filtered_triplet_dict)}")
    logger.info(f"Removed {len(triplet_dict) - len(filtered_triplet_dict)} triplets containing missing IDs")

    n_total = 0
    cosine_correct = 0
    spearman_correct = 0

    ind_n_total = 0
    ind_cosine_correct = 0
    ind_spearman_correct = 0

    # Dictionary to store detailed choices for each triplet
    triplet_choices = {}

    for triplet_symbol in progress_bar(logger, filtered_triplet_dict, desc="Processing filtered triplets"):
        original_triplet = list(map(int, triplet_symbol.split("_")))

        # Map original indices to new filtered indices
        try:
            filtered_triplet = [org2new_ids[idx] for idx in original_triplet]
        except KeyError as e:
            logger.warning(f"Skipping triplet {triplet_symbol}: missing mapping for index {e}")
            continue

        # Get model predictions using filtered indices
        cosine_choice = get_choice_from_dist_mat(cosine_dist_mat, filtered_triplet)
        spearman_choice = get_choice_from_dist_mat(spearman_dist_mat, filtered_triplet)

        # Map choices back to original indices
        cosine_choice_original = [original_triplet[filtered_triplet.index(idx)] for idx in cosine_choice]
        spearman_choice_original = [
            original_triplet[filtered_triplet.index(idx)] for idx in spearman_choice
        ]

        # Load human choices
        human_choices = filtered_triplet_dict[triplet_symbol]
        hmn_count = Counter(human_choices)
        hmn_ooo, _ = hmn_count.most_common(1)[0]

        # Store choices for this triplet (using original indices for consistency)
        triplet_choices[triplet_symbol] = {
            "triplet": original_triplet,
            "human_choice": int(hmn_ooo),
            "human_choice_counts": {int(k): int(v) for k, v in hmn_count.items()},
            "cosine_choice": int(cosine_choice_original[-1]),
            "spearman_choice": int(spearman_choice_original[-1]),
            "cosine_correct": bool(cosine_choice_original[-1] == hmn_ooo),
            "spearman_correct": bool(spearman_choice_original[-1] == hmn_ooo),
        }

        # Compute accuracy
        if cosine_choice_original[-1] == hmn_ooo:
            cosine_correct += 1
        if spearman_choice_original[-1] == hmn_ooo:
            spearman_correct += 1
        n_total += 1

        # individual choices
        for hc in human_choices:
            if cosine_choice_original[-1] == hc:
                ind_cosine_correct += 1
            if spearman_choice_original[-1] == hc:
                ind_spearman_correct += 1
            ind_n_total += 1

    if n_total == 0:
        logger.warning("No valid triplets found after filtering!")
        return {"cosine_acc": 0.0, "corr_spearman_acc": 0.0, "n_total": 0}, {}

    cosine_acc = cosine_correct / n_total
    spearman_acc = spearman_correct / n_total
    ind_cosine_acc = ind_cosine_correct / ind_n_total
    ind_spearman_acc = ind_spearman_correct / ind_n_total
    result = {
        "cosine_acc": cosine_acc,
        "corr_spearman_acc": spearman_acc,
        "n_total": n_total,
        "n_filtered_out": len(triplet_dict) - len(filtered_triplet_dict),
        "ind_cosine_acc": ind_cosine_acc,
        "ind_spearman_acc": ind_spearman_acc,
        "ind_n_total": ind_n_total,
    }
    logger.info(f"Accuracy in filtered triplet judgments: {result}")
    return result, triplet_choices


def get_choice_from_dist_mat(dist_mat: np.ndarray, triplet: Union[Tuple, List]) -> np.ndarray:
    combs = list(itertools.combinations(triplet, 2))
    dists = [dist_mat[comb[0], comb[1]] for comb in combs]
    positive = combs[np.argmin(dists)]
    ooo = list(set(triplet).difference(set(positive)))
    choice = np.hstack((positive, ooo))
    return choice


def get_pairwise_choice(
    triplet_embs: np.ndarray, triplet: np.ndarray | List, metric: str = "spearman"
) -> np.ndarray:
    if metric == "cosine":
        dist_mat = cosine_distances(triplet_embs)
    elif metric == "spearman":
        dist_mat = np.full((len(triplet_embs), len(triplet_embs)), np.nan)
        for i in range(len(triplet_embs)):
            for j in range(i + 1, len(triplet_embs)):
                spearman_sim, p = spearmanr(triplet_embs[i], triplet_embs[j])
                dist_mat[i, j] = 1 - spearman_sim
                dist_mat[j, i] = 1 - spearman_sim
        np.fill_diagonal(dist_mat, 0)
    elif metric == "inner":
        dist_mat = -triplet_embs.dot(triplet_embs.T)
    else:
        raise ValueError(f"Unknown distance metric: {metric}")
    combs = list(itertools.combinations(np.arange(len(triplet)), 2))
    dists = [dist_mat[comb[0], comb[1]] for comb in combs]
    positive = [triplet[i] for i in combs[np.argmin(dists)]]
    ooo = list(set(triplet).difference(set(positive)))
    choice = np.hstack((positive, ooo))
    return choice


def get_uid2idx(cfg: DictConfig) -> Dict[str, int]:
    unique_id_file = CORPUS / "hmnrep" / cfg.unique_id_file
    assert unique_id_file.is_file(), f"Check unique_id_file at {unique_id_file}"
    with open(unique_id_file, mode="r") as f:
        lines = f.readlines()
    sorted_uids = []
    for i in range(len(lines)):
        sorted_uids.append(lines[i].strip("\n"))
    uid2idx = {uid: idx for idx, uid in enumerate(sorted_uids)}
    return uid2idx


def get_triplets_from_file(cfg: DictConfig) -> Tuple[List[np.ndarray], Dict[str, List[int]]]:
    triplet_file = CORPUS / "hmnrep" / cfg.triplet_file
    triplets = _read_triplets_from_file(triplet_file)
    triplet_dict = _get_triplet_dict(triplets)
    return triplets, triplet_dict


def _get_triplet_dict(triplets: List[np.ndarray]) -> Dict[str, List[int]]:
    triplet_dict = dict()
    for triplet in triplets:
        triplet_symbol = "_".join([str(i) for i in np.sort(triplet).tolist()])
        choice = triplet[-1]
        triplet_dict.setdefault(triplet_symbol, []).append(choice)
    return triplet_dict


def _read_triplets_from_file(triplet_file: Path) -> List[np.ndarray]:
    assert triplet_file.is_file(), f"Check triplet file at {triplet_file}"
    with open(triplet_file, mode="r") as f:
        lines = f.readlines()
    triplets = []
    for i in range(len(lines)):
        t = lines[i].split()
        triplet = np.array([int(i) for i in t])
        triplets.append(triplet)
    return triplets


def rank_tensor(x: np.ndarray) -> np.ndarray:
    """
    Returns the rank of each element in the array, treating rows as independent samples.
    """
    return np.argsort(np.argsort(x, axis=-1), axis=-1).astype(np.float64)


def spearmanr_matrix(x: np.ndarray) -> np.ndarray:
    """
    Computes the Spearman rank correlation matrix for all pairs of rows in x.
    Arguments:
    - x: Array of shape [n_samples, n_features].
    Returns:
    - Spearman rank correlation matrix of shape [n_samples, n_samples].
    """
    # Rank the tensor along each row
    x_ranked = rank_tensor(x)

    # Subtract mean for each row (center the data)
    x_mean = x_ranked.mean(axis=-1, keepdims=True)
    x_centered = x_ranked - x_mean

    # Compute dot product (covariance matrix) between all pairs of rows
    covariance_matrix = np.dot(x_centered, x_centered.T)

    # Compute the standard deviations for each row
    stddevs = np.sqrt(np.sum(x_centered**2, axis=-1, keepdims=True))

    # Normalize covariance to get the Pearson correlation between the ranked rows
    spearman_corr_matrix = covariance_matrix / (stddevs @ stddevs.T)

    return spearman_corr_matrix


def spearman_distance_matrix(embs: np.ndarray) -> np.ndarray:
    """
    Computes the Spearman distance matrix.
    """
    # Compute Spearman correlation matrix for all pairs
    spearman_corr_matrix = spearmanr_matrix(embs)

    # Convert correlation to distance: distance = 1 - correlation
    spearman_dist_matrix = 1 - spearman_corr_matrix

    return spearman_dist_matrix
