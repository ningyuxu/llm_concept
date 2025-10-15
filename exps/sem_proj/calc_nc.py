from omegaconf import DictConfig
from typing import Tuple
from pathlib import Path
import json
import string, copy

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from exps import logger, OUTPUT, CORPUS
from exps.utils.config import merge_config

from .human_vs_llm import get_cf_extremes


RM_CAT_FEAT_PAIRS = [
    "cities_temperature", "cities_wealth", "cities_age",
    "cities_wealth", "clothing_arousal", "clothing_size",
]


def calc_nc(cfg: DictConfig) -> None:
    cfg = merge_config(
        config_path=str(Path(__file__).parent),
        config_file="config.yaml",
        cfg=cfg
    )
    remove_extremes = cfg.get("remove_extremes", False)
    if remove_extremes:
        out_dir = OUTPUT / cfg.experiment / "noise_ceiling" / "rm_extremes"
    else:
        out_dir = OUTPUT / cfg.experiment / "noise_ceiling"
    out_dir.mkdir(exist_ok=True, parents=True)
    logger.info(f"Logging to {out_dir}")

    result_recs = dict()
    catFeatPair_file = CORPUS / "semantic_proj" / "catFeatPairs.txt"
    cat_feat_pairs = []
    with open(catFeatPair_file, 'r') as f:
        lines = f.readlines()
        for line in lines:
            cat_feat_pair = "_".join(line.strip().split(","))
            cat_feat_pairs.append(cat_feat_pair)

    catfeat_extremes = get_cf_extremes(cat_feat_pairs)
    for cat_feat_pair in cat_feat_pairs:
        if cat_feat_pair in RM_CAT_FEAT_PAIRS:
            continue
        logger.info(f"-----------<{cat_feat_pair.upper()}>-----------")
        cat_feat_file = CORPUS / "semantic_proj" / "human_ratings" / f"{cat_feat_pair}.csv"
        category, feature = cat_feat_pair.split("_")[0], cat_feat_pair.split("_")[1]
        human_df = pd.read_csv(cat_feat_file)
        human_words = human_df['Row']
        if category in ["names", "states", "cities"]:
            human_words = [w.replace('-', ' ') for w in human_words]
            human_words = [w.replace('_', ' ') for w in human_words]
            human_words = [string.capwords(w) for w in human_words]
            human_df['Row'] = human_words
        if remove_extremes:
            human_df = copy.deepcopy(human_df[~human_df['Row'].isin(catfeat_extremes[f"{cat_feat_pair}"])])
        human_ratings_df = human_df.drop(["Row"], axis=1, inplace=False)
        avg_reliability, reliability_std = bootstrap_split_half_correlation(df=human_ratings_df,)
        logger.info(f"Average reliability: {avg_reliability}")
        logger.info(f"Reliability std: {reliability_std}")
        result_recs[cat_feat_pair] = avg_reliability.item(), reliability_std.item()

    with open(out_dir / "split_half_nc.json", 'w') as f:
        json.dump(result_recs, f)


def bootstrap_split_half_correlation(df: pd.DataFrame, n_iterations: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
    participants = df.columns
    half_size = len(participants) // 2
    correlations = []

    for _ in range(n_iterations):
        # Randomly split participants into two halves
        half1 = np.random.choice(participants, half_size, replace=False)
        half2 = [p for p in participants if p not in half1]

        # Calculate the average ratings for each half
        avg_ratings_half1 = df[half1].mean(axis=1)
        avg_ratings_half2 = df[half2].mean(axis=1)

        # Compute the Spearman correlation between the two halves
        corr, _ = spearmanr(avg_ratings_half1, avg_ratings_half2)

        # Adjust using the Spearman-Brown formula if the correlation is less than perfect
        adjusted_corr = (2 * corr) / (1 + corr) if corr < 1 else 1
        correlations.append(adjusted_corr)

    # Compute the average and standard deviation of the bootstrapped correlations
    avg_reliability = np.mean(correlations)
    reliability_std = np.std(correlations)

    return avg_reliability, reliability_std
