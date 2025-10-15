from omegaconf import DictConfig
from typing import List, Tuple, Dict
import string
import copy
import math
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from exps import logger, CORPUS
from exps.utils.config import merge_config

from .utils import (
    corr_significance_test,
    bootstrap_corr_confidence_interval,
    get_embedding_file,
    get_result_path,
)


RM_CAT_FEAT_PAIRS = [
    "cities_temperature",
    "cities_wealth",
    "cities_age",
    "cities_wealth",
    "clothing_arousal",
    "clothing_size",
]


def hvm(cfg: DictConfig):
    cfg = merge_config(config_path=str(Path(__file__).parent), config_file="config.yaml", cfg=cfg)
    remove_extremes = cfg.get("remove_extremes", False)
    ana_type = cfg.get("ana_type", "representation")  # representation or behavior
    result_path = get_result_path(cfg=cfg)

    category_file = CORPUS / "semantic_proj" / cfg.category_file
    category_df = pd.read_csv(category_file, sep="\t")
    categories = category_df.columns.to_list()

    category_exp_file = CORPUS / "semantic_proj" / "categories_exp.tsv"
    category_exp_df = pd.read_csv(category_exp_file, sep="\t")

    exp2word = get_exp2word(category_exp_df, category_df, categories)
    # word2exp = {w: exp for exp, w in exp2word.items()}

    catFeatPair_file = CORPUS / "semantic_proj" / cfg.cat_feat_pairs_file
    cat_feat_pairs = []
    with open(catFeatPair_file, "r") as f:
        lines = f.readlines()
        for line in lines:
            cat_feat_pair = "_".join(line.strip().split(","))
            cat_feat_pairs.append(cat_feat_pair)
    catfeat_extremes = get_cf_extremes(cat_feat_pairs)

    llm_res_file = get_embedding_file(cfg=cfg, model_name=cfg.model)
    emb_list, gen_list, word_list, cat_list, feat_list = read_llm_res(llm_res_file, exp2word)
    results_recs, proj_results = get_sem_proj_results(
        cat_feat_pairs=cat_feat_pairs,
        cat_list=cat_list,
        feat_list=feat_list,
        catfeat_extremes=catfeat_extremes,
        word_list=word_list,
        emb_list=emb_list,
        gen_list=gen_list,
        remove_extremes=remove_extremes,
    )
    for cat_feat_pair in cat_feat_pairs:
        if cat_feat_pair in RM_CAT_FEAT_PAIRS:
            continue
        logger.info(f"-----------<{cat_feat_pair.upper()}>-----------")
        cat_feat_file = CORPUS / "semantic_proj" / "human_ratings" / f"{cat_feat_pair}.csv"
        category = cat_feat_pair.split("_")[0]
        human_df = pd.read_csv(cat_feat_file)
        human_words = human_df["Row"]
        if category in ["names", "states", "cities"]:
            human_words = [w.replace("-", " ") for w in human_words]
            human_words = [w.replace("_", " ") for w in human_words]
            human_words = [string.capwords(w) for w in human_words]
        human_df["Row"] = human_words
        if remove_extremes:
            human_df = copy.deepcopy(human_df[~human_df["Row"].isin(catfeat_extremes[f"{cat_feat_pair}"])])
        words = human_df.Row.tolist()
        target_word_recs = results_recs[cat_feat_pair]["target_word_recs"]
        assert target_word_recs == words, "Mismatch between word in `llm_df` and words in `human_df`"

        human_sim = np.mean(human_df.drop(["Row"], axis=1, inplace=False).to_numpy(), axis=-1)
        if ana_type == "representation":
            llm_sim = np.array(proj_results[cat_feat_pair])
        else:
            llm_sim = results_recs[cat_feat_pair]["target_gen_recs"]
            if len(set(llm_sim)) < 2:
                logger.info("Same score for all concepts. Cannot compute correlation")
                continue
        corr_sig_df = corr_significance_test(llm_sim, human_sim, n_perms=cfg.get("n_perms", 10000))
        logger.info(corr_sig_df)
        result_file = result_path / f"{cat_feat_pair}.csv"
        corr_sig_df.to_csv(result_file)
        if cfg.get("compute_ci", True):
            ci_df = bootstrap_corr_confidence_interval(
                llm_sim,
                human_sim,
                num_bootstrap_samples=cfg.get("n_bootstrap", 10000),
                confidence=cfg.get("ci", 0.95),
            )
            logger.info(ci_df)
            ci_result_path = result_path / "confidence_interval"
            ci_result_path.mkdir(exist_ok=True, parents=True)
            ci_result_file = ci_result_path / f"{cat_feat_pair}.csv"
            ci_df.to_csv(ci_result_file)


def get_sem_proj_results(
    cat_feat_pairs: List,
    cat_list: List,
    feat_list: List,
    catfeat_extremes: Dict,
    word_list: List,
    emb_list: List,
    gen_list: List,
    remove_extremes: bool,
) -> Tuple[Dict, Dict]:
    results_recs = dict()
    for cat_feat_pair in cat_feat_pairs:
        if cat_feat_pair in RM_CAT_FEAT_PAIRS:
            continue
        results_recs[cat_feat_pair] = dict()
        target_cat = cat_feat_pair.split("_")[0]
        target_feat = cat_feat_pair.split("_")[1]
        target_word_recs = []
        target_emb_recs = []
        target_gen_recs = []
        ref_emb_recs = dict.fromkeys(["min", "max"])
        for i in range(len(cat_list)):
            if cat_list[i] == target_cat and feat_list[i] == target_feat:
                word_extremes = catfeat_extremes[f"{target_cat}_{target_feat}"]
                if word_list[i] in word_extremes:
                    if word_list[i] == word_extremes[0]:
                        ref_emb_recs["min"] = emb_list[i]
                    else:
                        ref_emb_recs["max"] = emb_list[i]
                    if remove_extremes:
                        continue
                target_word_recs.append(word_list[i])
                target_emb_recs.append(emb_list[i])
                target_gen_recs.append(gen_list[i])
        ref_feat_emb = ref_emb_recs["max"] - ref_emb_recs["min"]
        results_recs[cat_feat_pair] = {
            "target_word_recs": target_word_recs,
            "target_emb_recs": target_emb_recs,
            "target_gen_recs": target_gen_recs,
            "ref_feat_emb": ref_feat_emb,
        }

    proj_results = dict()
    for cat_feat_pair in cat_feat_pairs:
        if cat_feat_pair in RM_CAT_FEAT_PAIRS:
            continue
        proj_recs = []
        ref_feat_emb = results_recs[cat_feat_pair]["ref_feat_emb"]
        target_emb_recs = results_recs[cat_feat_pair]["target_emb_recs"]
        for i in range(len(target_emb_recs)):
            proj = spearmanr(target_emb_recs[i], ref_feat_emb)[0]
            proj_recs.append(proj)
        proj_results[cat_feat_pair] = proj_recs
    return results_recs, proj_results


def get_exp2word(category_exp_df: pd.DataFrame, category_df: pd.DataFrame, categories: List) -> Dict:
    exp2word = {}
    for cat in categories:
        curr_exp = category_exp_df[cat]
        for i in range(len(curr_exp)):
            exp = curr_exp.iloc[i]
            word = category_df[cat].iloc[i]
            if cat in ["names", "states", "cities"]:
                exp = exp.replace("-", " ")
                exp = exp.replace("_", " ")
                exp = string.capwords(exp)

                word = word.replace("-", " ")
                word = word.replace("_", " ")
                word = string.capwords(word)

            if isinstance(word, float):
                assert np.isnan(exp) == np.isnan(word)
            if isinstance(word, float) and np.isnan(word):
                continue
            exp2word[exp] = word
    return exp2word


def read_llm_res(
    res_file: Path | str,
    exp2word: Dict,
) -> Tuple[pd.DataFrame, List] | Tuple[List, List, List, List, List]:
    emb_list = []
    gen_list = []
    word_list = []
    cat_list = []
    feat_list = []
    with open(res_file, "rb") as f:
        results = pickle.load(f)
        for res_feat in results:
            feature = res_feat["feature"]
            category = res_feat["category"]
            result = res_feat["result"]
            for res in result:
                assert len(res["generations"]) == 1
                gen = float(res["generations"][0].split()[0])
                embedding = res["embeddings"][0][-1].astype(np.float64)
                word = exp2word[res["query_data"]["word"]]
                emb_list.append(embedding)
                gen_list.append(gen)
                word_list.append(word)
                cat_list.append(category)
                feat_list.append(feature)
    return emb_list, gen_list, word_list, cat_list, feat_list


def get_cf_extremes(cat_feat_pairs: List[str]) -> Dict[str, List[str]]:
    catfeat_extremes = dict()
    for cat_feat_pair in cat_feat_pairs:
        cat_feat_file = CORPUS / "semantic_proj" / "human_ratings" / f"{cat_feat_pair}.csv"
        human_df = pd.read_csv(cat_feat_file)
        category = cat_feat_pair.split("_")[0]
        words = human_df.Row.tolist()
        if category in ["names", "states", "cities"]:
            words = [w.replace("-", " ") for w in words]
            words = [w.replace("_", " ") for w in words]
            words = [string.capwords(w) for w in words]
        human_sim = np.mean(human_df.drop(["Row"], axis=1, inplace=False).to_numpy(), axis=-1)
        min_word = words[np.argmin(human_sim)]
        max_word = words[np.argmax(human_sim)]
        catfeat_extremes[cat_feat_pair] = [min_word, max_word]
    return catfeat_extremes


def run_wv_hvm(cfg: DictConfig):
    cfg = merge_config(config_path=str(Path(__file__).parent), config_file="config.yaml", cfg=cfg)
    if cfg.rep_type in ["glove", "w2v", "word2vec", "fasttext", "sensevec"]:
        wv_hvm(cfg)
    elif cfg.rep_type == "bert":
        for layer in cfg.bert_layers:
            cfg.bert_layer = layer
            wv_hvm(cfg=cfg)
    else:
        raise ValueError(f"Unsupported representation type: {cfg.rep_type}")


def wv_hvm(cfg: DictConfig):
    # cfg = merge_config(config_path=str(Path(__file__).parent), config_file="config.yaml", cfg=cfg)
    remove_extremes = cfg.get("remove_extremes", False)
    result_path = get_result_path(cfg=cfg, rep_type=cfg.rep_type)

    if cfg.rep_type == "bert":
        result_path = result_path / f"layer{cfg.bert_layer}"
        result_path.mkdir(exist_ok=True, parents=True)

    catFeatPair_file = CORPUS / "semantic_proj" / cfg.cat_feat_pairs_file
    cat_feat_pairs = []
    with open(catFeatPair_file, "r") as f:
        lines = f.readlines()
        for line in lines:
            cat_feat_pair = "_".join(line.strip().split(","))
            cat_feat_pairs.append(cat_feat_pair)
    catfeat_extremes = get_cf_extremes(cat_feat_pairs)

    from exps.sem_proj.wv_proj import load_wv_proj

    wv_df = load_wv_proj(cfg=cfg)

    for cat_feat_pair in cat_feat_pairs:
        result_file = result_path / f"{cat_feat_pair}.csv"
        ci_result_file = result_path / "confidence_interval" / f"{cat_feat_pair}.csv"
        if result_file.is_file() and not (ci_result_file.is_file() ^ cfg.get("compute_ci", True)):
            logger.info(f"Skipping {cat_feat_pair} as results already exist.")
            continue
        if cat_feat_pair in RM_CAT_FEAT_PAIRS:
            continue
        logger.info(f"-----------<{cat_feat_pair.upper()}>-----------")
        cat_feat_file = CORPUS / "semantic_proj" / "human_ratings" / f"{cat_feat_pair}.csv"
        human_df = pd.read_csv(cat_feat_file)

        if remove_extremes:
            category = cat_feat_pair.split("_")[0]
            human_words = human_df["Row"]
            if category in ["names", "states", "cities"]:
                human_words = [w.replace("-", " ") for w in human_words]
                human_words = [w.replace("_", " ") for w in human_words]
                human_words = [string.capwords(w) for w in human_words]
            human_df["Row"] = human_words
            extreme_indices = human_df.index[
                human_df["Row"].isin(catfeat_extremes[f"{cat_feat_pair}"])
            ].tolist()
            human_df = copy.deepcopy(human_df[~human_df["Row"].isin(catfeat_extremes[f"{cat_feat_pair}"])])
            human_sim = np.mean(human_df.drop(["Row"], axis=1, inplace=False).to_numpy(), axis=-1)
            wv_sim = wv_df[cat_feat_pair].to_numpy()
            assert [math.isnan(x) for x in wv_sim[len(human_words) :]].count(False) == 0
            wv_sim = wv_sim[: len(human_words)]
            assert len(wv_sim) == len(human_words), (
                f"Mismatch in number of words: {len(wv_sim)} vs {len(human_words)} for '{cat_feat_pair}'. "
            )
            wv_sim = np.delete(wv_sim, extreme_indices)
            wv_sim = np.array([x for x in wv_sim.tolist() if not math.isnan(x)])

        else:
            human_sim = np.mean(human_df.drop(["Row"], axis=1, inplace=False).to_numpy(), axis=-1)
            wv_sim = np.array([x for x in wv_df[cat_feat_pair].tolist() if not math.isnan(x)])

        if len(wv_sim) < len(human_sim):
            logger.warning(
                f"Mismatch in number of words: {len(wv_sim)} vs {len(human_sim)} for '{cat_feat_pair}'. "
            )
            shared_human_sim = []
            shared_wv_sim = []
            for hs, wvs in zip(human_sim, wv_df[cat_feat_pair].tolist()):
                if math.isnan(wvs):
                    continue
                else:
                    shared_human_sim.append(hs)
                    shared_wv_sim.append(wvs)
            human_sim = np.array(shared_human_sim)
            wv_sim = np.array(shared_wv_sim)
            if len(shared_wv_sim) <= 2:
                logger.warning(
                    f"Only {len(shared_wv_sim)} concepts left. Cannot compute correlation. "
                    "Skipping this pair."
                )
                continue

        corr_sig_df = corr_significance_test(wv_sim, human_sim, n_perms=cfg.get("n_perms", 10000))
        logger.info(corr_sig_df)
        # result_file = result_path / f"{cat_feat_pair}.csv"
        corr_sig_df.to_csv(result_file)
        if cfg.get("compute_ci", True):
            ci_df = bootstrap_corr_confidence_interval(
                wv_sim,
                human_sim,
                num_bootstrap_samples=cfg.get("n_bootstrap", 10000),
                confidence=cfg.get("ci", 0.95),
            )
            logger.info(ci_df)
            ci_result_path = result_path / "confidence_interval"
            ci_result_path.mkdir(exist_ok=True, parents=True)
            ci_result_file = ci_result_path / f"{cat_feat_pair}.csv"
            ci_df.to_csv(ci_result_file)
