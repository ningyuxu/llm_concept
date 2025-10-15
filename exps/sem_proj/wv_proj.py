from omegaconf import DictConfig
from pathlib import Path
from typing import Dict, Optional, Union, Tuple, List

from exps import logger, CORPUS

from exps.sem_proj.wv_subspace import (
    get_all_semantic_subspaces,
    EmbLookup,
    # save_subspaces_npz,
    # load_subspaces_npz,
)

import numpy as np
import pandas as pd

import fasttext
from gensim.models import KeyedVectors


def load_wv_proj(cfg: DictConfig) -> pd.DataFrame:
    wv_proj_dir = CORPUS / "semantic_proj" / cfg.rep_type
    wv_proj_dir.mkdir(parents=True, exist_ok=True)
    if cfg.rep_type == "bert":
        wv_proj_file = wv_proj_dir / f"proj{cfg.rep_type.lower().capitalize()}_layer{cfg.bert_layer}.csv"
    else:
        wv_proj_file = wv_proj_dir / f"proj{cfg.rep_type.lower().capitalize()}.csv"
    if wv_proj_file.is_file():
        logger.info(f"Loading word vector projections from {wv_proj_file}")
        wv_proj_df = pd.read_csv(wv_proj_file)
    else:
        category_file = CORPUS / "semantic_proj" / cfg.category_file
        semantic_subspaces = load_semantic_subspaces(cfg=cfg)
        emb_model, word_to_senses = _load_wv_embs(cfg=cfg)
        cat_feat_pairs_file = CORPUS / "semantic_proj" / cfg.get("cat_feat_pairs_file", "catFeatPairs.txt")
        if not cat_feat_pairs_file.is_file():
            cat_feat_pairs_file = None
        wv_proj_df = project_wv(
            category_file=category_file,
            all_subspaces=semantic_subspaces,
            emb=emb_model,
            result_file=wv_proj_file,
            axis_key=cfg.get("axis_key", "diff"),
            normalize_axis=cfg.get("normalize_axis", True),
            lowercase_words=cfg.get("lowercase_words", True),
            oov_value=cfg.get("oov_value", np.nan),
            agg=cfg.get("agg", "first"),
            cat_feat_pairs_file=cat_feat_pairs_file,
            word_to_senses=word_to_senses,
        )
    return wv_proj_df


def project_wv(
    category_file: Union[str, Path],
    all_subspaces: Dict[str, Dict[str, np.ndarray]],
    emb: EmbLookup,
    result_file: Union[str, Path],
    axis_key: str = "diff",
    normalize_axis: bool = True,
    lowercase_words: bool = True,
    oov_value: float = np.nan,
    agg: str = "first",  # {"first", "mean"}
    cat_feat_pairs_file: Optional[Union[str, Path]] = None,  # "category,feature" per line
    word_to_senses: Optional[Dict[str, List[int]]] = None,
) -> pd.DataFrame:
    """
    Compute projections of each word (per category column) onto each feature axis
    and save as TSV with columns '{Category}_{Feature}'.

    Parameters
    ----------
    category_file : str | Path
        Wide TSV: each column name is a category, each cell a word (NaN allowed).
    all_subspaces : dict
        {feature: {'diff': vec, 'pos': vec, 'neg': vec, ...}, ...}
    emb : EmbLookup
        Wrapper for the embedding.
    result_file : str | Path
        Output csv path.
    axis_key : str
        Which vector inside each feature dict to use ('diff' by default).
    normalize_axis : bool
        Divide by ||axis||.
    lowercase_words : bool
        Lowercase tokens before lookup.
    oov_value : float
        Value to put when the word is OOV.
    agg : str
        How to aggregate sense vectors for 'sensevec' embeddings.
        Options: {"first", "mean"}.
    cat_feat_pairs_file : str | Path or None
        Text file, each line 'category,feature'. If None -> all combos.
    word_to_senses : Optional[Dict[str, List[int]]]
        For 'sensevec' embeddings, a mapping from word to list of sense indices.

    Returns
    -------
    df_out : pd.DataFrame
        Saved projections (also returned).
    """
    # Load wide categories
    category_df = pd.read_csv(category_file, sep="\t")
    # Keep original order: we'll project row-wise
    if lowercase_words:
        category_df = category_df.applymap(lambda x: x.lower() if isinstance(x, str) else x)

    categories = category_df.columns.to_list()

    # Restrict to selected (Category, Feature) pairs if provided
    if cat_feat_pairs_file is not None:
        cf_pairs_df = pd.read_csv(cat_feat_pairs_file, header=None, names=["Category", "Feature"])
        cf_pairs = list(cf_pairs_df.itertuples(index=False, name=None))

    else:
        features = list(all_subspaces.keys())
        cf_pairs = [(c, f) for c in categories for f in features if f in all_subspaces]

    # Precompute axes + norms
    axes = {}
    norms = {}
    for _, feat in cf_pairs:
        if feat not in axes:
            axis = all_subspaces[feat][axis_key]
            norm = np.linalg.norm(axis) if normalize_axis else 1.0
            if norm == 0:
                raise ValueError(f"Zero-norm axis for feature '{feat}'.")
            axes[feat] = axis
            norms[feat] = norm

    # Build output
    df_out = pd.DataFrame(index=category_df.index.copy())
    for cat, feat in cf_pairs:
        if cat not in category_df.columns:  # skip if not present
            continue
        words = category_df[cat].tolist()
        axis, denom = axes[feat], norms[feat]

        proj_vals = []
        for w in words:
            if isinstance(w, str) and w:
                vec = (
                    emb.get(w)
                    if emb.rep_type != "sensevec"
                    else emb.get(w, agg=agg, word_to_senses=word_to_senses)
                )
                proj_vals.append(float(np.dot(vec, axis) / denom) if vec is not None else oov_value)
            else:
                proj_vals.append(np.nan)
        df_out[f"{cat}_{feat}"] = proj_vals

    df_out.to_csv(result_file, index=False)
    return df_out


def load_semantic_subspaces(cfg: DictConfig) -> Dict[str, np.ndarray]:
    # proj_path = get_proj_path(rep_type=cfg.rep_type)
    # subspace_file = proj_path / "semantic_subspaces.npz"
    # if subspace_file.is_file():
    #     logger.info(f"Loading semantic subspaces from {subspace_file}")
    #     all_subspaces = load_subspaces_npz(subspace_file)
    # else:
    # Load the feature file
    feat_file = CORPUS / "semantic_proj" / cfg.feature_file
    feat_df = pd.read_csv(feat_file, sep="\t")
    # Load word embeddings
    emb_model, word_to_senses = _load_wv_embs(cfg=cfg)
    all_subspaces = get_all_semantic_subspaces(
        df=feat_df,
        emb=emb_model,
        pos_prefix=cfg.pos_prefix,
        neg_prefix=cfg.neg_prefix,
        agg=cfg.get("agg", "first"),
        word_to_senses=word_to_senses,
    )
    # save_subspaces_npz(subspaces=all_subspaces, file_name=subspace_file)
    return all_subspaces


def _load_wv_embs(cfg: DictConfig) -> Tuple[EmbLookup, Optional[Dict[str, List[int]]]]:
    """Load word embeddings based on the configuration."""
    word_to_senses = None
    if cfg.rep_type == "fasttext":
        emb_file = CORPUS / "static_wv" / cfg.fasttext_file
        wv_model = fasttext.load_model(str(emb_file))
    elif cfg.rep_type == "glove":
        glove_file = CORPUS / "static_wv" / cfg.glove_file
        wv_model = KeyedVectors.load_word2vec_format(str(glove_file), binary=False, no_header=True)
    elif cfg.rep_type == "w2v":
        w2v_file = CORPUS / "static_wv" / cfg.word2vec_file
        wv_model = KeyedVectors.load_word2vec_format(str(w2v_file), binary=True)
    elif cfg.rep_type == "sensevec":
        from exps.models.sensevec import load_sense_vectors, load_word2sense_map

        sense_list_file = CORPUS / "static_wv" / cfg.get("sense_list_file", "sense_list.txt")
        assert sense_list_file.is_file(), (
            f"For 'sensevec', a sense list file must be provided. Check {sense_list_file}"
        )
        sv_file = CORPUS / "static_wv" / cfg.sensevec_file
        wv_model = load_sense_vectors(sv_file, use_mmap=False)
        word_to_senses = load_word2sense_map(sense_list_file)
    elif cfg.rep_type == "bert":
        bert_file = CORPUS / "static_wv" / cfg.bert_file
        logger.info(f"Loading BERT embeddings from {bert_file}")
        wv_model = KeyedVectors.load_word2vec_format(bert_file, binary=False)
    else:
        raise ValueError(f"Unsupported rep_type: {cfg.rep_type}")

    return EmbLookup(rep_type=cfg.rep_type, store=wv_model), word_to_senses
