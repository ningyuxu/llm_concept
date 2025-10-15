from pathlib import Path
from typing import Tuple, Dict, Union, Mapping, Sequence, Iterable, Optional, List
from collections import defaultdict

from exps import logger

import numpy as np
import pandas as pd

from gensim.models import KeyedVectors


# ---------------------------------------------------------------------
# Small adapter so we can use either a dict[str, np.ndarray] or a
#    gensim KeyedVectors / fastText model interchangeably.
# ---------------------------------------------------------------------
class EmbLookup:
    """Unified interface for static word embeddings."""

    def __init__(self, rep_type: str, store: Union[Mapping[str, np.ndarray], "KeyedVectors"]):
        self.store = store
        self.rep_type = rep_type
        # Try to infer vector size
        if rep_type == "fasttext":
            self.dim = store.get_dimension()
        elif rep_type in ["glove", "w2v", "sensevec", "bert"]:
            if hasattr(store, "vector_size"):
                self.dim = store.vector_size
            else:
                raise ValueError(
                    "For 'glove', 'w2v', 'bert' or 'sensevec', store should be a gensim KeyedVectors model."
                )
        else:
            if hasattr(store, "vector_size"):
                self.dim = store.vector_size
            else:
                assert isinstance(store, dict), (
                    "For custom dict-like embeddings, store should be a dict[str, np.ndarray]."
                )
                # assume dict-like
                first_vec = next(iter(store.values()))
                self.dim = len(first_vec)

    def get(
        self,
        word: str,
        agg: str = "first",
        word_to_senses: Optional[Dict[str, List[int]]] = None,
    ) -> Optional[np.ndarray]:
        if self.rep_type == "fasttext":
            return self.store.get_word_vector(word)
        elif self.rep_type in ["glove", "w2v", "word2vec", "bert"]:
            if word in self.store:
                return self.store[word]
            elif word.replace(" ", "_") in self.store:
                return self.store[word.replace(" ", "_")]
            elif word.capitalize() in self.store:
                return self.store[word.capitalize()]
            else:
                return None
        elif self.rep_type == "sensevec":
            from exps.models.sensevec import get_all_sense_vectors

            assert word_to_senses is not None, "For 'sensevec', a word-to-senses mapping must be provided."
            vectors = get_all_sense_vectors(
                word.replace(" ", "_"), self.store, word_to_senses=word_to_senses
            )
            if agg == "first":
                return vectors[0] if vectors else None
            elif agg == "mean":
                return np.mean(vectors, axis=0) if vectors else None
            else:
                raise ValueError(f"Unsupported aggregation method: {agg}")
        # Fallback for dict-like embeddings
        else:
            if hasattr(self.store, "key_to_index"):  # gensim >=4
                return self.store[word] if word in self.store.key_to_index else None
            if hasattr(self.store, "__contains__"):  # dict-like or gensim <4
                return self.store[word] if word in self.store else None
        return None


# ---------------------------------------------------------------------
# Core function: compute semantic subspace for ONE feature
# ---------------------------------------------------------------------
def get_semantic_subspace(
    dim_name: str,
    df: pd.DataFrame,
    emb: EmbLookup,
    pos_prefix: str = "Positive",
    neg_prefix: str = "Negative",
    lowercase: bool = True,
    oov: str = "skip",  # {"skip", "error"}
    agg: str = "first",  # {"first", "mean"}
    word_to_senses: Optional[Dict[str, List[int]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Sequence[str]]]:
    """
    Compute the positive mean vector, negative mean vector, and mean difference
    vector for a single semantic feature/dimension.

    Parameters
    ----------
    dim_name : str
        Name of the feature/dimension to extract (must match df['Dimension']).
    df : pd.DataFrame
        Table with columns like 'Dimension', 'Positive1', 'Positive2', ...,
        'Negative1', 'Negative2', ...
    emb : EmbLookup
        Wrapper around your embedding store.
    pos_prefix, neg_prefix : str
        Column prefixes for positive/negative word lists.
    lowercase : bool
        If True, lower-case tokens before lookup.
    oov : {"skip", "error"}
        What to do when a word is OOV.
    agg : {"first", "mean"}
        How to aggregate sense vectors for 'sensevec' embeddings.
    word_to_senses : Optional[Dict[str, List[int]]]
        For 'sensevec' embeddings, a mapping from word to list of sense indices.

    Returns
    -------
    pos_vec : np.ndarray
        Mean vector over positive words.
    neg_vec : np.ndarray
        Mean vector over negative words.
    diff_vec : np.ndarray
        Mean over all pairwise differences (pos - neg).
    used_words : dict
        {'positive': [...], 'negative': [...]} lists of the in-vocab words used.

    Notes
    -----
    - If either side has no in-vocab words, raises ValueError.
    - diff_vec follows the logic in Grand et al. (2022): average over all (aVecCurr - bVecCurr) pairs.
    """
    # subset the row for this dimension
    row = df.loc[df["Dimension"] == dim_name]
    if row.empty:
        raise ValueError(f"Feature '{dim_name}' not found in df['Dimension'].")

    row = row.iloc[0]

    # grab all pos/neg columns automatically
    pos_cols = [c for c in df.columns if c.startswith(pos_prefix)]
    neg_cols = [c for c in df.columns if c.startswith(neg_prefix)]

    pos_words = [row[c] for c in pos_cols if pd.notna(row[c]) and row[c] != ""]
    neg_words = [row[c] for c in neg_cols if pd.notna(row[c]) and row[c] != ""]

    if lowercase:
        pos_words = [w.lower() for w in pos_words]
        neg_words = [w.lower() for w in neg_words]

    # lookup vectors
    def lookup_many(
        words: Iterable[str], agg: str, word_to_senses: Optional[Dict[str, List[int]]] = None
    ) -> Tuple[np.ndarray, Sequence[str]]:
        vecs, kept = [], []
        for w in words:
            v = (
                emb.get(w)
                if emb.rep_type != "sensevec"
                else emb.get(w, agg=agg, word_to_senses=word_to_senses)
            )
            if v is None:
                if oov == "error":
                    raise KeyError(f"'{w}' not in embedding vocab.")
                else:
                    logger.warning(f"'{w}' not found in embedding vocab, skipping.")
                    continue
            vecs.append(v)
            kept.append(w)
        return (np.stack(vecs) if vecs else np.empty((0, emb.dim))), kept

    pos_mat, pos_kept = lookup_many(pos_words, agg=agg, word_to_senses=word_to_senses)
    neg_mat, neg_kept = lookup_many(neg_words, agg=agg, word_to_senses=word_to_senses)

    if pos_mat.size == 0 or neg_mat.size == 0:
        raise ValueError(
            f"After OOV handling, one side is empty. "
            f"pos({len(pos_kept)}) neg({len(neg_kept)}) for '{dim_name}'."
        )

    # means
    pos_vec = pos_mat.mean(axis=0)
    neg_vec = neg_mat.mean(axis=0)

    # pairwise differences (A - B), averaged
    diff_mat = pos_mat[:, None, :] - neg_mat[None, :, :]
    diff_vec = diff_mat.mean(axis=(0, 1))

    used_words = {"positive": pos_kept, "negative": neg_kept}
    return pos_vec, neg_vec, diff_vec, used_words


# ---------------------------------------------------------------------
# Convenience wrapper: compute subspaces for ALL features at once
# ---------------------------------------------------------------------
def get_all_semantic_subspaces(
    df: pd.DataFrame,
    emb: EmbLookup,
    pos_prefix: str = "Positive",
    neg_prefix: str = "Negative",
    **kwargs,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Returns a dict: {dimension: {'pos': v, 'neg': v, 'diff': v}}
    """
    out = {}
    for dim_name in df["Dimension"].unique():
        pos_vec, neg_vec, diff_vec, _ = get_semantic_subspace(
            dim_name, df, emb, pos_prefix, neg_prefix, **kwargs
        )
        out[dim_name] = {"pos": pos_vec, "neg": neg_vec, "diff": diff_vec}
    return out


def save_subspaces_npz(subspaces: dict, file_name: Union[str, Path]) -> None:
    """subspaces[dim] = {'pos': v, 'neg': v, 'diff': v}"""
    to_save = {
        f"{dim}/{name}": np.asarray(vec) for dim, vecs in subspaces.items() for name, vec in vecs.items()
    }
    np.savez_compressed(file_name, **to_save)


def load_subspaces_npz(file_name: Union[str, Path]) -> Dict[str, Dict[str, np.ndarray]]:
    data = np.load(file_name, allow_pickle=True)
    out = defaultdict(dict)
    for key in data.files:
        dim, name = key.split("/")
        out[dim][name] = data[key]
    return dict(out)
