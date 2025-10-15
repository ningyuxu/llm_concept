# -----------------------------------------------------------
# Load DeConf sense vectors and retrieve a vector for a
# (word, WordNet‑sense‑index) or WordNet sense‑key.
# -----------------------------------------------------------
from pathlib import Path
from typing import Dict, Union, Optional, List

import numpy as np
from gensim.models import KeyedVectors
from nltk.corpus import wordnet as wn

from exps import logger


def load_sense_vectors(
    bin_path: Union[str, Path], use_mmap: bool = False, kv_path: Optional[Union[str, Path]] = None
) -> KeyedVectors:
    """
    Load DeConf sense vectors.

    Parameters
    ----------
    bin_path : str | Path
        Original DeConf .bin (word2vec binary) file.
    use_mmap : bool, default False
        If True, convert to gensim native format on first load, then memory-map.
    kv_path : str | Path, optional
        Where to cache the converted .kv file (auto = <bin>.kv).
    """
    bin_path = Path(bin_path)
    if not bin_path.exists():
        raise FileNotFoundError(bin_path)
    if kv_path is None:
        kv_path = bin_path.with_suffix(".kv")

    if not use_mmap:
        return KeyedVectors.load_word2vec_format(bin_path, binary=True)

    # use_mmap=True branch
    if kv_path.exists():
        # already converted; just mmap
        return KeyedVectors.load(str(kv_path), mmap="r")

    # convert once
    kv = KeyedVectors.load_word2vec_format(bin_path, binary=True)
    kv.save(str(kv_path))
    return KeyedVectors.load(str(kv_path), mmap="r")


def _sense_key(word: str, sense_idx: int) -> str:
    """
    Build the DeConf lookup key: "word#<index>"
    DeConf follows WordNet's sense-rank numbering
    (bank#1, bank#2, …). :contentReference[oaicite:0]{index=0}
    """
    return f"{word.replace(' ', '_').lower()}#{sense_idx}"


def vector_by_word_and_index(
    kv: KeyedVectors,
    sense_key: Optional[str] = None,
    word: Optional[str] = None,
    sense_idx: Optional[int] = None,
) -> np.ndarray:
    """
    Fetch the vector for a lemma plus its (1-based) WordNet sense index.

    >>> vec = vector_by_word_and_index(kv, word="bank", sense_idx=1)
    """
    if sense_key is None:
        if word is None or sense_idx is None:
            raise ValueError("Either sense_key or both word and sense_idx must be provided.")
        sense_key = _sense_key(word, sense_idx)
    if sense_key not in kv:
        # logger.warning(f"Sense key {sense_key} not found in DeConf vectors.")
        return None
        # raise KeyError(f"No entry for {key} in DeConf vocabulary.")
    else:
        return kv[sense_key]


# ----------------------------------------------------------------------
# Optional helpers for WordNet objects
# (synsets, sense keys) instead of "bank#3"
# ----------------------------------------------------------------------
def _wn_index(word: str, synset) -> int:
    """Map *synset* → WordNet rank for *word* (1-based)."""
    candidates = wn.synsets(word, pos=synset.pos())
    return candidates.index(synset) + 1


def vector_by_synset(kv: KeyedVectors, word: str, synset) -> list[float]:
    """
    Retrieve the DeConf vector by pointing to an *nltk* Synset.

    >>> vec = vector_by_synset(kv, "bank", wn.synset("bank.n.01"))
    """
    sense_idx = _wn_index(word, synset)
    return vector_by_word_and_index(kv, word=word, sense_idx=sense_idx)


def load_sensekey_map(path: str | Path) -> Dict[str, str]:
    """
    DeConf ships a text file that maps       word#<idx>  <sense_key>
                                            ==========  ===========
    We invert it so you can start from a WordNet sense-key.

    >>> sk2id = load_sensekey_map("sense_key_map.txt")
    """
    mapping = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            sid, sk = line.strip().split()
            mapping[sk] = sid
    return mapping


def vector_by_sensekey(
    kv: KeyedVectors,
    sense_key: str,
    sk2id: Dict[str, str],
) -> list[float]:
    """
    Fetch a vector when you already have a WordNet sense-key, e.g.
    'bank%1:14:00::'.

    >>> vec = vector_by_sensekey(kv, "bank%1:14:00::", sk2id)
    """
    try:
        sid = sk2id[sense_key]
    except KeyError as e:
        raise KeyError(f"No DeConf entry for sense key {sense_key}") from e
    return kv[sid]


def load_word2sense_map(path: Union[str, Path]) -> Dict[str, List[int]]:
    """
    DeConf ships a text file that maps words to senses(word#<idx>)
    """
    word_to_senses = {}
    with open(path, mode="r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                logger.info(f"Skipping line in sense list: {line.strip()}")
                continue
            # assert len(parts) == 2, f"Invalid line in sense list: {line}"
            # if len(parts) == 2:
            word = parts[0]
            sense_keys = parts[1].split()
            # Extract sense indices from sense keys like "word#1", "word#2", etc.
            sense_indices = []
            for sense_key in sense_keys:
                if "#" in sense_key:
                    try:
                        sense_idx = int(sense_key.split("#")[1])
                        sense_indices.append(sense_idx)
                    except ValueError:
                        continue
            word_to_senses[word] = sorted(sense_indices)
    return word_to_senses


def get_all_sense_vectors(
    word: str, kv: KeyedVectors, word_to_senses: Dict[str, List[int]]
) -> List[np.ndarray]:
    """Get all available sense vectors for a word using the sense list."""
    vectors = []
    if word in word_to_senses:
        for sense_idx in word_to_senses[word]:
            vec = vector_by_word_and_index(kv, word=word, sense_idx=sense_idx)
            if vec is not None:
                vectors.append(vec)
    return vectors
