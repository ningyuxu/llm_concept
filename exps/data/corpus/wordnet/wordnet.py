import json
from pathlib import Path
from typing import List, Dict, Optional

from nltk.corpus import wordnet as wn
from nltk.corpus.reader.wordnet import Synset

from exps import CORPUS
from exps.utils.config import init_config
from ..aoa import aoa_lookup_table
from ..concreteness import concreteness_corpus


POS_MAPPER = {'n': "NOUN", 'v': "VERB", 'a': "ADJ", 'r': "ADV", 's': "ADJ"}

WORDNET_ISO639_MAPPER = {
    'en': 'eng', 'bg': 'bul', 'zh': 'cmn', 'da': 'dan', 'el': 'ell', 'fi': 'fin', 'fr': 'fra', 'he': 'heb',
    'hr': 'hrv', 'is': 'isl', 'it': 'ita', 'ja': 'jpn', 'ca': 'cat', 'eu': 'eus', 'gl': 'glg', 'es': 'spa',
    'id': 'ind', 'nl': 'nld', 'nn': 'nno', 'nb': 'nob', 'pl': 'pol', 'pt': 'por', 'ro': 'ron', 'lt': 'lit',
    'sk': 'slk', 'sl': 'slv', 'sv': 'swe', 'th': 'tha'
}

def _synset_hyponyms(synset: Synset, depth: int = 0) -> List:
    hyponyms = [synset]
    if depth > 0:
        for s in synset.hyponyms():
            hyponyms.extend(_synset_hyponyms(s, depth - 1))
    return hyponyms


def _synset_to_dict(synset: Synset) -> Dict:
    synset_name = synset.name()
    word = synset.name().split('.')[0]
    pos = pos_wordnet_to_unify(synset.pos())
    description = synset.definition()
    lemmas = synset.lemma_names()
    lemmas = [word] + lemmas if word not in lemmas else lemmas
    examples = synset.examples()
    synset = {
        "synset": synset_name,
        "word": word,
        "pos": pos,
        "description": description,
        "lemmas": lemmas,
        "examples": examples,
    }
    return synset


def pos_wordnet_to_unify(pos: str) -> str:
    return POS_MAPPER.get(pos, 'X')


def pos_unify_to_wordnet(pos: str) -> str:
    mapper = {v: k for k, v in POS_MAPPER.items()}
    return mapper.get(pos, 'x')


def lang_wordnet_to_iso639(wn_lang: str) -> Optional[str]:
    mapper = {wn: iso639 for iso639, wn in WORDNET_ISO639_MAPPER.items()}
    return mapper.get(wn_lang, None)


def lang_iso639_to_wordnet(iso639: str) -> Optional[str]:
    return WORDNET_ISO639_MAPPER.get(iso639, None)


def wordnet_synset_data(synset_name: str) -> Dict:
    synset = wn.synset(synset_name)
    return _synset_to_dict(synset)


def wordnet_corpus(reload: bool = False) -> List:
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    corpus_path = CORPUS / "wordnet"
    corpus_path.mkdir(parents=True, exist_ok=True)
    corpus_file = corpus_path / cfg.wordnet_corpus_file
    if reload or not corpus_file.is_file():
        corpus = []
        for synset in wn.all_synsets():
            corpus.append(_synset_to_dict(synset))
        with open(corpus_file, mode='w', encoding="utf-8") as fp:
            json.dump(corpus, fp)
    else:
        with open(corpus_file, mode='r', encoding="utf-8") as fp:
            corpus = json.load(fp)
    return corpus


def wordnet_corpus_by_word(word: str, pos: str) -> List:
    synsets = wn.synsets(word.replace(' ', '_'), pos)
    word_corpus = []
    for synset in synsets:
        word_corpus.append(_synset_to_dict(synset))
    return word_corpus


def wordnet_synset_by_word(word: str, pos: str) -> Dict:
    word_corpus = wordnet_corpus_by_word(word, pos)
    word_synset = None
    for synset in word_corpus:
        if synset["word"] == word:
            word_synset = synset
            break
    if word_synset is None and word_corpus:
        word_synset = word_corpus[0]
        word_synset["word"] = word
    return word_synset


def wordnet_corpus_by_tree(root_synset: str, tree_depth: int) -> List:
    synsets = _synset_hyponyms(wn.synset(root_synset), depth=tree_depth)
    corpus = []
    for synset in synsets:
        corpus.append(_synset_to_dict(synset))
    return corpus


def wordnet_corpus_augmented(reload: bool = False) -> List:
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    corpus_file = CORPUS / "wordnet" / cfg.wordnet_corpus_augmented_file
    if reload or not corpus_file.is_file():
        corpus = []
        concreteness_words = concreteness_corpus()
        aoa_table = aoa_lookup_table(reload=reload)
        for word in concreteness_words:
            pos = pos_unify_to_wordnet(word["pos"])
            if pos in POS_MAPPER.keys():
                synset = wordnet_synset_by_word(word["word"], pos)
                aoa_rating = aoa_table.get(word["word"], None)
                if synset is not None and aoa_rating is not None:
                    data = synset.copy()
                    data["concreteness"] = word["conc_m"]
                    data["zipf_f"] = word["zipf_f"]
                    data["aoa_rating"] = aoa_rating
                    data["n_synsets"] = len(synset)
                    corpus.append(data)
        with open(corpus_file, mode='w', encoding="utf-8") as fp:
            json.dump(corpus, fp)
    else:
        with open(corpus_file, mode='r', encoding="utf-8") as fp:
            corpus = json.load(fp)
    return corpus
