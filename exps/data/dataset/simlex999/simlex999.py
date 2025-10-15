from typing import List, Dict

from exps.data.corpus.simlex999 import simlex999_corpus


def load_simlex999_dataset() -> List[Dict]:
    corpus = simlex999_corpus()
    simlex999_set = set()
    for origin_data in corpus:
        simlex999_set.add(origin_data["word1"])
        simlex999_set.add(origin_data["word2"])
    simlex999_dataset = []
    for word in list(simlex999_set):
        simlex999_dataset.append({
            "word": word,
            "descriptions": [word],
            "lemmas": [word],
        })
    return simlex999_dataset
