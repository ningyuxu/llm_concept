from typing import List, Dict

from exps.data.corpus.mturk771 import mturk771_corpus


def load_mturk771_dataset() -> List[Dict]:
    corpus = mturk771_corpus()
    mturk771_set = set()
    for origin_data in corpus:
        mturk771_set.add(origin_data["word1"])
        mturk771_set.add(origin_data["word2"])
    mturk771_dataset = []
    for word in list(mturk771_set):
        mturk771_dataset.append({
            "word": word,
            "descriptions": [word],
            "lemmas": [word],
        })
    return mturk771_dataset
