from typing import List, Dict, Union, Tuple

from exps.data.corpus.wordnet import wordnet_corpus_augmented


def load_wordnet_dataset(
        pos: Union[str, List] = None,
        concreteness_range: Tuple = (0.0, 5.0),
        zipf_range: Tuple = (0.0, 8.0),
        age_of_acquisition_range: Tuple = (0.0, 30.0),
        sort_by: str = None,
        reload: bool = False,
) -> List[Dict]:
    corpus = wordnet_corpus_augmented(reload=reload)
    wa_dataset = []
    pos = [] if pos is None else pos
    pos = [pos] if isinstance(pos, str) else pos
    for data in corpus:
        if pos and not data["pos"] in pos:
            continue
        if concreteness_range[0] > data["concreteness"] or data["concreteness"] > concreteness_range[1]:
            continue
        if zipf_range[0] > data["zipf_f"] or data["zipf_f"] > zipf_range[1]:
            continue
        if age_of_acquisition_range[0] > data["aoa_rating"] or data["aoa_rating"] > age_of_acquisition_range[1]:
            continue
        new_data = data.copy()
        del new_data["description"]
        new_data["descriptions"] = [data["description"]]
        wa_dataset.append(new_data)
    if sort_by is not None and len(wa_dataset) > 0 and wa_dataset[0].get(sort_by, None) is not None:
        wa_dataset = sorted(wa_dataset, key=lambda d: d[sort_by], reverse=True)
    return wa_dataset
