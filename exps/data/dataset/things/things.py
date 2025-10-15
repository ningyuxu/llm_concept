import json
from pathlib import Path
from typing import List, Dict

from tqdm import tqdm

from exps import CORPUS
from exps.utils.config import init_config
from exps.data.corpus.things import (
    things_corpus,
    things_triplet_corpus,
    things_gpt_descriptions,
    things_category_gpt_descriptions,
    things_plus_categories,
)


def load_things_dataset() -> List[Dict]:
    corpus = things_corpus()
    things_dataset = []
    for origin_data in corpus:
        data = origin_data.copy()
        del data["description"]
        data["descriptions"] = [origin_data["description"]]
        things_dataset.append(data)
    return things_dataset


def load_things_triplet_dataset(
    n_nodes: int, node_id: int, cache_path: str, data_size: str = "1k", reload: bool = False
) -> List[List[Dict]]:
    assert 0 <= node_id < n_nodes, f"Node {node_id} is out of range"
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    if data_size == "1k":
        filename = cfg.things_triplet_1k_dataset_file
    elif data_size == "140k":
        filename = cfg.things_triplet_140k_dataset_file
    elif data_size == "400k":
        filename = cfg.things_triplet_400k_dataset_file
    elif data_size == "4000k":
        filename = cfg.things_triplet_4000k_dataset_file
    else:
        raise ValueError(f"Data size {data_size} is not supported")
    cache_file = Path(cache_path) / filename
    if reload or not cache_file.is_file():
        things_dataset = []
        triplet_dataset = things_triplet_corpus(data_size)
        for origin_triplet in tqdm(triplet_dataset):
            triplet = []
            for origin_data in origin_triplet:
                data = origin_data.copy()
                del data["description"]
                data["descriptions"] = [origin_data["description"]]
                triplet.append(data)
            things_dataset.append(triplet)
        with open(cache_file, mode="w", encoding="utf-8") as fp:
            json.dump(things_dataset, fp, ensure_ascii=False, indent=2)
    else:
        with open(cache_file, mode="r", encoding="utf-8") as fp:
            things_dataset = json.load(fp)
    k, m = divmod(len(things_dataset), n_nodes)
    return [things_dataset[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(n_nodes)][
        node_id
    ]


def load_things_nc_1k_dataset() -> Dict:
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    file = CORPUS / "things" / cfg.things_nc_1k_file
    things_dataset = load_things_dataset()
    sid2uid = {t["seqid"] - 1: t["uniqueID"] for t in things_dataset}
    nc_dataset = {}
    with open(file, mode="r", encoding="utf-8") as fp:
        dataset = json.load(fp)
        for triplet_index, correct_counter in dataset.items():
            uid_correct_counter = {sid2uid[int(k)]: v for k, v in correct_counter.items()}
            nc_dataset[triplet_index] = uid_correct_counter
    return nc_dataset


def load_things_category_dataset() -> List:
    corpus = things_category_gpt_descriptions()
    categories = [
        {"word": data["category"], "descriptions": [data["category"]], "lemmas": [data["category"]]}
        for data in corpus
    ]
    return categories


def load_things_plus_category_dataset() -> List:
    corpus = things_plus_categories()
    categories = [{"word": data, "descriptions": [data], "lemmas": [data]} for data in corpus]
    return categories


def load_things_gpt_dataset() -> List[Dict]:
    thing_descs_list = things_gpt_descriptions()
    thing_descs_table = {td["uniqueID"]: td["descriptions"] for td in thing_descs_list}
    gpt_corpus = []
    original_corpus = things_corpus()
    for i, data in enumerate(original_corpus):
        descriptions = thing_descs_table.get(data["uniqueID"], None)
        if descriptions is None:
            continue
        gpt_data = data.copy()
        gpt_data["descriptions"] = descriptions
        gpt_corpus.append(gpt_data)
    return gpt_corpus
