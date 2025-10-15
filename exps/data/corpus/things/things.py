import os
import json
from pathlib import Path
from typing import List, Dict

from openai import OpenAI

from exps import CORPUS
from exps.utils.config import init_config


POS_MAPPER = {
    "Noun": "NOUN",
    "Name": "NOUN",
    "Verb": "VERB",
    "Adjective": "ADJ",
    "Adverb": "ADV",
    "#N/A": "X",  # unknown
}


def pos_things_to_unify(pos: str) -> str:
    return POS_MAPPER.get(pos, "X")


def _parse_line_for_wordnet(seqid: int, head: List, line: str) -> Dict:
    values = [v.strip('"') for v in line.strip().split("\t")]
    head_values = {h: v for h, v in zip(head, values)}
    synset_name = head_values["Wordnet ID4"]
    word = head_values["Word"].strip().replace(" ", "_")
    uniqueID = head_values["uniqueID"].strip()
    pos = pos_things_to_unify(head_values["Dominant Part of Speech"])
    description = head_values["Definition (from WordNet, Google, or Wikipedia)"]
    synonyms = head_values["WordNet Synonyms"].strip().split(",")
    synonyms = [s.strip().replace(" ", "_") for s in synonyms]
    return {
        "seqid": seqid,
        "synset": synset_name,
        "word": word,
        "uniqueID": uniqueID,
        "pos": pos,
        "description": description,
        "lemmas": synonyms,
        "examples": [],
    }


def things_corpus() -> List[Dict]:
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    corpus_file = CORPUS / "things" / cfg.things_corpus_file
    with open(corpus_file, mode="r", encoding="utf-8") as fp:
        corpus = []
        for i, line in enumerate(fp):
            if i == 0:
                head = [h.strip('"') for h in line.strip().split("\t")]
                continue
            thing = _parse_line_for_wordnet(i, head, line)
            corpus.append(thing)
    return corpus


def things_gpt_descriptions() -> List[Dict]:
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    desc_file = CORPUS / "things" / cfg.things_gpt_desc_file
    with open(desc_file, mode="r", encoding="utf-8") as fp:
        things_descs_list = json.load(fp)
    return things_descs_list


def things_triplet_corpus(data_size: str) -> List[List[Dict]]:
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    things = things_corpus()
    things = {d["seqid"] - 1: d for d in things}
    if data_size == "1k":
        filename = cfg.things_triplets_1k_file
    elif data_size == "140k":
        filename = cfg.things_triplets_140k_file
    elif data_size == "400k":
        filename = cfg.things_triplets_400k_file
    elif data_size == "4000k":
        filename = cfg.things_triplets_4000k_file
    else:
        raise ValueError(f"Data size {data_size} is not supported")
    triplet_file = CORPUS / "things" / filename
    with open(triplet_file, mode="r", encoding="utf-8") as fp:
        triplet_corpus = []
        for line in fp:
            ids = line.strip().split(" ")
            triplet = []
            for i in ids:
                triplet.append(things[int(i)])
            triplet_corpus.append(triplet)
    return triplet_corpus


def things_category_gpt_descriptions() -> List[Dict]:
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    description_file = CORPUS / "things" / cfg.category_gpt_desc_file
    assert description_file.is_file(), f"{description_file} not found"
    with open(description_file, mode="r", encoding="utf-8") as fp:
        category_descs = json.load(fp)
    return category_descs


def things_category_members(sort: bool = True) -> Dict:
    path = CORPUS / "things" / "typicality"
    categories = {}
    things = things_corpus()
    things = {d["seqid"]: d for d in things}
    for file in path.glob("*.csv"):
        indices_rating = []
        with open(file, mode="r", encoding="utf-8") as fp:
            for i, line in enumerate(fp):
                if i == 0:
                    continue
                values = line.strip().split(",")
                indices_rating.append((int(values[0]), float(values[1])))
        if sort:
            indices_rating = sorted(indices_rating, key=lambda x: x[1], reverse=True)
        indices = [ir[0] for ir in indices_rating]
        categories[file.stem.replace(" ", "_")] = [things[i] for i in indices]
    return categories


def retrieve_gpt_descs_for_things(reload: bool = False) -> List[Dict]:
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    description_file = CORPUS / "things" / cfg.things_gpt_desc_file
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    dataset = []
    if reload or not description_file.is_file():
        things = things_corpus()
        for t in things:
            word = t["word"].replace("_", " ")
            print(f"Processing {t['seqid']} {word} ...")
            content = cfg.things_desc_request_template.replace("$word", word)
            content = content.replace("$definition", t["description"])
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": content}],
                temperature=0.8,
                max_tokens=1000,
                top_p=1,
                frequency_penalty=0,
                presence_penalty=0,
            )
            descriptions = response.choices[0].message.content.strip()
            descriptions = [d.strip() for d in descriptions.split("\n")]
            descriptions = [d for d in descriptions if d]
            desc_data = {
                "seqid": t["seqid"],
                "uniqueID": t["uniqueID"],
                "descriptions": descriptions,
            }
            dataset.append(desc_data)
        with open(description_file, mode="w", encoding="utf-8") as fp:
            json.dump(dataset, fp, indent=2)
    with open(description_file, mode="r", encoding="utf-8") as fp:
        dataset = json.load(fp)
    return dataset


def retrieve_gpt_descs_for_categories(reload: bool = False) -> List:
    """retrieve description using GPT api, some manual update to refine the result"""
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    category_descs = []
    description_file = CORPUS / "things" / cfg.category_gpt_desc_file
    if reload or not description_file.is_file():
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        categories = things_category_members(sort=True)
        for category, words in categories.items():
            words = [w["word"].replace("_", " ") for w in words]
            print(f"Processing category {category} ...")
            content = cfg.category_desc_request_template.replace("$category", category.replace("_", " "))
            content = content.replace("$examples", ", ".join(words))
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": content}],
                temperature=0.8,
                max_tokens=1000,
                top_p=1,
                frequency_penalty=0,
                presence_penalty=0,
            )
            description = response.choices[0].message.content.strip()
            data = {"category": category, "description": description}
            category_descs.append(data)
        with open(description_file, mode="w", encoding="utf-8") as fp:
            json.dump(category_descs, fp, indent=2)
    with open(description_file, mode="r", encoding="utf-8") as fp:
        category_descs = json.load(fp)
    return category_descs


def things_plus_categories() -> List:
    """Load the new things categories from the file"""
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    categories_file = CORPUS / "things" / cfg.things_plus_category_file
    assert categories_file.is_file(), f"{categories_file} not found"
    with open(categories_file, mode="r", encoding="utf-8") as fp:
        head_line = fp.readline().strip()
    categories = head_line.split("\t")[2:]
    return categories
