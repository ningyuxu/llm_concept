import re
import json
import string
import random
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np

from exps.utils.config import init_config

from exps.data.dataset.things import (
    load_things_dataset,
    load_things_category_dataset,
    load_things_plus_category_dataset,
    load_things_gpt_dataset,
)
from exps.data.dataset.wordnet import load_wordnet_dataset
from exps.data.dataset.simlex999 import load_simlex999_dataset
from exps.data.dataset.mturk771 import load_mturk771_dataset


def get_prompt_desc_tag(task: str) -> str:
    cfg = init_config(config_path=str(Path(__file__).parent.parent), config_file="config.yaml")
    if task == "ld2w":
        desc_tag = cfg.t_nl_desc
    else:
        desc_tag = cfg.t_desc
    return desc_tag


def get_prompt_support_template(task: str) -> str:
    cfg = init_config(config_path=str(Path(__file__).parent.parent), config_file="config.yaml")
    if task == "d2w":
        support_template = cfg.d2w_s_template
    elif task == "ld2w":
        support_template = cfg.ld2w_s_template
    elif task == "w2w":
        support_template = cfg.w2w_s_template
    else:
        raise ValueError(f"Unknown task {task}")
    return support_template


def get_prompt_query_template(task: str) -> str:
    cfg = init_config(config_path=str(Path(__file__).parent.parent), config_file="config.yaml")
    if task == "d2w":
        query_template = cfg.d2w_q_template
    elif task == "ld2w":
        query_template = cfg.ld2w_q_template
    elif task == "w2w":
        query_template = cfg.w2w_q_template
    else:
        raise ValueError(f"Task {task} not recognized.")
    return query_template


def fill_in_template(data: Dict, template: str) -> List[str]:
    word = data["word"]
    results = []
    for description in data["descriptions"]:
        result = template.replace("$word", word)
        result = result.replace("$description", description)
        results.append(result)
    return results


def build_support_prompt(task: str, support_dataset: List) -> str:
    template = get_prompt_support_template(task)
    prompt = ""
    for data in support_dataset:
        demo = random.choice(fill_in_template(data, template))
        prompt = f"{prompt}\n{demo}" if prompt else f"{demo}"
    return prompt


def build_query_prompt(task: str, support_prompt: str, query_data: Dict) -> Tuple[List[str], str]:
    template = get_prompt_query_template(task)
    q_prompts = fill_in_template(query_data, template)
    prompts = []
    for p in q_prompts:
        prompt = f"{support_prompt}\n{p}" if support_prompt else p
        prompts.append(prompt)
    desc_tag = get_prompt_desc_tag(task)
    return prompts, desc_tag


def trim_generation(input_str: str, eos_token: str = "", trim_article: bool = True) -> str:
    # Remove leading and trailing spaces
    input_str = input_str.strip()
    # Trim leading article if specified
    if trim_article:
        input_str = re.sub(r"^\s*(a|an|the)\s+", "", input_str, flags=re.IGNORECASE)
    # Keep only the string before the first return
    input_str = re.split(r"\.\s|\n", input_str, 1)[0].strip()
    # Trim trailing EOS token
    input_str = re.sub(f"{re.escape(eos_token)}$", "", input_str)
    # Trim trailing punctuation marks
    input_str = re.sub(r"[.,!?;:]+\s*$", "", input_str).strip()
    return input_str


def random_word() -> str:
    def random_word_length() -> int:
        # Parameters for the shifted Poisson distribution
        lambda_param = 5.80
        shift = 1
        # Generate a single Poisson sample
        poisson_sample_length = np.random.poisson(lambda_param)
        # Apply the shift to the sample
        return poisson_sample_length + shift

    # Define the possible characters: uppercase, lowercase, digits, and punctuation
    characters = string.ascii_lowercase
    # Generate a random string of the specified length
    random_string = "".join(random.choice(characters) for _ in range(random_word_length()))
    return random_string


def _format_dataset(dataset: List[Dict]) -> List[Dict]:
    """To convert wordnet dataset to concept which includes `synset`, `word`, `description`, `example` fields."""
    f_concepts = []
    for data in dataset:
        concept = {
            "uniqueid": data.get("uniqueID", ""),
            "synset": data.get("synset", ""),
            "word": data.get("word", "").replace("_", " "),
            "descriptions": data.get("descriptions", []),
            "synonyms": [s.replace("_", " ") for s in data.get("lemmas", [])],
        }
        f_concepts.append(concept)
    return f_concepts


def load_dataset(
    corpus: str,
    cache_path: str,
    split: str,
    split_ratio: float = 0.0,
    word_as_desc: bool = False,
    reload: bool = False,
) -> List:
    assert corpus in [
        "things",
        "things_gpt",
        "things_category",
        "things_plus_category",
        "wordnet",
        "wn_noun",
        "wn_verb",
        "wn_adj",
        "wn_adv",
        "simlex999",
        "mturk771",
    ]
    assert split in ["support", "query"], f"split must be one of 'support', 'query', but got {split}"
    assert 0 <= split_ratio < 1, f"split ratio must be between 0 and 1 (exclusive of 1), got {split_ratio}"
    if split_ratio == 0.0:
        cache_file = Path(cache_path) / f"{corpus}_dataset.json"
    else:
        cache_file = Path(cache_path) / f"{corpus}_dataset_split_{split_ratio}.json"

    if reload or not cache_file.is_file():
        # load dataset
        if corpus == "things":
            all_dataset = load_things_dataset()
        elif corpus == "things_gpt":
            all_dataset = load_things_gpt_dataset()
        elif corpus == "things_category":
            all_dataset = load_things_category_dataset()
        elif corpus == "things_plus_category":
            all_dataset = load_things_plus_category_dataset()
        elif corpus == "wordnet":
            all_dataset = load_wordnet_dataset()
        elif corpus in ["wn_noun", "wn_verb", "wn_adj", "wn_adv"]:
            pos = corpus.split("_")[1].upper()
            all_dataset = load_wordnet_dataset(pos=pos)
        elif corpus == "simlex999":
            all_dataset = load_simlex999_dataset()
        elif corpus == "mturk771":
            all_dataset = load_mturk771_dataset()
        else:
            raise ValueError(f"Unknown corpus {corpus}")
        # format dataset
        all_dataset = _format_dataset(all_dataset)
        all_dataset = random.sample(all_dataset, len(all_dataset))
        # split dataset
        if split_ratio == 0.0:
            dataset = {"support": all_dataset, "query": all_dataset}
        else:
            n_support = int(len(all_dataset) * split_ratio)
            support_dataset = all_dataset[:n_support]
            query_dataset = all_dataset[n_support:]
            dataset = {"support": support_dataset, "query": query_dataset}
        # save dataset to cache file
        with open(cache_file, mode="w", encoding="utf-8") as fp:
            json.dump(dataset, fp, ensure_ascii=False, indent=2)
    else:
        # load dataset from cache file
        with open(cache_file, mode="r", encoding="utf-8") as fp:
            dataset = json.load(fp)

    if word_as_desc:  # set description to word if requested
        for data in dataset[split]:
            data["descriptions"] = [data["word"]]

    return dataset[split]
