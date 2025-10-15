import json
from pathlib import Path
from typing import List, Dict

from wordfreq import word_frequency, zipf_frequency

from exps import CORPUS
from exps.utils.config import init_config


def _unify_concrete_pos(pos: str) -> str:
    mapper = {
        "0": "X",
        "Adjective": "ADJ",
        "Adverb": "ADV",
        "Article": "DET",
        "Conjunction": "CCONJ",
        "Determiner": "DET",
        "Ex": "ADV",
        "Interjection": "INTJ",
        "Letter": "PRON",
        "Name": "NOUN",
        "Not": "ADV",
        "Noun": "NOUN",
        "Number": "NUM",
        "Preposition": "ADP",
        "Pronoun": "PRON",
        "To": "ADP",
        "Unclassified": "X",
        "Verb": "VERB",
        "#N/A": "X",
    }
    return mapper.get(pos, "X")


def _parse_data_line(line: str) -> Dict:
    values = line.strip().split('\t')
    word = values[0].strip().replace(' ', '_')
    bigram = values[1].strip()
    conc_m = values[2].strip()
    percent_known = values[6].strip()
    subtlex = values[7].strip()
    pos = _unify_concrete_pos(values[8].strip())
    return {
        "word": word,
        "bigram": True if bigram == '1' else False,
        "conc_m": float(conc_m),
        "percent_known": float(percent_known),
        "subtlex": int(subtlex),
        "pos": pos,
        "word_f": word_frequency(word.replace('_', ' '), lang="en"),
        "zipf_f": zipf_frequency(word.replace('_', ' '), lang="en"),
    }


def concreteness_corpus() -> List[Dict]:
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    corpus_file = CORPUS / "concreteness" / cfg.concreteness_corpus_file
    with open(corpus_file, mode='r', encoding="utf-8") as fp:
        words = []
        for i, line in enumerate(fp):
            if i == 0:  # pass head
                continue
            data = _parse_data_line(line)
            if data:
                words.append(data)
    return words


def concreteness_lookup_table(reload: bool = False) -> Dict:
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    table_path = CORPUS / "concreteness"
    table_file = table_path / cfg.concrete_lookup_table_file
    if reload or not table_file.is_file():
        words = concreteness_corpus()
        table = {}
        for data in words:
            table[data["word"]] = data["conc_m"]
        with open(table_file, mode='w', encoding="utf-8") as fp:
            json.dump(table, fp)
    else:
        with open(table_file, mode='r', encoding="utf-8") as fp:
            table = json.load(fp)
    return table
