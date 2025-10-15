import json
from pathlib import Path
from typing import List, Dict

from exps import CORPUS
from exps.utils.config import init_config

MASKER = '_'


def _parse_winogrande_json_line(json_line: str) -> Dict:
    data = json.loads(json_line)
    data_id = data["qID"]
    sentence = data["sentence"]
    option1 = data["option1"]
    option2 = data["option2"]
    masker_left = sentence[:sentence.find(MASKER)].strip()
    masker_right = sentence[sentence.find(MASKER) + len(MASKER):].strip()
    choices = [
        f"{option1} {masker_right}",
        f"{option2} {masker_right}",
    ]
    answer_key = data.get("answer", '')
    if answer_key:
        answer_index = int(answer_key) - 1
    else:
        answer_index = -1
    return {
        "data_id": data_id,
        "context": '',
        "question": masker_left,
        "choices": choices,
        "answer_index": answer_index
    }


def winogrande_corpus(split: str) -> List[Dict]:
    cfg = init_config(str(Path(__file__).parent), "config.yaml")
    assert split in ["train", "dev", "test"]
    corpus_file = CORPUS / "winogrande" / cfg.winogrande_corpus_file[split]
    with open(corpus_file, mode='r', encoding="utf-8") as fp:
        json_list = list(fp)
    corpus = []
    for json_str in json_list:
        data = _parse_winogrande_json_line(json_str)
        corpus.append(data)
    return corpus
