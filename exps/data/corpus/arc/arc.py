import json
from pathlib import Path
from typing import List, Dict

from exps import CORPUS
from exps.utils.config import init_config


def _parse_arc_json_line(json_line: str) -> Dict:
    data = json.loads(json_line)
    data_id = data["id"]
    choices = {w["label"]: w["text"] for w in data["question"]["choices"]}
    question = data["question"]["stem"]
    answer_key = data.get("answerKey", '')
    if answer_key:
        answer_index = list(choices.keys()).index(answer_key)
    else:
        answer_index = -1
    return {
        "data_id": data_id,
        "context": '',
        "question": question,
        "choices": list(choices.values()),
        "answer_index": answer_index
    }


def arc_corpus(difficulty: str, split: str) -> List[Dict]:
    cfg = init_config(str(Path(__file__).parent), "config.yaml")
    assert split in ["train", "dev", "test"]
    assert difficulty in ["easy", "challenge"]
    file = cfg.arc_corpus_file.get(difficulty).get(split)
    corpus_file = CORPUS / f"arc-{difficulty}" / file
    with open(corpus_file, mode='r', encoding="utf-8") as fp:
        json_list = list(fp)
    corpus = []
    for json_str in json_list:
        data = _parse_arc_json_line(json_str)
        corpus.append(data)
    return corpus
