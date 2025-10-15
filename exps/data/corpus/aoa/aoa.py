import json
from pathlib import Path
from typing import List, Dict, Optional

from exps import CORPUS
from exps.utils.config import init_config


def _parse_aoa_line(seqid: int, head: List, line: str) -> Optional[Dict]:
    values = [v.strip('"') for v in line.strip().split('\t')]
    head_values = {h: v for h, v in zip(head, values)}
    word = head_values["Word"].strip()
    aoa_rating = head_values["Rating.Mean"].strip()
    try:
        aoa_rating = float(aoa_rating)
        return {
            "seqid": seqid,
            "word": word,
            "aoa_rating": aoa_rating
        }
    except ValueError:
        return None


def aoa_corpus() -> List[Dict]:
    cfg = init_config(str(Path(__file__).parent), "config.yaml")
    corpus_file = CORPUS / "aoa" / cfg.aoa_corpus_file
    with open(corpus_file, mode='r', encoding="utf-8") as fp:
        corpus = []
        for i, line in enumerate(fp):
            if i == 0:
                head = [h.strip('"') for h in line.strip().split('\t')]
                continue
            data = _parse_aoa_line(i, head, line)
            if data is not None:
                corpus.append(data)
    return corpus


def aoa_lookup_table(reload: bool = False) -> Dict:
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    table_path = CORPUS / "aoa"
    table_file = table_path / cfg.aoa_lookup_table_file
    if reload or not table_file.is_file():
        words = aoa_corpus()
        table = {}
        for data in words:
            table[data["word"]] = data["aoa_rating"]
        with open(table_file, mode='w', encoding="utf-8") as fp:
            json.dump(table, fp)
    else:
        with open(table_file, mode='r', encoding="utf-8") as fp:
            table = json.load(fp)
    return table
