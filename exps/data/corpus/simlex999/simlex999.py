from pathlib import Path
from typing import List, Dict, Optional

from exps import CORPUS
from exps.utils.config import init_config


def _parse_simlex999_line(seqid: int, head: List, line: str) -> Optional[Dict]:
    values = [v.strip() for v in line.strip().split('\t')]
    head_values = {h: v for h, v in zip(head, values)}
    word1 = head_values["word1"].strip()
    word2 = head_values["word2"].strip()
    rating = head_values["SimLex999"].strip()
    try:
        rating = float(rating)
        return {"seqid": seqid, "word1": word1, "word2": word2, "rating": rating}
    except ValueError:
        return None


def simlex999_corpus() -> List[Dict]:
    cfg = init_config(str(Path(__file__).parent), "config.yaml")
    corpus_file = CORPUS / "simlex999" / cfg.simlex999_corpus_file
    with open(corpus_file, mode='r', encoding="utf-8") as fp:
        corpus = []
        for i, line in enumerate(fp):
            if i == 0:
                head = [h.strip('"') for h in line.strip().split('\t')]
                continue
            data = _parse_simlex999_line(i, head, line)
            if data is not None:
                corpus.append(data)
    return corpus
