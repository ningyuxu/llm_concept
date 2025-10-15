from pathlib import Path
from typing import List, Dict, Optional

from exps import CORPUS
from exps.utils.config import init_config


def _parse_mturk771_line(seqid: int, line: str) -> Optional[Dict]:
    values = [v.strip() for v in line.strip().split('\t')]
    word1 = values[0].strip()
    word2 = values[1].strip()
    rating = values[2].strip()
    try:
        rating = float(rating)
        return {"seqid": seqid, "word1": word1, "word2": word2, "rating": rating}
    except ValueError:
        return None


def mturk771_corpus() -> List[Dict]:
    cfg = init_config(str(Path(__file__).parent), "config.yaml")
    corpus_file = CORPUS / "mturk771" / cfg.mturk771_corpus_file
    with open(corpus_file, mode='r', encoding="utf-8") as fp:
        corpus = []
        for i, line in enumerate(fp):
            data = _parse_mturk771_line(i, line)
            if data is not None:
                corpus.append(data)
    return corpus
