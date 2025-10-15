import string
import itertools
from pathlib import Path
from typing import List, Dict

from exps import CORPUS
from exps.utils.config import init_config


def _parse_semproj_feature_line(seqid: int, head: List, line: str) -> Dict:
    values = [v.strip('"') for v in line.strip().split('\t')]
    head_values = {h: v for h, v in zip(head, values)}
    dimension = head_values["Dimension"]
    positive_1 = head_values["Positive 1"].strip()
    positive_2 = head_values["Positive 2"].strip()
    positive_3 = head_values["Positive 3"].strip()
    negative_1 = head_values["Negative 1"].strip()
    negative_2 = head_values["Negative 2"].strip()
    negative_3 = head_values["Negative 3"].strip()
    return {
        "seqid": seqid,
        "dimension": dimension,
        "positive": [positive_1, positive_2, positive_3],
        "negative": [negative_1, negative_2, negative_3]
    }


def semproj_features() -> List[Dict]:
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    corpus_file = CORPUS / "semproj" / cfg.semproj_feature_file
    with open(corpus_file, mode='r', encoding="utf-8") as fp:
        features = []
        for i, line in enumerate(fp):
            if i == 0:
                head = [h.strip('"') for h in line.strip().split('\t')]
                continue
            dimensions = _parse_semproj_feature_line(i, head, line)
            features.append(dimensions)
    return features


def semproj_categories() -> Dict:
    cfg = init_config(config_path=str(Path(__file__).parent), config_file="config.yaml")
    corpus_file = CORPUS / "semproj" / cfg.semproj_category_file
    with open(corpus_file, mode='r', encoding="utf-8") as fp:
        values_list = []
        for i, line in enumerate(fp):
            if i == 0:
                head = [h.strip() for h in line.split('\t')]
                continue
            values = [v.strip() for v in line.split('\t')]
            values_list.append(values)
        values_list = list(zip(*itertools.zip_longest(*values_list, fillvalue='')))
        values = zip(*values_list)
        head_values = {h: v for h, v in zip(head, values)}
        categories = {}
        for h, vs in head_values.items():
            vs = [v for v in vs if v]
            if h in ["cities", "names", "states"]:
                vs = [v.replace('-', ' ') for v in vs]
                vs = [v.replace('_', ' ') for v in vs]
                vs = [string.capwords(v) for v in vs]
            categories[h] = vs
    return categories
