from typing import List, Dict


def wordnet_dataset_to_concepts(dataset: List[Dict], example_required: bool = False) -> List[Dict]:
    """
    To convert wordnet dataset to concept which includes `synset`, `word`, `description`, `example` fields.
    """
    concepts = []
    for data in dataset:
        concept = {
            "uniqueid": data.get("uniqueID", ''),
            "synset": data.get("synset", ''),
            "word": data.get("word", '').replace('_', ' '),
            "descriptions": data.get("descriptions", []),
            "synonyms": [s.replace('_', ' ') for s in data.get("lemmas", [])],
            "example": '' if not data.get("examples", []) else data.get("examples", [])[0]
        }
        if example_required and not concept["example"]:
            continue
        concepts.append(concept)
    return concepts
