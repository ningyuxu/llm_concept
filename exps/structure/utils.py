import json
import pickle
from omegaconf import OmegaConf, DictConfig
from pathlib import Path
from typing import List, Tuple, Dict, Union

import pandas as pd
import numpy as np
import torch

from exps import logger, CORPUS, OUTPUT


def get_sorted_embs(
    cfg: DictConfig, embedding_file: str | Path, synset2uid: Dict = None
) -> Tuple[np.ndarray, List, List, List]:
    word_list, synset_list, emb_list, generation_list = get_emb_info(embedding_file)
    sorted_embs, uid_recs, word_recs, gen_recs = sort_emb_by_word_id(
        cfg=cfg,
        word_list=word_list,
        synset_list=synset_list,
        emb_list=emb_list,
        generation_list=generation_list,
        synset2uid=synset2uid,
    )
    return sorted_embs, uid_recs, word_recs, gen_recs


def get_emb_info(embedding_file: str | Path) -> Tuple[List, List, List, List]:
    emb_list = []
    word_list = []
    synset_list = []
    generation_list = []
    with open(embedding_file, mode="rb") as fp:
        results = pickle.load(fp)
        if "results" in results:
            results = results["results"]
        for i in range(len(results)):
            assert len(results[i]["embeddings"]) == 1, "Length of `embeddings` != 1"
            embs_for_ana = results[i]["embeddings"][0][-1]
            emb_list.append(embs_for_ana)
            word_list.append(results[i]["query_data"]["word"])
            synset_list.append(results[i]["query_data"]["synset"])
            generation_list.append(results[i]["generations"][0])
    return word_list, synset_list, emb_list, generation_list


def sort_emb_by_word_id(
    cfg: DictConfig,
    word_list: List,
    synset_list: List,
    emb_list: List,
    generation_list: List,
    synset2uid: Dict = None,
) -> Tuple[np.ndarray, List, List, List]:
    unique_id_file = CORPUS / "hmnrep" / cfg.unique_id_file
    assert unique_id_file.is_file(), f"Check unique_id_file at {unique_id_file}"
    # get word_synset_to_uid file
    ws2uid_file = CORPUS / "hmnrep" / cfg.ws2uid_file
    assert ws2uid_file.is_file(), f"Check ws2uid_file at {ws2uid_file}"
    with open(ws2uid_file, mode="r") as f:
        ws2uid = json.load(f)
    # get unique word ids from word_list and synset_list
    uid_list = []
    for i in range(len(word_list)):
        ws = "_".join((word_list[i].replace(" ", "_"), synset_list[i]))
        if ws in ws2uid:
            uid = ws2uid[ws]
        else:
            assert synset2uid is not None, "Need to provide synset2uid"
            uid = synset2uid[synset_list[i]]
        uid_list.append(uid)
    # get sorted unique word ids
    with open(unique_id_file, mode="r") as f:
        lines = f.readlines()
    sorted_uids = []
    for i in range(len(lines)):
        sorted_uids.append(lines[i].strip("\n"))
    assert len(uid_list) == len(sorted_uids), (
        f"Mismatch between the embeddings and words: Embeddings {len(word_list)}, Words {len(lines)}"
    )
    # get sorted embeddings
    sorted_emb_list = []
    uid_recs = []
    word_recs = []
    gen_recs = []
    count = 0
    for i in range(len(sorted_uids)):
        w = sorted_uids[i]
        if w not in uid_list:
            continue
        else:
            idx = uid_list.index(w)
            sorted_emb_list.append(emb_list[idx])
            uid_recs.append(i)
            word_recs.append(word_list[idx])
            gen_recs.append(generation_list[idx])
            count += 1
    assert count == len(word_list)
    sorted_emb_list = np.stack(sorted_emb_list, axis=0).astype(np.float64)
    return sorted_emb_list, uid_recs, word_recs, gen_recs


def get_sorted_ft(cfg: DictConfig) -> np.ndarray:
    import fasttext

    ft_file = CORPUS / "static_wv" / cfg.fasttext_file
    ft = fasttext.load_model(str(ft_file))
    things_file = CORPUS / "hmnrep" / cfg.things_corpus_file
    things_df = pd.read_csv(things_file, sep="\t")
    emb_list = []
    for i in range(len(things_df)):
        word = things_df.loc[i, "Word"]
        wv = ft.get_word_vector(word)
        emb_list.append(wv)
    sorted_ft = np.stack(emb_list, axis=0)
    return sorted_ft


def get_sorted_glove(
    cfg: DictConfig,
) -> Tuple[np.ndarray, Dict[int, Union[np.ndarray, list]], Dict[int, int], List[int]]:
    from gensim.models import KeyedVectors

    glove_file = CORPUS / "static_wv" / cfg.glove_file
    glove_kv = KeyedVectors.load_word2vec_format(str(glove_file), binary=False, no_header=True)
    things_file = CORPUS / "hmnrep" / cfg.things_corpus_file
    things_df = pd.read_csv(things_file, sep="\t")

    glove_dict = dict()
    glove_list = []
    missing_ids = []
    org2new_ids = dict()

    new_idx = 0
    for i in range(len(things_df)):
        word = things_df.loc[i, "Word"]

        if word in glove_kv:
            glove_vec = glove_kv[word]
            glove_dict[i] = glove_vec
            glove_list.append(glove_vec)
            org2new_ids[i] = new_idx
            new_idx += 1
        else:
            missing_ids.append(i)
            # logger.info(f"Missing GloVe vector for index {i} (word={word})")
    sorted_glove = np.stack(glove_list, axis=0)
    return sorted_glove, glove_dict, org2new_ids, missing_ids


def get_sorted_word2vec(
    cfg: DictConfig,
) -> Tuple[np.ndarray, Dict[int, Union[np.ndarray, list]], Dict[int, int], List[int]]:
    from gensim.models import KeyedVectors

    w2v_file = CORPUS / "static_wv" / cfg.word2vec_file
    kv = KeyedVectors.load_word2vec_format(w2v_file, binary=True)

    things_file = CORPUS / "hmnrep" / cfg.things_corpus_file
    things_df = pd.read_csv(things_file, sep="\t")

    w2v_dict = dict()
    w2v_list = []
    missing_ids = []
    org2new_ids = dict()

    new_idx = 0
    for i in range(len(things_df)):
        word = things_df.loc[i, "Word"]

        if word in kv:
            vec = kv[word]
            w2v_dict[i] = vec
            w2v_list.append(vec)
            org2new_ids[i] = new_idx
            new_idx += 1
        else:
            missing_ids.append(i)
            # logger.info(f"Missing Word2Vec for index {i} (word={word})")
    sorted_w2v = np.stack(w2v_list, axis=0)
    return sorted_w2v, w2v_dict, org2new_ids, missing_ids


def get_sorted_bert(
    cfg: DictConfig,
) -> Tuple[np.ndarray, Dict[int, Union[np.ndarray, list]], Dict[int, int], List[int]]:
    from gensim.models import KeyedVectors

    bert_file = CORPUS / "static_wv" / cfg.bert_file
    kv = KeyedVectors.load_word2vec_format(bert_file, binary=False)

    things_file = CORPUS / "hmnrep" / cfg.things_corpus_file
    things_df = pd.read_csv(things_file, sep="\t")

    bert_dict = dict()
    bert_list = []
    missing_ids = []
    org2new_ids = dict()

    new_idx = 0
    for i in range(len(things_df)):
        word = things_df.loc[i, "Word"]

        if word in kv:
            vec = kv[word]
            bert_dict[i] = vec
            bert_list.append(vec)
            org2new_ids[i] = new_idx
            new_idx += 1
        else:
            missing_ids.append(i)
            # logger.info(f"Missing Word2Vec for index {i} (word={word})")
    sorted_bert = np.stack(bert_list, axis=0)
    return sorted_bert, bert_dict, org2new_ids, missing_ids


def match_embs_with_sensevec(
    sorted_embs: np.ndarray,
    sense_vec_dict: Dict[int, Union[np.ndarray, list]],
) -> Tuple[np.ndarray, np.ndarray, Dict[int, int], List[int]]:
    """
    Match sorted embeddings with sense vectors, filtering out missing entries.

    Returns:
        matched_embs: Embeddings that have corresponding sense vectors
        matched_sensevecs: Sense vectors that have corresponding embeddings
        org2new_ids: Mapping from original indices to new indices
        missing_ids: List of original indices that are missing sense vectors
    """
    n_concepts = len(sorted_embs)
    emb_list = []
    sensevec_list = []
    missing_ids = []
    org2new_ids = dict()

    new_idx = 0
    for i in range(n_concepts):
        if i in sense_vec_dict:
            emb_list.append(sorted_embs[i])
            sensevec_list.append(sense_vec_dict[i])
            org2new_ids[i] = new_idx
            new_idx += 1
        else:
            missing_ids.append(i)

    assert emb_list and sensevec_list, (
        "No matching embeddings found for sense vectors. Check the sense vector dictionary."
    )

    matched_embs = np.stack(emb_list, axis=0)
    matched_sensevecs = np.stack(sensevec_list, axis=0)
    return matched_embs, matched_sensevecs, org2new_ids, missing_ids


def get_sense_vectors(
    cfg: DictConfig,
) -> Tuple[np.ndarray, Dict[int, Union[np.ndarray, list]], Dict[int, int], List[int]]:
    from exps.models.sensevec import (
        load_sense_vectors,
        vector_by_word_and_index,
        load_sensekey_map,
    )

    sv_file = CORPUS / "static_wv" / cfg.sensevec_file
    logger.info(f"Loading from SenseVec: {sv_file}")
    kv = load_sense_vectors(sv_file, use_mmap=False)
    wid2sk = load_sensekey_map(CORPUS / "static_wv" / cfg.sense_key_map)

    things_file = CORPUS / "hmnrep" / cfg.things_corpus_file
    things_df = pd.read_csv(things_file, sep="\t")

    sensevec_dict = dict()
    sensevec_list = []
    missing_ids = []
    org2new_ids = dict()

    new_idx = 0
    for i in range(len(things_df)):
        # word = things_df.loc[i, "Word"]
        wordnet_id = things_df.loc[i, "Wordnet ID2"]
        sense_key = things_df.loc[i, "Wordnet ID3"]

        if wordnet_id in wid2sk:
            key = wid2sk[wordnet_id]
            if sense_key != key:
                # logger.info(f"Sense key mismatch: {sense_key} != {key} for WordNet ID {wordnet_id}")
                sense_key = key
        # else:
        #     logger.info(f"Missing WordNet ID: {wordnet_id} (key={sense_key}, word={word})")

        sense_vec = vector_by_word_and_index(kv=kv, sense_key=sense_key)
        if sense_vec is not None:
            sensevec_dict[i] = sense_vec
            sensevec_list.append(sense_vec)
            org2new_ids[i] = new_idx
            new_idx += 1
        else:
            missing_ids.append(i)
            # logger.info(f"Missing sense vector for index {i} (key={sense_key}, word={word})")
    sorted_sensevec = np.stack(sensevec_list, axis=0)
    return sorted_sensevec, sensevec_dict, org2new_ids, missing_ids


def get_sorted_spose(cfg: DictConfig) -> np.ndarray:
    spose_embs_file = CORPUS / "hmnrep" / cfg.spose_embs_file
    logger.info(f"Loading from SPOSE: {spose_embs_file}")
    sorted_embs = np.loadtxt(spose_embs_file)
    return sorted_embs


def get_result_path(
    cfg: DictConfig,
    dn: str,
    result_dir: str,
) -> Path:
    if cfg.rep_type == "llm":
        p = parsing_parameters(cfg)
        emb_file = get_embedding_file(
            cfg=cfg,
            model_name=cfg.model,
            task=p.task,
            s_corpus=p.s_corpus,
            q_corpus=p.q_corpus,
            baseline=p.baseline,
            n_demos=p.n_demos[0],
            n_queries=p.n_queries,
            run_id=p.n_runs,
        )
        file_name = "".join(str(emb_file).split("/")[-1].split(".")[:-1])
        file_name = "_".join(file_name.split("_")[:-2])
    else:
        file_name = cfg.rep_type
    path = OUTPUT / cfg.experiment / result_dir / dn
    stem = f"{file_name}"
    result_path = path / stem
    result_path.mkdir(exist_ok=True, parents=True)
    return result_path


def get_embedding_file(
    cfg: DictConfig,
    model_name: str,
    task: str,
    s_corpus: str,
    q_corpus: str,
    baseline: str,
    n_demos: int,
    n_queries: int,
    run_id: int,
) -> Path:
    model = cfg[model_name].local_dir
    path = OUTPUT / "reverse_dictionary" / "embed_concept" / model
    path.mkdir(parents=True, exist_ok=True)
    file = f"{model.replace('/', '-')}_{task}_{s_corpus}_{q_corpus}_{baseline}_{n_demos}_{n_queries}_{run_id}.pkl"
    return path / file


def parsing_parameters(cfg: DictConfig) -> DictConfig:
    p = OmegaConf.create()
    # - models
    model_names = cfg.get("model", "llama3_70b")
    if isinstance(model_names, str):
        model_names = [model_names]
    p.model_names = model_names
    # - task
    task = cfg.get("task", "d2w")
    assert task in ["d2w", "w2w", "ld2w"]
    p.task = task
    # - support corpus
    s_corpus = cfg.get("s_corpus", "things")
    assert s_corpus in ["things", "wordnet"]
    p.s_corpus = s_corpus
    # - query corpus
    q_corpus = cfg.get("q_corpus", "things_all")
    assert q_corpus in [
        "things",
        "things_all",
        "things_gpt",
        "things_category",
        "wordnet",
        "wn_noun",
        "wn_verb",
        "wn_adj",
        "wn_adv",
        "simlex999",
        "mturk771",
        "hyperlex",
    ]
    p.q_corpus = q_corpus
    # - baseline
    baseline = cfg.get("baseline", None)
    assert baseline in ["random", "mismatch", "shuffle-30", "shuffle-60", "shuffle-100", None]
    p.baseline = baseline
    # - demos
    n_demos = cfg.get("n_demos", 24)
    if isinstance(n_demos, int):
        n_demos = [n_demos]
    p.n_demos = n_demos
    # - query
    n_queries = cfg.get("n_queries", 0)
    p.n_queries = n_queries
    # - runs
    n_runs = cfg.get("n_runs", 1)
    p.n_runs = n_runs
    return p


def save_result_as_npz(result: Dict, filename: Union[str, Path]) -> None:
    """
    Takes a dict whose values are torch.Tensors (or anything convertible
    to np.ndarray) and writes them all into a single .npz file.
    """
    to_save = {}
    for key, val in result.items():
        if isinstance(val, torch.Tensor):
            # move to CPU and convert
            to_save[key] = val.detach().cpu().numpy()
        else:
            # assume it's already array-like
            to_save[key] = np.asarray(val)
    np.savez_compressed(filename, **to_save)
