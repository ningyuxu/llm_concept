import json

from omegaconf import DictConfig
from pathlib import Path
import pickle
from typing import List, Tuple, Dict, Union, Optional
from exps import logger, OUTPUT, CORPUS

from .utils import get_embedding_file, parsing_parameters
import numpy as np
import pandas as pd

import nibabel as nib
from sklearn.model_selection import KFold


def load_model_brain_reps(
    cfg: DictConfig,
    sub: str,
    session: str,  # = "all"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    betas, uids, group_assignments = load_sub_data(cfg=cfg, sub=sub, k_fold=cfg.reg.k_fold, session=session)
    # Load LLM / SPoSE / word2vec representations
    if cfg.rep_type in ["general", "llm", "model"]:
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
        logger.info(f"Load embeddings from {emb_file}")
        sorted_reps, _, _, _ = get_sorted_embs(cfg=cfg, embedding_file=emb_file)
    elif cfg.rep_type == "spose":
        sorted_reps = get_sorted_spose(cfg=cfg)
    elif cfg.rep_type == "fasttext":
        sorted_reps = get_sorted_ft(cfg=cfg)
    else:
        raise ValueError(f"Unknown type of representations: {cfg.rep_type}")
    model_reps = np.vstack(sorted_reps[uids])

    assert model_reps.shape[0] == betas.shape[0] == len(uids), (
        f"Mismatch in number of concepts: Representation ({model_reps.shape[0]}), "
        f"MRI betas ({betas.shape[0]}), and UIDs ({len(uids)})"
    )
    logger.info(f"Loaded Betas: shape = {betas.shape} \nModel Representations: shape = {model_reps.shape}")
    return model_reps, betas, uids, sorted_reps, group_assignments


def load_sub_data(
    cfg: DictConfig, sub: str, k_fold: int = 20, session: str = "all"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if session == "all":
        logger.info("Use data from all sessions.")

        # Load fMRI data
        mri_uid_data_dir = OUTPUT / "encoding" / "dataset" / f"sub{sub}-{cfg.corpus}"
        mri_uid_data_dir.mkdir(exist_ok=True, parents=True)
        mri_data_file = mri_uid_data_dir / f"sub{sub}_betas.npy"
        uid_data_file = mri_uid_data_dir / f"sub{sub}_uids.npy"

        # load data from file if it exists
        if mri_data_file.is_file() and uid_data_file.is_file():
            logger.info(f"Loading data from {mri_data_file}")
            betas_final = np.load(mri_data_file)
            uids_final = np.load(uid_data_file)
        else:
            # collect fMRI data
            voxels_file = (
                OUTPUT / "encoding" / "voxel_selection" / f"sub{sub}_voxels" / f"gray_matter_sub{sub}.npy"
            )
            selected_voxels = np.load(voxels_file)
            # get fMRI data
            betas_vol_dir = CORPUS / "mri" / cfg.mri_betas_dir
            betas_dir = CORPUS / "mri" / "betas_csv"
            stimdata = pd.read_csv(betas_dir / f"sub-{sub}_StimulusMetadata.csv")
            # voxdata = pd.read_csv(betas_dir / f"sub-{sub}_VoxelMetadata.csv")
            uid2idx = get_uid2idx(cfg)
            betas_rec = []
            uids_rec = []
            # loop over sessions to get all data
            for i in range(1, 13):
                session = "0" + str(i) if i < 10 else str(i)
                ses_stimdata = stimdata[
                    (stimdata["subject_id"] == int(sub)) & (stimdata["session"] == int(session))
                ]
                ses_betas, ses_uids, ses_groups, train_mask, test_mask = get_ses_betas(
                    betas_dir=betas_vol_dir,
                    sub=sub,
                    session=session,
                    uid2idx=uid2idx,
                    ses_stimdata=ses_stimdata,
                )
                roi_betas = ses_betas[:, selected_voxels]
                betas_rec.append(roi_betas)
                # get corresponding LLM / SPoSE / fastText representations
                uinds = [uid2idx[uid] for uid in ses_uids]
                uids_rec.extend(uinds)
                assert ses_betas.shape[0] == roi_betas.shape[0] == len(uinds), (
                    f"Mismatch between ses_betas ({ses_betas.shape[0]}), roi_betas ({roi_betas.shape[0]}), "
                    f"and uids ({len(uinds)})"
                )

            betas_rec = np.vstack(betas_rec)
            uid2betas = dict()
            for i in range(len(uids_rec)):
                beta = betas_rec[i]
                if uids_rec[i] not in uid2betas:
                    uid2betas[uids_rec[i]] = []
                uid2betas[uids_rec[i]].append(beta)
            betas_final = np.vstack([np.mean(uid2betas[uid], axis=0) for uid in uid2betas.keys()])
            uids_final = np.stack(list(uid2betas.keys()), axis=0)

            # cache data
            mri_uid_data_dir = OUTPUT / "encoding" / "dataset" / f"sub{sub}-{cfg.corpus}"
            mri_uid_data_dir.mkdir(exist_ok=True, parents=True)
            mri_data_file = mri_uid_data_dir / f"sub{sub}_betas.npy"
            if not mri_data_file.is_file():
                np.save(mri_data_file, betas_final)
            uid_data_file = mri_uid_data_dir / f"sub{sub}_uids.npy"
            if not uid_data_file.is_file():
                np.save(uid_data_file, uids_final)

    else:
        logger.info(f"Use data from session {session}.")
        voxels_file = (
            OUTPUT / "encoding" / "voxel_selection" / f"sub{sub}_voxels" / f"gray_matter_sub{sub}.npy"
        )
        selected_voxels = np.load(voxels_file)
        # get fMRI data
        betas_vol_dir = CORPUS / "mri" / cfg.mri_betas_dir
        betas_dir = CORPUS / "mri" / "betas_csv"
        stimdata = pd.read_csv(betas_dir / f"sub-{sub}_StimulusMetadata.csv")
        uid2idx = get_uid2idx(cfg)

        session = "0" + str(int(session)) if int(session) < 10 else str(int(session))
        ses_stimdata = stimdata[
            (stimdata["subject_id"] == int(sub)) & (stimdata["session"] == int(session))
        ]
        ses_betas, ses_uids, ses_groups, train_mask, test_mask = get_ses_betas(
            betas_dir=betas_vol_dir, sub=sub, session=session, uid2idx=uid2idx, ses_stimdata=ses_stimdata
        )
        betas_rec = ses_betas[:, selected_voxels]
        uids_rec = np.stack([uid2idx[uid] for uid in ses_uids])
        uid2betas = dict()
        for i in range(len(uids_rec)):
            beta = betas_rec[i]
            if uids_rec[i] not in uid2betas:
                uid2betas[uids_rec[i]] = []
            uid2betas[uids_rec[i]].append(beta)
        betas_final = np.vstack([np.mean(uid2betas[uid], axis=0) for uid in uid2betas.keys()])
        uids_final = np.stack(list(uid2betas.keys()), axis=0)

    assert betas_final.shape[0] == len(uids_final), (
        f"Mismatch in number of concepts: MRI betas ({betas_final.shape[0]}) and UIDs ({len(uids_final)})"
    )

    n_concepts = len(uids_final)
    logger.info(f"Number of examples (concepts): {n_concepts}")
    logger.info(f"K folds: {k_fold}")
    kf = KFold(n_splits=k_fold, shuffle=True)
    group_assignments = np.zeros(n_concepts, dtype=int)
    for group_number, (_, test_index) in enumerate(kf.split(betas_final), start=1):
        group_assignments[test_index] = group_number
    return betas_final, uids_final, group_assignments


def get_ses_betas(
    betas_dir: Path | str,
    sub: str,
    session: str,
    uid2idx: Dict,
    ses_stimdata: pd.DataFrame,
) -> Tuple[np.ndarray, List, List, List, List]:
    betas_rec = []
    groups_rec = []
    for i in range(1, 11):
        run = "0" + str(i) if i < 10 else str(i)
        conditions_f = (
            betas_dir
            / f"sub-{sub}"
            / f"ses-things{session}"
            / f"sub-{sub}_ses-things{session}_run-{run}_conditions.tsv"
        )
        conditions_df = pd.read_csv(conditions_f, sep="\t", index_col=0)
        conditions_df["uid"] = conditions_df["image_filename"].apply(get_uid_from_img)

        betas_f = (
            betas_dir
            / f"sub-{sub}"
            / f"ses-things{session}"
            / f"sub-{sub}_ses-things{session}_run-{run}_betas.nii.gz"
        )
        betas_data = nib.load(betas_f)
        betas_data = betas_data.get_fdata()
        betas_data = np.transpose(betas_data, (3, 0, 1, 2))
        idx = conditions_df[conditions_df["uid"] != ""].index.tolist()
        betas_data = betas_data[idx]
        uids = conditions_df[conditions_df["uid"] != ""].uid.tolist()
        for uid in uids:
            if uid not in uid2idx.keys():
                logger.info(f"Unknown {uid}: {conditions_df[conditions_df['uid'] == uid].image_filename}")
        betas_rec.append(betas_data)
        groups_rec.extend(len(betas_data) * [i - 1])
    betas_rec = np.vstack(betas_rec)
    betas_rec = betas_rec.reshape([betas_rec.shape[0], -1])
    uids_rec = ses_stimdata.concept.tolist()  # [:len(betas_rec)]
    train_mask = (ses_stimdata["trial_type"] == "train").tolist()
    test_mask = (ses_stimdata["trial_type"] == "test").tolist()
    return betas_rec, uids_rec, groups_rec, train_mask, test_mask


def get_uid_from_img(x):
    UIDMAP = {
        "ferris": "ferris_wheel",
        "sim": "sim_card",
        "hula": "hula_hoop",
    }
    x = x.split("/")[0]
    if ".jpg" in x:
        x = ""
    if x in UIDMAP:
        x = UIDMAP[x]
    return x


def get_uid2idx(cfg: DictConfig) -> Dict[str, int]:
    unique_id_file = CORPUS / "hmnrep" / cfg.unique_id_file
    assert unique_id_file.is_file(), f"Check unique_id_file at {unique_id_file}"
    with open(unique_id_file, mode="r") as f:
        lines = f.readlines()
    sorted_uids = []
    for i in range(len(lines)):
        sorted_uids.append(lines[i].strip("\n"))
    uid2idx = {uid: idx for idx, uid in enumerate(sorted_uids)}
    return uid2idx


def get_sorted_llm_reps(cfg: DictConfig, n_demo: int) -> np.ndarray:
    p = parsing_parameters(cfg)
    emb_file = get_embedding_file(
        cfg=cfg,
        model_name=cfg.model,
        task=p.task,
        s_corpus=p.s_corpus,
        q_corpus=p.q_corpus,
        baseline=p.baseline,
        n_demos=n_demo,
        n_queries=p.n_queries,
        run_id=p.n_runs,
    )
    logger.info(f"Load embeddings from {emb_file}")
    sorted_reps, _, _, _ = get_sorted_embs(cfg=cfg, embedding_file=emb_file)
    return sorted_reps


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

    ws2uid_file = CORPUS / "hmnrep" / cfg.ws2uid_file
    assert ws2uid_file.is_file(), f"Check unique_id_file at {ws2uid_file}"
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


def get_sorted_spose(cfg: DictConfig) -> np.ndarray:
    spose_embs_file = CORPUS / "hmnrep" / cfg.spose_embs_file
    logger.info(f"Loading from SPOSE: {spose_embs_file}")
    sorted_embs = np.loadtxt(spose_embs_file)
    return sorted_embs


def get_sorted_sensevec(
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


def match_data_with_sensevec(
    betas: np.ndarray,
    model_reps: np.ndarray,
    uids: np.ndarray,
    group_assignments: np.ndarray,
    sensevec_dict: Dict[int, Union[np.ndarray, list]],
    sensevec_missing_ids: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """
    Match sorted betas and model representations with sense vectors, filtering out missing entries.

    Returns:
        matched_betas: Betas that have corresponding sense vectors
        matched_reps: Representations that have corresponding sense vectors
        matched_sensevecs: Sense vectors that have corresponding embeddings
        group_assignments: Group assignments for the matched entries
        uids: UIDs for the matched entries
        missing_ids: List of original indices that are missing sense vectors
    """
    n_concepts = len(model_reps)
    assert n_concepts == betas.shape[0] == len(uids) == len(group_assignments), (
        f"Mismatch in number of concepts: Betas ({betas.shape[0]}), "
        f"Model Representations ({n_concepts}), UIDs ({len(uids)}), "
        f"Group Assignments ({len(group_assignments)})"
    )
    model_reps_list = []
    sensevec_list = []
    betas_list = []
    group_list = []
    uid_list = []
    missing_ids = []

    for i in range(n_concepts):
        curr_uid = uids[i]
        if curr_uid in sensevec_dict:
            model_reps_list.append(model_reps[i])
            sensevec_list.append(sensevec_dict[curr_uid])
            betas_list.append(betas[i])
            group_list.append(group_assignments[i])
            uid_list.append(curr_uid)
        else:
            if sensevec_missing_ids is not None and curr_uid not in sensevec_missing_ids:
                logger.warning(f"Missing sense vector for UID {curr_uid} at index {i}")
            missing_ids.append(curr_uid)

    assert model_reps_list and sensevec_list and betas_list, (
        "No matching embeddings found for sense vectors. Check the sense vector dictionary."
    )
    matched_betas = np.vstack(betas_list)
    matched_reps = np.vstack(model_reps_list)
    matched_sensevecs = np.vstack(sensevec_list)
    group_assignments = np.array(group_list, dtype=int)
    uids = np.array(uid_list, dtype=int)

    logger.info(
        f"Matched {len(matched_betas)} betas, {len(matched_reps)} model representations, "
        f"and {len(matched_sensevecs)} sense vectors with {len(uids)} UIDs."
    )
    logger.info(f"Missing sense vectors for {len(missing_ids)} UIDs: {missing_ids}")
    return matched_betas, matched_reps, matched_sensevecs, group_assignments, uids, missing_ids
