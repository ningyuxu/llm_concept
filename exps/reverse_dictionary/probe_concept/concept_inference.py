import json
import random
import pickle
import statistics
from pathlib import Path
from typing import List, Dict, Tuple

from omegaconf import OmegaConf, DictConfig

from exps import OUTPUT, logger
from exps.utils.config import merge_config
from exps.utils.log import progress_bar
from exps.utils.parallel import get_rank
from exps.models.huggingface import (
    get_huggingface_generation_config,
    get_huggingface_model,
    get_huggingface_tokenizer,
    generate_text,
)
from ..share.utils import load_dataset, trim_generation, build_support_prompt, build_query_prompt


def embed_concept(cfg: DictConfig) -> None:
    cfg = merge_config(str(Path(__file__).parent), "config.yaml", cfg)
    p = _parsing_parameters(cfg)
    for model_name in p.model_names:
        tokenizer = get_huggingface_tokenizer(model_cfg=cfg[model_name])
        model = get_huggingface_model(
            model_cfg=cfg[model_name],
            model_dtype=cfg.model_dtype,
            gpus=cfg.gpu_groups[get_rank()],
            gpu_memory_threshold=cfg.gpu_memory_threshold,
            training=False,
        )
        for n_demos in p.n_demos:
            for run_id in range(p.n_runs):
                embedding_file = _get_embedding_file(
                    cfg=cfg,
                    model_name=model_name,
                    task=p.task,
                    s_corpus=p.s_corpus,
                    q_corpus=p.q_corpus,
                    baseline=p.baseline,
                    n_demos=n_demos,
                    n_queries=p.n_queries,
                    run_id=run_id,
                )
                if embedding_file.is_file():
                    logger.info(f"Embedding file {embedding_file} already exist")
                else:
                    logger.info(f"Saving embedding file: {embedding_file}")
                    support_dataset = _prepare_support_dataset(
                        cfg=cfg,
                        s_corpus=p.s_corpus,
                        n_demos=n_demos,
                        run_id=run_id,
                        baseline=p.baseline,
                    )
                    query_dataset = _prepare_query_dataset(
                        cfg=cfg,
                        q_corpus=p.q_corpus,
                        n_queries=p.n_queries,
                        baseline=p.baseline,
                    )
                    generation_config = get_huggingface_generation_config(
                        model_cfg=cfg[model_name],
                        max_new_tokens=cfg.max_new_tokens,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                    results = []
                    support_prompt = build_support_prompt(p.task, support_dataset)
                    for query_data in progress_bar(logger, query_dataset):
                        generations = []
                        embeddings = []
                        prompts, desc_tag = build_query_prompt(p.task, support_prompt, query_data)
                        for prompt in prompts:
                            generation, gen_embeddings = generate_text(
                                model=model,
                                tokenizer=tokenizer,
                                prompt_text=[prompt, desc_tag] if desc_tag else [prompt],
                                max_new_tokens=cfg.max_new_tokens,
                                n_context=cfg[model_name].n_context,
                                generation_config=generation_config,
                            )
                            generations.append(generation)
                            embeddings.append(gen_embeddings)
                            # print()
                            # print(prompt, desc_tag, trim_generation(generation))
                            # import sys
                            # sys.exit()
                        results.append(
                            {"query_data": query_data, "generations": generations, "embeddings": embeddings}
                        )
                    with open(embedding_file, mode="wb") as fp:
                        generation_results = {
                            "task": p.task,
                            "support_dataset": support_dataset,
                            "results": results,
                        }
                        pickle.dump(generation_results, fp)
                        logger.info(f"Save generate results to {embedding_file.name}")
        del model


def concept_inference_accuracy(cfg: DictConfig) -> None:
    cfg = merge_config(str(Path(__file__).parent), "config.yaml", cfg)
    p = _parsing_parameters(cfg)
    # - match
    match = cfg.get("match", "synonyms")
    for model_name in p.model_names:
        accuracy_results = []
        tokenizer = get_huggingface_tokenizer(model_cfg=cfg[model_name])
        for n_demos in p.n_demos:
            accuracy = []
            for run_id in range(p.n_runs):
                embedding_file = _get_embedding_file(
                    cfg=cfg,
                    model_name=model_name,
                    task=p.task,
                    s_corpus=p.s_corpus,
                    q_corpus=p.q_corpus,
                    baseline=p.baseline,
                    n_demos=n_demos,
                    n_queries=p.n_queries,
                    run_id=run_id,
                )
                if embedding_file.is_file():
                    with open(embedding_file, mode="rb") as fp:
                        generate_results = pickle.load(fp)
                    correct, total = _exact_match_accuracy(generate_results, tokenizer, match)
                    accuracy.append(correct / total)
                    accuracy_results.append(
                        {
                            "model": model_name,
                            "n_demos": n_demos,
                            "run_id": run_id,
                            "correct": correct,
                            "total": total,
                        }
                    )
                    logger.info(f"# {run_id}: {embedding_file.name}")
                    logger.info(f"exact match accuracy: {correct} / {total} = {correct / total}")
                else:
                    logger.info(f"Embedding file {embedding_file} does not exist")
            if accuracy:
                logger.info(f"# {model_name} {n_demos}")
                logger.info(f"Total concept inference accuracy: {statistics.mean(accuracy)}")
        results_file = _get_result_file(
            cfg=cfg,
            model_name=model_name,
            task=p.task,
            s_corpus=p.s_corpus,
            q_corpus=p.q_corpus,
            n_queries=p.n_queries,
            baseline=p.baseline,
            match=match,
        )
        with open(results_file, mode="w", encoding="utf-8") as fp:
            json.dump(accuracy_results, fp, indent=2, ensure_ascii=False)


def _exact_match_accuracy(generation_results: Dict, tokenizer, match: str = "synonyms") -> Tuple[int, int]:
    correct, total = 0, 0
    eos_token = tokenizer.eos_token if tokenizer.eos_token else ""
    results = generation_results["results"]
    for result in results:
        for generation in result["generations"]:
            generation = trim_generation(generation, eos_token, True)
            if match == "word":
                word = result["query_data"]["word"]
                correct = correct + 1 if generation == word else correct
            elif match == "synonyms":
                word = result["query_data"]["word"]
                synonyms = result["query_data"]["synonyms"]
                correct = correct + 1 if generation in synonyms + [word] else correct
                # if generation not in synonyms + [word]:
                #     print(f"{generation} | {synonyms + [word]}")
            total += 1
    return correct, total


def _parsing_parameters(cfg: DictConfig) -> DictConfig:
    p = OmegaConf.create()
    # - models
    model_names = cfg.get("model", "llama3_8b")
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
    q_corpus = cfg.get("q_corpus", "things")
    assert q_corpus in [
        "things",
        "things_all",
        "things_gpt",
        "things_category",
        "things_plus_category",
        "wordnet",
        "wn_noun",
        "wn_verb",
        "wn_adj",
        "wn_adv",
        "simlex999",
        "mturk771",
    ]
    p.q_corpus = q_corpus

    # - baseline
    baseline = cfg.get("baseline", None)
    assert baseline in ["random", "mismatch", "shuffle-30", "shuffle-60", "shuffle-100", None]
    p.baseline = baseline
    # - demos
    n_demos = cfg.get("n_demos", 0)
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


def _get_embedding_file(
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
    path = OUTPUT / cfg.experiment / "embed_concept" / model
    path.mkdir(parents=True, exist_ok=True)
    file = f"{model.replace('/', '-')}_{task}_{s_corpus}_{q_corpus}_{baseline}_{n_demos}_{n_queries}_{run_id}.pkl"
    return path / file


def _get_support_dataset_file(
    cfg: DictConfig,
    s_corpus: str,
    n_demos: int,
    run_id: int,
    baseline: str = None,
) -> Path:
    path = OUTPUT / cfg.experiment / "embed_concept" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    stem = f"{s_corpus}_{n_demos}_{run_id}"
    file = f"{stem}_{baseline}.json" if baseline else f"{stem}.json"
    return path / file


def _get_result_file(
    cfg: DictConfig,
    model_name: str,
    task: str,
    s_corpus: str,
    q_corpus: str,
    n_queries: int,
    baseline: str = None,
    match: str = "synonyms",
) -> Path:
    model = cfg[model_name].local_dir
    path = OUTPUT / cfg.experiment / "embed_concept" / "results" / model
    path.mkdir(parents=True, exist_ok=True)
    if baseline is not None:
        file = f"{model.replace('/', '-')}_{task}_{s_corpus}_{q_corpus}_{baseline}_{n_queries}_{match}.json"
    else:
        file = f"{model.replace('/', '-')}_{task}_{s_corpus}_{q_corpus}_{n_queries}_{match}.json"
    return path / file


def _load_dataset(cfg: DictConfig, corpus: str, split: str, reload: bool = False) -> List:
    cache_path = OUTPUT / cfg.experiment / "embed_concept" / "cache"
    split_ratio = 0.2
    if corpus in ["things_all", "things_plus_category", "things_category", "simlex999", "mturk771"]:
        split_ratio = 0.0
    word_as_desc = True if cfg.task == "w2w" and split == "query" else False
    dataset = load_dataset(
        corpus="things" if corpus == "things_all" else corpus,
        cache_path=cache_path,
        split=split,
        split_ratio=split_ratio,
        word_as_desc=word_as_desc,
        reload=reload,
    )
    return dataset


def _shuffle_dataset(dataset: List) -> List:
    length = len(dataset)
    if length > 1:
        descs = [d["descriptions"] for d in dataset]
        offset = random.randint(1, length - 1)
        shuffled_dataset = []
        for i, origin_data in enumerate(dataset):
            data = origin_data.copy()
            data["descriptions"] = descs[(i + offset) % length]
            shuffled_dataset.append(data)
    else:
        shuffled_dataset = dataset
    return shuffled_dataset


def _prepare_support_dataset(
    cfg: DictConfig,
    s_corpus: str,
    n_demos: int,
    run_id: int,
    baseline: str = None,
    reload: bool = False,
) -> List:
    cache_file = _get_support_dataset_file(
        cfg=cfg,
        s_corpus=s_corpus,
        n_demos=n_demos,
        run_id=run_id,
        baseline=baseline,
    )
    if reload or not cache_file.is_file():
        all_s_dataset = _load_dataset(cfg=cfg, corpus=s_corpus, split="support", reload=reload)
        if baseline == "random":
            all_s_dataset = _shuffle_dataset(all_s_dataset)
        s_dataset = random.sample(all_s_dataset, n_demos)
        if baseline == "mismatch":
            s_dataset = _shuffle_dataset(s_dataset)
        with open(cache_file, mode="w", encoding="utf-8") as fp:
            json.dump(s_dataset, fp, ensure_ascii=False, indent=2)
    else:
        with open(cache_file, mode="r", encoding="utf-8") as fp:
            s_dataset = json.load(fp)
    return s_dataset


def _partial_shuffle_words(words: List, fraction: float) -> List:
    n = len(words)
    dn = int(fraction * n)
    indices = list(range(n))
    random.shuffle(indices)
    ind_fixed, ind_shuff = indices[dn:], indices[:dn]
    # copy across the fixed values
    result = words[:]
    # shuffle the shuffled values
    for src, dest in zip(ind_shuff, sorted(ind_shuff)):
        result[dest] = words[src]
    return result


def _prepare_query_dataset(
    cfg: DictConfig, q_corpus: str, n_queries: int, baseline: str, reload: bool = False
) -> List:
    all_q_dataset = _load_dataset(cfg=cfg, corpus=q_corpus, split="query", reload=reload)
    n_queries = len(all_q_dataset) if n_queries == 0 else n_queries
    q_dataset = random.sample(all_q_dataset, n_queries)
    if baseline and baseline.startswith("shuffle"):
        fraction = int(baseline.split("-")[1]) / 100
        for data in q_dataset:
            shuffled_descriptions = []
            for desc in data["descriptions"]:
                desc_words = desc.split()
                desc_words = _partial_shuffle_words(desc_words, fraction)
                shuffled_descriptions.append(" ".join(desc_words))
            data["descriptions"] = shuffled_descriptions
    return q_dataset
