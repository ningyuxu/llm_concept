import json
import pickle
from pathlib import Path
from typing import List, Dict

from omegaconf import DictConfig, OmegaConf
import numpy as np

from exps import logger, OUTPUT
from exps.utils.log import progress_bar
from exps.utils.parallel import get_rank
from exps.utils.config import merge_config
from exps.data.corpus.arc import arc_corpus
from exps.data.corpus.hellaswag import hellaswag_corpus
from exps.data.corpus.piqa import piqa_corpus
from exps.data.corpus.openbookqa import openbookqa_corpus
from exps.data.corpus.boolq import boolq_corpus
from exps.data.corpus.csqa import csqa_corpus
from exps.data.corpus.winogrande import winogrande_corpus
from exps.models.huggingface import (
    get_huggingface_model,
    get_huggingface_tokenizer,
    answer_probability_for_commqa,
)


def calc_commqa_probability(cfg: DictConfig) -> None:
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
        for corpus in p.corpus:
            qa_dataset = prepare_dataset(cfg, corpus)
            prob_file = get_probability_file(
                cfg=cfg,
                model_name=model_name,
                corpus=corpus,
            )
            if not prob_file.is_file():
                results = []
                for qa_data in progress_bar(
                    logger=logger,
                    iterator=qa_dataset,
                    desc=f"# {model_name} for {corpus}",
                ):
                    qa_template = get_query_template(cfg, corpus)
                    prompt = build_query_prompt(qa_data, qa_template)
                    choice_probs = []
                    for choice in qa_data["choices"]:
                        # choice_words = [f"{w}" for w in choice.split()]
                        _, prob = answer_probability_for_commqa(
                            model=model,
                            tokenizer=tokenizer,
                            prompt_text=prompt,
                            answer_text=choice,
                        )
                        choice_probs.append(
                            {"choice": choice, "probability": prob}
                        )
                    results.append(
                        {
                            "corpus": corpus,
                            "qa_data": qa_data,
                            "choice_probs": choice_probs,
                        }
                    )
                with open(prob_file, mode="wb") as fp:
                    pickle.dump(results, fp)
                    logger.info(
                        f"Save {model_name} for {corpus} results to {prob_file.name}"
                    )
                del results
            else:
                logger.info(
                    f"File {prob_file.name} for {model_name} {corpus} demos already exist"
                )
        del model


def eval_commqa_accuracy(cfg: DictConfig) -> None:
    cfg = merge_config(str(Path(__file__).parent), "config.yaml", cfg)
    p = _parsing_parameters(cfg)
    prob_results = []
    for model_name in p.model_names:
        for corpus in p.corpus:
            correct, total = 0, 0
            prob_file = get_probability_file(
                cfg=cfg,
                model_name=model_name,
                corpus=corpus,
            )
            if prob_file.is_file():
                with open(prob_file, mode="rb") as fp:
                    results = pickle.load(fp)
                    for result in results:
                        choice_probs = result["choice_probs"]
                        probability = [
                            np.sum([np.sum(w_p) for w_p in d["probability"]])
                            for d in choice_probs
                        ]
                        answer_index = result["qa_data"]["answer_index"]
                        predict_index = probability.index(max(probability))
                        if answer_index == predict_index:
                            correct += 1
                        total += 1
                prob_results.append(
                    {
                        "model_name": model_name,
                        "corpus": corpus,
                        "correct": correct,
                        "total": total,
                    }
                )
                logger.info(f"# {model_name} | {corpus}")
                logger.info(f"- accuracy: {correct} / {total} = {correct / total}")
            else:
                raise FileNotFoundError(f"File {prob_file} not found")
    result_file = get_result_file(cfg)
    with open(result_file, mode="w", encoding="utf-8") as fp:
        json.dump(prob_results, fp, indent=2)


def _parsing_parameters(cfg: DictConfig) -> DictConfig:
    p = OmegaConf.create()
    # - models
    model_names = cfg.get("model", "llama3_8b")
    if isinstance(model_names, str):
        model_names = [model_names]
    p.model_names = model_names
    # - corpus
    corpus = cfg.get("corpus", "arce")
    if isinstance(corpus, str):
        corpus = [corpus]
    p.corpus = corpus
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


def prepare_dataset(cfg: DictConfig, corpus: str) -> List:
    if corpus == "arce":
        dataset = arc_corpus("easy", "test")
    elif corpus == "arcc":
        dataset = arc_corpus("challenge", "test")
    elif corpus == "boolq":
        dataset = boolq_corpus("dev")
    elif corpus == "csqa":
        dataset = csqa_corpus("dev")
    elif corpus == "hellaswag":
        dataset = hellaswag_corpus("dev")
    elif corpus == "openbookqa":
        dataset = openbookqa_corpus("test")
    elif corpus == "piqa":
        dataset = piqa_corpus("dev")
    elif corpus == "winogrande":
        dataset = winogrande_corpus("dev")
    else:
        raise ValueError(f"Unrecognized corpus {corpus}")
    return dataset


def get_result_file(cfg: DictConfig) -> Path:
    path = OUTPUT / cfg.experiment / "results"
    path.mkdir(parents=True, exist_ok=True)
    file = "results.json"
    return path / file


def get_probability_file(
    cfg: DictConfig,
    model_name: str,
    corpus: str,
) -> Path:
    model = cfg[model_name].local_dir
    path = OUTPUT / cfg.experiment / "probability" / model
    path.mkdir(parents=True, exist_ok=True)
    file = f"{model.replace('/', '-')}_{corpus}.pkl"
    return path / file


def get_query_template(cfg: DictConfig, corpus: str = None) -> str:
    if corpus in ["arce", "arcc"]:
        template = cfg.arc_q_template
    elif corpus == "hellaswag":
        template = cfg.hellaswag_q_template
    elif corpus == "piqa":
        template = cfg.piqa_q_template
    elif corpus == "openbookqa":
        template = cfg.obqa_q_template
    elif corpus == "boolq":
        template = cfg.boolq_q_template
    elif corpus == "csqa":
        template = cfg.csqa_q_template
    elif corpus == "winogrande":
        template = cfg.winogrande_q_template
    else:
        raise ValueError(f"Corpus {corpus} not supported")
    return template


def build_query_prompt(data: Dict, template: str) -> str:
    context = data["context"]
    question = data["question"]
    choices = data["choices"]
    answer_index = data["answer_index"]
    answer = choices[answer_index]
    result = template.replace("$context", context)
    result = result.replace("$question", question)
    result = result.replace("$answer", answer)
    return result
