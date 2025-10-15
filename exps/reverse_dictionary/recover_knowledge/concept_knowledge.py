import pickle
from pathlib import Path
from typing import List

from omegaconf import OmegaConf, DictConfig

from exps import OUTPUT, logger
from exps.utils.config import init_config, merge_config
from exps.utils.log import progress_bar
from exps.utils.parallel import get_rank
from exps.data import wordnet_dataset_to_concepts
from exps.data.corpus.semproj import semproj_features, semproj_categories
from exps.models.huggingface import (
    get_huggingface_generation_config,
    get_huggingface_model,
    get_huggingface_tokenizer,
    generate_text
)
from ..share.utils import build_support_prompt, build_query_prompt


def project_semantic(cfg: DictConfig) -> None:
    cfg = merge_config(str(Path(__file__).parent), "config.yaml", cfg)
    p = _parsing_parameters(cfg)
    for model_name in p.model_names:
        tokenizer = get_huggingface_tokenizer(model_cfg=cfg[model_name])
        model = get_huggingface_model(
            model_cfg=cfg[model_name],
            model_dtype=cfg.model_dtype,
            gpus=cfg.gpu_groups[get_rank()],
            gpu_memory_threshold=cfg.gpu_memory_threshold,
            training=False
        )
        embedding_file = _get_embedding_file(
            cfg=cfg,
            model_name=model_name,
            task=p.task,
            label=p.label,
        )
        if embedding_file.is_file():
            logger.info(f"Embedding file {embedding_file} already exist")
        else:
            logger.info(f"Saving embedding file: {embedding_file}")
            dataset = _prepare_dataset(p.label)
            all_results = []
            for data in progress_bar(logger, dataset):
                feature = data["feature"]
                category = data["category"]
                support_dataset = data["support_dataset"]
                query_dataset = data["query_dataset"]
                one_pair_result = []
                for query_data in query_dataset:
                    generation_config = get_huggingface_generation_config(
                        model_cfg=cfg[model_name],
                        max_new_tokens=cfg.max_new_tokens,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                    s_prompt = build_support_prompt(p.task, support_dataset)
                    prompts, desc_tag = build_query_prompt(p.task, s_prompt, query_data)
                    generations = []
                    embeddings = []
                    for prompt in prompts:
                        generation, gen_embeddings = generate_text(
                            model=model,
                            tokenizer=tokenizer,
                            prompt_text=[prompt, desc_tag],
                            max_new_tokens=cfg.max_new_tokens,
                            n_context=cfg[model_name].n_context,
                            generation_config=generation_config
                        )
                        generations.append(generation)
                        embeddings.append(gen_embeddings)
                    one_pair_result.append({
                        "query_data": query_data,
                        "generations": generations,
                        "embeddings": embeddings
                    })
                all_results.append({
                    "feature": feature,
                    "category": category,
                    "support_dataset": support_dataset,
                    "result": one_pair_result
                })
            with open(embedding_file, mode="wb") as fp:
                pickle.dump(all_results, fp)
                logger.info(f"Save generate results to {embedding_file.name}")
        del model


def _parsing_parameters(cfg: DictConfig) -> DictConfig:
    p = OmegaConf.create()
    # - models
    model_names = cfg.get("model", "llama3_8b")
    if isinstance(model_names, str):
        model_names = [model_names]
    p.model_names = model_names
    # - task
    task = cfg.get("task", "d2w")
    assert task in ["d2w"]
    p.task = task
    # - label
    label = cfg.get("label", "digital")
    p.label = label
    return p


def _get_embedding_file(
        cfg: DictConfig,
        model_name: str,
        task: str,
        label: str,
) -> Path:
    model = cfg[model_name].local_dir
    path = OUTPUT / cfg.experiment / "project_semantic" / model
    path.mkdir(parents=True, exist_ok=True)
    file = f"{model.replace('/', '-')}_{task}_{label}.pkl"
    return path / file


def _prepare_dataset(label: str) -> List:
    cfg = init_config(str(Path(__file__).parent), "projection.yaml")
    features = [f["dimension"] for f in semproj_features()]
    category_lookup_table = semproj_categories()
    categories = list(category_lookup_table.keys())
    # determine template
    if label == "digital":
        d_template = cfg.digital_desc_template
        labels = cfg.digital_labels
    elif label == "language":
        d_template = cfg.language_desc_template
        labels = cfg.language_labels
    else:
        raise ValueError(f"Unknown label {label}")
    # prepare dataset
    dataset = []
    for feature in features:
        low_rating_words = ', '.join(cfg.get(feature).low_rating_words)
        high_rating_words = ', '.join(cfg.get(feature).high_rating_words)
        for category in categories:
            if cfg.get(f"{category}_{feature}", None) is None:
                continue
            # prepare support dataset
            support_dataset = []
            for i, d in enumerate(cfg.get(f"{category}_{feature}").demos):
                description = d_template.replace("$category", d)
                # f = feature if feature != "gender" else "gendered perception"
                description = description.replace("$feature", feature)
                description = description.replace("$low_rating_words", low_rating_words)
                description = description.replace("$high_rating_words", high_rating_words)
                support_dataset.append({
                    "word": labels[i],
                    "descriptions": [description],
                    "lemmas": [labels[i]]
                })
            support_dataset = wordnet_dataset_to_concepts(support_dataset)
            # prepare query dataset
            query_dataset = []
            for item in category_lookup_table.get(category):
                description = d_template.replace("$category", item)
                # f = feature if feature != "gender" else "gendered perception"
                description = description.replace("$feature", feature)
                description = description.replace("$low_rating_words", low_rating_words)
                description = description.replace("$high_rating_words", high_rating_words)
                query_data = wordnet_dataset_to_concepts(
                    [{"word": item, "descriptions": [description], "lemmas": [item]}]
                )[0]
                query_dataset.append(query_data)
            # prepare final dataset
            dataset.append({
                "feature": feature,
                "category": category,
                "support_dataset": support_dataset,
                "query_dataset": query_dataset,
            })
    return dataset


