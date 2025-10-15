from typing import Tuple, List

from omegaconf import OmegaConf, DictConfig
import torch
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedTokenizer, PreTrainedModel, GenerationConfig
from transformers.image_processing_utils import BaseImageProcessor

from exps import MODEL
from exps.utils.parallel import device
from exps.utils.huggingface import load_config
from exps.utils.huggingface import load_generation_config
from exps.utils.huggingface import load_tokenizer
from exps.utils.huggingface import load_image_processor
from exps.utils.huggingface import load_model


def get_huggingface_config(model_cfg: DictConfig) -> PretrainedConfig:
    local_dir = MODEL / model_cfg.local_dir
    revision = model_cfg.get("revision", None)
    trust_remote_code = model_cfg.get("trust_remote_code", False)
    additional_config_params = {
        "output_hidden_states": True,
        "return_dict": True,
        **OmegaConf.to_container(model_cfg.get("config", OmegaConf.create())),
    }
    config = load_config(
        local_dir=local_dir,
        revision=revision,
        trust_remote_code=trust_remote_code,
        **additional_config_params,
    )
    return config


def get_huggingface_generation_config(
        model_cfg: DictConfig,
        max_new_tokens: int,
        source: str = "from_model_config",
        **kwargs
) -> GenerationConfig:
    local_dir = MODEL / model_cfg.local_dir
    revision = model_cfg.get("revision", None)
    trust_remote_code = model_cfg.get("trust_remote_code", False)
    config = get_huggingface_config(model_cfg)
    additional_config_params = {
        "output_hidden_states": True,
        "output_scores": True,
        "return_dict_in_generate": True,
        "max_new_tokens": max_new_tokens,
        **OmegaConf.to_container(model_cfg.get("generation_config", OmegaConf.create()))
    }
    generation_config = load_generation_config(
        local_dir=local_dir,
        source=source,
        model_config=config,
        revision=revision,
        trust_remote_code=trust_remote_code,
        **additional_config_params,
        **kwargs
    )
    return generation_config


def get_huggingface_tokenizer(model_cfg: DictConfig) -> PreTrainedTokenizer:
    local_dir = MODEL / model_cfg.local_dir
    revision = model_cfg.get("revision", None)
    trust_remote_code = model_cfg.get("trust_remote_code", False)
    additional_config_params = OmegaConf.to_container(model_cfg.get("tokenizer", OmegaConf.create()))
    tokenizer = load_tokenizer(
        local_dir=local_dir,
        revision=revision,
        trust_remote_code=trust_remote_code,
        **additional_config_params,
    )
    return tokenizer


def get_huggingface_image_processor(model_cfg: DictConfig) -> BaseImageProcessor:
    local_dir = MODEL / model_cfg.local_dir
    revision = model_cfg.get("revision", None)
    trust_remote_code = model_cfg.get("trust_remote_code", False)
    additional_config_params = OmegaConf.to_container(model_cfg.get("processor", OmegaConf.create()))
    image_processor = load_image_processor(
        local_dir=local_dir,
        revision=revision,
        trust_remote_code=trust_remote_code,
        **additional_config_params,
    )
    return image_processor


def get_huggingface_model(
        model_cfg: DictConfig,
        model_dtype: str,
        gpus: List,
        gpu_memory_threshold: int,
        training: bool = False
) -> PreTrainedModel:
    local_dir = MODEL / model_cfg.local_dir
    model_type = model_cfg.get("type", "default")
    revision = model_cfg.get("revision", None)
    trust_remote_code = model_cfg.get("trust_remote_code", False)
    additional_config_params = OmegaConf.to_container(model_cfg.get("model", OmegaConf.create()))
    config = get_huggingface_config(model_cfg)
    model = load_model(
        local_dir=local_dir,
        model_type=model_type,
        model_dtype=model_dtype,
        revision=revision,
        trust_remote_code=trust_remote_code,
        config=config,
        gpus=gpus,
        gpu_memory_threshold=gpu_memory_threshold,
        **additional_config_params,
    )
    model.train(mode=training)
    return model


def generate_text(
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        prompt_text: List,
        max_new_tokens: int,
        n_context: int,
        generation_config: GenerationConfig
) -> Tuple[str, List]:
    positions = []
    prompt = ''
    for text in prompt_text:
        prompt += f" {text}" if prompt else text
        tokenize_result = tokenizer(prompt, return_tensors="pt")
        token_length = tokenize_result["input_ids"].size(1)
        positions.append(token_length)

    if positions[-1] + max_new_tokens >= n_context:
        gen_tokens = None
        gen_embeddings = []
    else:
        tokenize_result = tokenizer(prompt, return_tensors="pt").to(device())
        with torch.no_grad():
            output = model.generate(**tokenize_result, generation_config=generation_config)
            gen_token_ids = output.sequences[0, positions[-1]:]
            gen_token_ids = gen_token_ids.cpu().detach().numpy()
            gen_tokens = tokenizer.decode(gen_token_ids)
            embeddings = output.hidden_states[0][-1][0].detach().cpu().numpy()
            gen_embeddings = []
            for position in positions:
                gen_embeddings.append(embeddings[position - 1])
    return gen_tokens, gen_embeddings


def answer_probability_for_commqa(
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        prompt_text: str,
        answer_text: str,
) -> List:
    # Concatenate prompt and answer
    full_input = prompt_text + f" {answer_text}"
    # Tokenize full input and also separately the prompt
    full_tokens = tokenizer(full_input, return_tensors="pt").to(device())
    prompt_tokens = tokenizer(prompt_text, return_tensors="pt").to(device())
    # Get model outputs
    with torch.no_grad():
        outputs = model(**full_tokens)
        logits = outputs.logits  # shape: (1, seq_len, vocab_size)
    # Shift logits and labels for causal language modeling
    shift_logits = logits[:, :-1, :]
    shift_labels = full_tokens["input_ids"][:, 1:]
    # Identify the token positions corresponding to the answer
    answer_start = prompt_tokens["input_ids"].shape[1]
    answer_end = full_tokens["input_ids"].shape[1]
    answer_token_range = slice(answer_start - 1, answer_end - 1)
    # Extract logits and labels for the answer portion only
    answer_logits = shift_logits[:, answer_token_range, :]  # (1, answer_len, vocab_size)
    answer_labels = shift_labels[:, answer_token_range]     # (1, answer_len)
    # Compute log-probabilities
    log_probs = F.log_softmax(answer_logits, dim=-1)
    # Gather the log-probabilities of the correct tokens
    token_log_probs = torch.gather(log_probs, 2, answer_labels.unsqueeze(-1)).squeeze(-1)
    # Convert token ids to strings
    tokens = tokenizer.convert_ids_to_tokens(answer_labels.squeeze(0))
    return tokens, token_log_probs.squeeze(0).tolist()
