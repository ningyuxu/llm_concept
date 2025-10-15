from pathlib import Path
from typing import List

import torch
from transformers import AutoConfig, PretrainedConfig, GenerationConfig
from transformers import AutoTokenizer, PreTrainedTokenizer
from transformers import AutoImageProcessor
from transformers.image_processing_utils import BaseImageProcessor
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM, PreTrainedModel
from accelerate import init_empty_weights, infer_auto_device_map


def load_config(
    local_dir: str,
    revision: str = None,
    trust_remote_code: bool = False,
    **kwargs,
) -> PretrainedConfig:
    assert Path(local_dir).exists(), f"{local_dir} does not exist"
    model_config = AutoConfig.from_pretrained(
        pretrained_model_name_or_path=local_dir,
        revision=revision,
        trust_remote_code=trust_remote_code,
        **kwargs,
    )
    return model_config


def load_generation_config(
    local_dir: str,
    source: str,
    model_config: PretrainedConfig = None,
    revision: str = None,
    trust_remote_code: bool = False,
    **kwargs,
) -> GenerationConfig:
    """Source can be `from_pretrained` or `from_model_config`"""
    if source == "from_model_config":
        generation_config = GenerationConfig.from_model_config(model_config=model_config)
        generation_config.update(**kwargs)
    elif source == "from_pretrained":
        assert Path(local_dir).exists(), f"{local_dir} does not exist"
        generation_config = GenerationConfig.from_pretrained(
            pretrained_model_name=local_dir,
            revision=revision,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )
    else:
        raise ValueError(f"Unrecognized Generation Config source: {source}")
    return generation_config


def load_tokenizer(
    local_dir: str, revision: str = None, trust_remote_code: bool = False, **kwargs
) -> PreTrainedTokenizer:
    add_bos_token = kwargs.pop("add_bos_token", False)
    add_eos_token = kwargs.pop("add_eos_token", False)
    assert Path(local_dir).exists(), f"{local_dir} does not exist"
    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=local_dir,
        revision=revision,
        trust_remote_code=trust_remote_code,
        **kwargs,
    )
    if add_bos_token:
        assert tokenizer.bos_token is not None
        tokenizer.add_bos_token = True
    else:
        tokenizer.add_bos_token = False
    if add_eos_token:
        assert tokenizer.eos_token is not None
        tokenizer.add_eos_token = True
    else:
        tokenizer.add_eos_token = False
    return tokenizer


def load_image_processor(
    local_dir: str, revision: str = None, trust_remote_code: bool = False, **kwargs
) -> BaseImageProcessor:
    assert Path(local_dir).exists(), f"{local_dir} does not exist"
    image_processor = AutoImageProcessor.from_pretrained(
        pretrained_model_name_or_path=local_dir,
        revision=revision,
        trust_remote_code=trust_remote_code,
        **kwargs,
    )
    return image_processor


def load_model(
    local_dir: str,
    model_type: str = None,
    model_dtype: str = None,
    revision: str = None,
    trust_remote_code: bool = False,
    config: PretrainedConfig = None,
    gpus: List = None,
    gpu_memory_threshold: int = 16796,
    **kwargs,
) -> PreTrainedModel:
    assert Path(local_dir).exists(), f"{local_dir} does not exist"
    TORCH_DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    AUTO_MODEL = {
        "hf_text_causal": AutoModelForCausalLM,
        "hf_text_masked": AutoModelForMaskedLM,
        "hf_visual_image": AutoModel,
        "hf_visual_video": AutoModel,
    }
    torch_dtype = TORCH_DTYPE.get(model_dtype, torch.float16)
    AutoModelClass = AUTO_MODEL.get(model_type, AutoModel)
    with init_empty_weights():
        model = AutoModelClass.from_config(config=config)
    if gpus:
        max_memory = {d: f"{gpu_memory_threshold}MiB" for d in range(len(gpus))}
        no_split_modules = model._no_split_modules  # noqa
        model.tie_weights()
        device_map = infer_auto_device_map(
            model,
            max_memory=max_memory,
            dtype=torch_dtype,
            no_split_module_classes=no_split_modules,
        )
        model = AutoModelClass.from_pretrained(
            pretrained_model_name_or_path=local_dir,
            device_map=device_map,
            revision=revision,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )
    else:
        model = AutoModelClass.from_pretrained(
            pretrained_model_name_or_path=local_dir,
            revision=revision,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )
        model.to(torch.device("cpu"))
    return model
