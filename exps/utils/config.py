from typing import Dict
from pathlib import Path
from omegaconf import OmegaConf, DictConfig


def init_config(config_path: str = None, config_file: str = None, args: Dict = None) -> DictConfig:
    config = OmegaConf.create()
    if config_path and config_file:
        file = Path(config_path) / config_file
        if file.is_file():
            config.merge_with(OmegaConf.load(str(file)))
    if args is not None:
        config.merge_with(args)
    return config


def merge_config(config_path: str = None, config_file: str = None, cfg: DictConfig = None) -> DictConfig:
    if cfg is None:
        cfg = OmegaConf.create()
    if config_path and config_file:
        file = Path(config_path) / config_file
        if file.is_file():
            cfg.merge_with(OmegaConf.load(str(file)))
    return cfg
