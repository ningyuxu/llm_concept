import sys

from omegaconf import DictConfig


def main(cfg: DictConfig) -> None:
    command = cfg.get("command", "project_semantic")
    getattr(sys.modules[__name__], command)(cfg)


def project_semantic(cfg: DictConfig) -> None:
    from .concept_knowledge import project_semantic
    project_semantic(cfg)
