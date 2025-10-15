import sys

from omegaconf import DictConfig


def main(cfg: DictConfig) -> None:
    command = cfg.get("command", "embed_concept")
    getattr(sys.modules[__name__], command)(cfg)


def embed_concept(cfg: DictConfig) -> None:
    from .concept_inference import embed_concept

    embed_concept(cfg)


def concept_inference_accuracy(cfg: DictConfig) -> None:
    from .concept_inference import concept_inference_accuracy

    concept_inference_accuracy(cfg)


def examine_relation(cfg: DictConfig) -> None:
    from .concept_relations import examine_relation

    examine_relation(cfg)


def varctx_inference_accuracy(cfg: DictConfig) -> None:
    from .concept_relations import varctx_inference_accuracy

    varctx_inference_accuracy(cfg)
