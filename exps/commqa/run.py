import sys

from omegaconf import DictConfig


def main(cfg: DictConfig) -> None:
    command = cfg.get("command", "calc_probability")
    getattr(sys.modules[__name__], command)(cfg)


def calc_probability(cfg: DictConfig) -> None:
    from .commqa import calc_commqa_probability
    calc_commqa_probability(cfg)


def eval_accuracy(cfg: DictConfig) -> None:
    from .commqa import eval_commqa_accuracy
    eval_commqa_accuracy(cfg)
