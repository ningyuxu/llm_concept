import sys
from omegaconf import DictConfig


def run_sem_proj_labs(cfg: DictConfig) -> None:
    lab_name = cfg.get("lab", "labs")
    getattr(sys.modules[__name__], lab_name)(cfg)


def hvm(cfg: DictConfig) -> None:
    func = cfg.get("func", "llm")
    if func == "llm":
        from .human_vs_llm import hvm

        hvm(cfg)
    elif func in ["wv", "word_vectors", "glove", "fasttext", "sensevec", "w2v", "word2vec", "bert"]:
        from .human_vs_llm import run_wv_hvm

        run_wv_hvm(cfg)
    else:
        raise ValueError(f"Function {func} not supported")


def calc_nc(cfg: DictConfig) -> None:
    func = cfg.get("func", "nc")
    if func == "nc":
        from .calc_nc import calc_nc

        calc_nc(cfg)
