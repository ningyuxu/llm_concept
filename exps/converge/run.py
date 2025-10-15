import sys
from omegaconf import OmegaConf, DictConfig


def run_converge_labs(cfg: DictConfig) -> None:
    lab_name = cfg.get("lab", "labs")
    getattr(sys.modules[__name__], lab_name)(cfg)


def align(cfg: DictConfig):
    func = cfg.get("func", "demos_rsa")
    if func == "models":
        from .alignment_models import run_alignment
        run_alignment(cfg)
    elif func == "demos_rsa":
        from .alignment_demos import run_alignment_demos
        run_alignment_demos(cfg)
    elif func == "demos_ps":
        from .ps import run_alignment_ps
        run_alignment_ps(cfg)
    else:
        raise ValueError(f"Unknown alignment function: {func}")
