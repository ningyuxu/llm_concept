import sys

from omegaconf import DictConfig


def run_encoding_labs(cfg: DictConfig) -> None:
    lab_name = cfg.get("lab", "labs")
    getattr(sys.modules[__name__], lab_name)(cfg)


def encoding(cfg: DictConfig):
    from .encoding import encoding

    func = cfg.get("func", "things")
    if func == "things":
        encoding(cfg)
    else:
        raise ValueError(f"unknown function {func}")


def calc_nc(cfg: DictConfig):
    from .calc_nc import calc_nc

    func = cfg.get("func", "things")
    if func == "things":
        calc_nc(cfg)
    else:
        raise ValueError(f"unknown function {func}")


def analyze(cfg: DictConfig):
    from .analysis import corr_ana

    func = cfg.get("func", "things")
    if func == "things":
        corr_ana(cfg)
    else:
        raise ValueError(f"unknown function {func}")


def sim_reg(cfg: DictConfig):
    from .sim_regress import sim_reg

    func = cfg.get("func", "things")
    if func == "things":
        sim_reg(cfg)
    else:
        raise ValueError(f"unknown function {func}")


def varpart(cfg: DictConfig):
    func = cfg.get("func", "things")
    if func == "things":
        from .varpart import run_var_part

        run_var_part(cfg)

    elif "comp" in func:
        from .varpart_comp import run_var_part_comp

        run_var_part_comp(cfg)

    else:
        raise ValueError(f"unknown function {func}")


def var_ana(cfg: DictConfig):
    from .var_analysis import run_var_ana

    func = cfg.get("func", "things")
    if func == "things":
        run_var_ana(cfg)
    else:
        raise ValueError(f"unknown function {func}")
