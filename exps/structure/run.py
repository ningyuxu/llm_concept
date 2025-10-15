import sys
from omegaconf import DictConfig


def run_structure_labs(cfg: DictConfig) -> None:
    lab_name = cfg.get("lab", "labs")
    getattr(sys.modules[__name__], lab_name)(cfg)


def rep_ana(cfg: DictConfig):
    func = cfg.get("func", "categorize")
    if func == "categorize":
        from .categorize import categorize

        categorize(cfg)
    elif func == "ooo":
        from .things_ooo import run_odd_one_out

        run_odd_one_out(cfg)

    elif func == "error_ana":
        from .error_analysis import run_error_analysis

        run_error_analysis(cfg)

    # elif func == "ooo_comp":
    # Run comparison with sensevec using the same set of triplets
    # yielding similar results as using full set of triplets
    #     from .things_ooo import run_comparison_with_sensevec
    #     run_comparison_with_sensevec(cfg)

    elif func.startswith("simlex"):
        from .simlex_999 import run_simlex_999

        run_simlex_999(cfg)
    elif func.startswith("mturk"):
        from .mturk_771 import run_mturk_771

        run_mturk_771(cfg)
    else:
        raise ValueError(f"unknown function: {func}")
