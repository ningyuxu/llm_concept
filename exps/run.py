import sys
from pathlib import Path
import fire
from omegaconf import DictConfig

from exps import run_experiment


def main(experiment: str, config_path: str = None, config_file: str = None, **kwargs) -> None:
    run_experiment(
        project=Path(__file__).parent.parent.stem,
        experiment=experiment,
        config_path=config_path if config_path else str(Path(__file__).parent),
        config_file=config_file if config_file else "config.yaml",
        callback=start,
        **kwargs
    )


def start(cfg: DictConfig) -> None:
    getattr(sys.modules[__name__], cfg.experiment)(cfg)


def data(cfg: DictConfig) -> None:
    module = cfg.get("module", "corpus")
    if module == "corpus":
        from exps.data.corpus.run import main
        main(cfg)
    elif module == "dataset":
        from exps.data.dataset.run import main
        main(cfg)
    else:
        raise ValueError(f"Unknown module: {module}")


def reverse_dictionary(cfg: DictConfig) -> None:
    module = cfg.get("module", "share")
    if module == "share":
        from exps.reverse_dictionary.share.run import main
        main(cfg)
    elif module == "probe_concept":
        from exps.reverse_dictionary.probe_concept.run import main
        main(cfg)
    elif module == "recover_knowledge":
        from exps.reverse_dictionary.recover_knowledge.run import main
        main(cfg)
    else:
        raise ValueError(f"Unknown module: {module}")


def converge(cfg: DictConfig) -> None:
    from exps.converge.run import run_converge_labs
    run_converge_labs(cfg)


def structure(cfg: DictConfig) -> None:
    from exps.structure.run import run_structure_labs
    run_structure_labs(cfg)


def sem_proj(cfg: DictConfig) -> None:
    from .sem_proj.run import run_sem_proj_labs
    run_sem_proj_labs(cfg)


def encoding(cfg: DictConfig) -> None:
    from exps.encoding.run import run_encoding_labs
    run_encoding_labs(cfg)

    
def commqa(cfg: DictConfig) -> None:
    from exps.commqa.run import main
    main(cfg)


if __name__ == "__main__":
    fire.Fire(main)
