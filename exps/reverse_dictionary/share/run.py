import sys

from omegaconf import DictConfig


def main(cfg: DictConfig) -> None:
    command = cfg.get("command", "load_dataset")
    getattr(sys.modules[__name__], command)(cfg)


def load_dataset(cfg: DictConfig) -> None:
    from exps import OUTPUT
    from .utils import load_dataset
    corpus = cfg.get("corpus", "things")
    cache_path = OUTPUT / cfg.experiment / cfg.module / "cache"
    cache_path.mkdir(parents=True, exist_ok=True)
    split = cfg.get("split", "support")
    split_ratio = cfg.get("split_ratio", 0.2)
    word_as_desc = cfg.get("word_as_desc", False)
    reload = cfg.get("reload", False)
    dataset = load_dataset(
        corpus=corpus,
        cache_path=cache_path,
        split=split,
        split_ratio=split_ratio,
        word_as_desc=word_as_desc,
        reload=reload,
    )
    if dataset:
        print(f"Loaded {len(dataset)} {corpus} data as {split} dataset")
        print(f"Sample: {dataset[0]}")
    else:
        print(f"No {corpus} data for {split} dataset")