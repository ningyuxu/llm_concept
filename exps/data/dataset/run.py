import sys

from omegaconf import DictConfig


def main(cfg: DictConfig) -> None:
    dataset = cfg.get("dataset", "arc")
    getattr(sys.modules[__name__], dataset)(cfg)


def simlex999(cfg: DictConfig) -> None:
    func = cfg.get("func", "load_simlex999_dataset")
    if func == "load_simlex999_dataset":
        from .simlex999 import load_simlex999_dataset

        dataset = load_simlex999_dataset()
        print(f"Loaded {len(dataset)} simlex999 data")
        print(f"Sample: {dataset[0]}")
    else:
        raise ValueError(f"Unknown func: {func}")


def mturk771(cfg: DictConfig) -> None:
    func = cfg.get("func", "load_mturk771_dataset")
    if func == "load_mturk771_dataset":
        from .mturk771 import load_mturk771_dataset

        dataset = load_mturk771_dataset()
        print(f"Loaded {len(dataset)} mturk771 data")
        print(f"Sample: {dataset[0]}")
    else:
        raise ValueError(f"Unknown func: {func}")


def things(cfg: DictConfig) -> None:
    func = cfg.get("func", "load_things_dataset")
    if func == "load_things_dataset":
        from .things import load_things_dataset

        dataset = load_things_dataset()
        print(f"Loaded {len(dataset)} things data")
        print(f"Sample: {dataset[0]}")
    elif func == "load_things_triplet_dataset":
        from exps import OUTPUT
        from .things import load_things_triplet_dataset

        n_nodes = cfg.get("n_nodes", 1)
        node_id = cfg.get("node_id", 0)
        cache_path = OUTPUT / cfg.experiment / "cache"
        cache_path.mkdir(exist_ok=True, parents=True)
        dataset = load_things_triplet_dataset(n_nodes=n_nodes, node_id=node_id, cache_path=cache_path)
        print(f"Loaded {len(dataset)} things triplet data")
        print(f"Sample: {dataset[0]}")
    elif func == "load_things_nc_1k_dataset":
        from .things import load_things_nc_1k_dataset

        dataset = load_things_nc_1k_dataset()
        print(f"Loaded {len(dataset)} things nc 1k data")
        print(f"- Sample:")
        print(f"{list(dataset.keys())[0]}")
        print(f"{list(dataset.values())[0]}")
    elif func == "load_things_category_dataset":
        from .things import load_things_category_dataset

        dataset = load_things_category_dataset()
        print(f"Loaded {len(dataset)} things category data")
        print(f"Sample: {dataset[0]}")
    elif func == "load_things_plus_category_dataset":
        from .things import load_things_plus_category_dataset

        dataset = load_things_plus_category_dataset()
        print(f"Loaded {len(dataset)} things plus category data")
        print(f"Sample: {dataset[0]}")
    elif func == "load_things_gpt_dataset":
        from .things import load_things_gpt_dataset

        dataset = load_things_gpt_dataset()
        print(f"Loaded {len(dataset)} things gpt data")
        print(f"Sample: {dataset[0]}")
    else:
        raise ValueError(f"Unknown funcs: {func}")


def wordnet(cfg: DictConfig) -> None:
    func = cfg.get("func", "load_wordnet_dataset")
    if func == "load_wordnet_dataset":
        from .wordnet import load_wordnet_dataset

        pos = cfg.get("pos", None)
        concrete_l = cfg.get("concrete_l", 0)
        concrete_r = cfg.get("concrete_r", 5)
        zipf_l = cfg.get("zipf_l", 0)
        zipf_r = cfg.get("zipf_r", 8)
        aoa_l = cfg.get("aoa_l", 0)
        aoa_r = cfg.get("aoa_r", 30)
        reload = cfg.get("reload", False)
        dataset = load_wordnet_dataset(
            pos=pos,
            concreteness_range=(concrete_l, concrete_r),
            zipf_range=(zipf_l, zipf_r),
            age_of_acquisition_range=(aoa_l, aoa_r),
            reload=reload,
        )
        print(f"Loaded {len(dataset)} wordnet data")
        print(f"Sample: {dataset[0]}")
    else:
        raise ValueError(f"Unknown func: {func}")
