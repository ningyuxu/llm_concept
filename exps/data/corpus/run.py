import sys

from omegaconf import DictConfig


def main(cfg: DictConfig) -> None:
    corpus = cfg.get("corpus", "arc")
    getattr(sys.modules[__name__], corpus)(cfg)


def simlex999(cfg: DictConfig) -> None:
    from .simlex999 import simlex999_corpus

    corpus = simlex999_corpus()
    print(f"Loaded {len(corpus)} simlex999 data")
    print(f"Sample: {corpus[0]}")


def mturk771(cfg: DictConfig) -> None:
    from .mturk771 import mturk771_corpus

    corpus = mturk771_corpus()
    print(f"Loaded {len(corpus)} mturk771 data")
    print(f"Sample: {corpus[0]}")


def semproj(cfg: DictConfig) -> None:
    func = cfg.get("func", "semproj_features")
    if func == "semproj_features":
        from .semproj import semproj_features

        features = semproj_features()
        print(f"Loaded {len(features)} semproj features")
        print(f"Sample: {features[0]}")
    elif func == "semproj_categories":
        from .semproj import semproj_categories

        categories = semproj_categories()
        print(f"Loaded {len(categories)} semproj categories")
        print("- Sample:")
        print(f"{list(categories.keys())[0]}")
        print(f"{list(categories.values())[0]}")
    else:
        raise ValueError(f"Unknown func {func}")


def aoa(cfg: DictConfig) -> None:
    func = cfg.get("func", "aoa_corpus")
    if func == "aoa_corpus":
        from .aoa import aoa_corpus

        corpus = aoa_corpus()
        print(f"Loaded {len(corpus)} aoa data")
        print(f"Sample: {corpus[0]}")
    elif func == "aoa_lookup_table":
        from .aoa import aoa_lookup_table

        reload = cfg.get("reload", False)
        table = aoa_lookup_table(reload)
        print(f"Loaded {len(table)} aoa lookup table entries")
        print("- Sample:")
        print(f"{list(table.keys())[100]}")
        print(f"{list(table.values())[100]}")
    else:
        raise ValueError(f"Unknown func {func}")


def concreteness(cfg: DictConfig) -> None:
    func = cfg.get("func", "concrete_corpus")
    if func == "concreteness_corpus":
        from .concreteness import concreteness_corpus

        corpus = concreteness_corpus()
        print(f"Loaded {len(corpus)} concreteness data")
        print(f"Sample: {corpus[0]}")
    elif func == "concreteness_lookup_table":
        from .concreteness import concreteness_lookup_table

        reload = cfg.get("reload", False)
        table = concreteness_lookup_table(reload)
        print(f"Loaded {len(table)} concreteness lookup table entries")
        print("- Sample:")
        print(f"{list(table.keys())[100]}")
        print(f"{list(table.values())[100]}")
    else:
        raise ValueError(f"Unknown func {func}")


def wordnet(cfg: DictConfig) -> None:
    func = cfg.get("func", "wordnet_corpus")
    if func == "wordnet_corpus":
        from .wordnet import wordnet_corpus

        reload = cfg.get("reload", False)
        corpus = wordnet_corpus(reload)
        print(f"Loaded {len(corpus)} wordnet data")
        print(f"Sample: {corpus[0]}")
    elif func == "wordnet_corpus_by_word":
        from .wordnet import wordnet_corpus_by_word, pos_unify_to_wordnet

        word = cfg.get("word", "dog")
        pos = cfg.get("pos", "NOUN")
        corpus = wordnet_corpus_by_word(word, pos_unify_to_wordnet(pos))
        if corpus:
            print(f"Loaded {len(corpus)} wordnet data for {word} {pos}")
            print(f"Sample: {corpus[0]}")
        else:
            print(f"No data for {word} {pos}")
    elif func == "wordnet_synset_by_word":
        from .wordnet import wordnet_synset_by_word, pos_unify_to_wordnet

        word = cfg.get("word", "dog")
        pos = cfg.get("pos", "NOUN")
        synset = wordnet_synset_by_word(word, pos_unify_to_wordnet(pos))
        if synset:
            print(f"Synset for {word} {pos}: {synset}")
        else:
            print(f"No data for {word} {pos}")
    elif func == "wordnet_corpus_by_tree":
        from .wordnet import wordnet_corpus_by_tree, wordnet_synset_by_word, pos_unify_to_wordnet

        root = cfg.get("root", "dog")
        pos = cfg.get("pos", "NOUN")
        depth = cfg.get("depth", 1)
        synset = wordnet_synset_by_word(root, pos_unify_to_wordnet(pos))
        corpus = wordnet_corpus_by_tree(synset["synset"], depth)
        print(f"Loaded {len(corpus)} wordnet data for {root} {depth}")
        print(f"Sample: {corpus[0]}")
    elif func == "wordnet_corpus_augmented":
        from .wordnet import wordnet_corpus_augmented

        reload = cfg.get("reload", False)
        corpus = wordnet_corpus_augmented(reload)
        print(f"Loaded {len(corpus)} wordnet augmented data")
        print(f"Sample: {corpus[0]}")
    else:
        raise ValueError(f"Unknown func {func}")


def things(cfg: DictConfig) -> None:
    func = cfg.get("func", "things_corpus")
    if func == "things_corpus":
        from .things import things_corpus

        corpus = things_corpus()
        print(f"Loaded {len(corpus)} things data")
        print(f"Sample: {corpus[0]}")
    elif func == "things_triplet_corpus":
        from .things import things_triplet_corpus

        size = cfg.get("size", "1k")
        corpus = things_triplet_corpus(size)
        print(f"Loaded {len(corpus)} things triplet data")
        print(f"Sample: {corpus[0]}")
    elif func == "things_gpt_descriptions":
        from .things import things_gpt_descriptions

        corpus = things_gpt_descriptions()
        print(f"Loaded {len(corpus)} things gpt descriptons data")
        print(f"Sample: {corpus[0]}")
    elif func == "things_category_members":
        from .things import things_category_members

        sort = cfg.get("sort", True)
        corpus = things_category_members(sort)
        print(f"Loaded {len(corpus)} things category data")
        print("- Sample:")
        print(f"{list(corpus.keys())[0]}")
        print(f"{list(corpus.values())[0]}")
    elif func == "things_categories":
        from .things import things_category_gpt_descriptions

        categories = things_category_gpt_descriptions()
        print(f"Loaded {len(categories)} things categories")
        for category in categories:
            print(f"{category}")
    elif func == "things_plus_categories":
        from .things import things_plus_categories

        corpus = things_plus_categories()
        print(f"Loaded {len(corpus)} things plus categories data")
        print(f"Categories: {corpus}")
    else:
        raise ValueError(f"Unknown func {func}")


def arc(cfg: DictConfig) -> None:
    from .arc import arc_corpus

    difficulty = cfg.get("difficulty", "easy")
    split = cfg.get("split", "train")
    corpus = arc_corpus(difficulty, split)
    print(f"Loaded {len(corpus)} arc-{difficulty} data")
    print(f"Sample: {corpus[0]}")


def boolq(cfg: DictConfig) -> None:
    from .boolq import boolq_corpus

    split = cfg.get("split", "train")
    corpus = boolq_corpus(split)
    print(f"Loaded {len(corpus)} boolq data")
    print(f"Sample: {corpus[0]}")


def csqa(cfg: DictConfig) -> None:
    from .csqa import csqa_corpus

    split = cfg.get("split", "train")
    corpus = csqa_corpus(split)
    print(f"Loaded {len(corpus)} csqa data")
    print(f"Sample: {corpus[0]}")


def hellaswag(cfg: DictConfig) -> None:
    from .hellaswag import hellaswag_corpus

    split = cfg.get("split", "train")
    corpus = hellaswag_corpus(split)
    print(f"Loaded {len(corpus)} hellaswag data")
    print(f"Sample: {corpus[0]}")


def openbookqa(cfg: DictConfig) -> None:
    from .openbookqa import openbookqa_corpus

    split = cfg.get("split", "train")
    corpus = openbookqa_corpus(split)
    print(f"Loaded {len(corpus)} openbookqa data")
    print(f"Sample: {corpus[0]}")


def piqa(cfg: DictConfig) -> None:
    from .piqa import piqa_corpus

    split = cfg.get("split", "train")
    corpus = piqa_corpus(split)
    print(f"Loaded {len(corpus)} piqa data")
    print(f"Sample: {corpus[0]}")


def winogrande(cfg: DictConfig) -> None:
    from .winogrande import winogrande_corpus

    split = cfg.get("split", "train")
    corpus = winogrande_corpus(split)
    print(f"Loaded {len(corpus)} winogrande data")
    print(f"Sample: {corpus[0]}")
