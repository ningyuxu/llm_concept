import os
import sys
import warnings
from pathlib import Path
from typing import List, Callable

import torch
from omegaconf import OmegaConf, DictConfig
from torch import multiprocessing as mp
from torch import distributed as dist
from transformers import logging

from exps.utils.config import init_config
from exps.utils.log import init_logger, get_logger
from exps.utils.parallel import get_free_gpus, get_free_port, is_master


logger = get_logger()
cfg = OmegaConf.create()

# project root
ROOT = Path(__file__).parent.parent.resolve()
# models root
MODEL = ROOT.parent / "models"
MODEL.mkdir(parents=True, exist_ok=True)
# corpora root
CORPUS = ROOT / "corpus"
CORPUS.mkdir(parents=True, exist_ok=True)
# output path
OUTPUT = ROOT / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)


def setup_os_environment(cfg: DictConfig) -> None:
    # gpu id order
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    # disable parallelism to avoid deadlocks
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # disable warnings
    warnings.filterwarnings("ignore")
    # Disabling tokenizer parallelism to avoid deadlocks
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # disabling transformers warning message
    logging.set_verbosity_error()
    # initialize output directory
    output_root = OUTPUT / cfg.experiment
    output_root.mkdir(parents=True, exist_ok=True)



def compete_for_gpus(cfg: DictConfig) -> List:
    gpus_to_use = []
    if cfg.ngpus:
        gpus_to_use = get_free_gpus(gpu_memory_threshold=cfg.gpu_memory_threshold, n_gpus=cfg.ngpus)
        error_msg = f"{cfg.nproc} GPU(s) required, but only {len(gpus_to_use)} available"
        assert len(gpus_to_use) == cfg.ngpus, error_msg
    gpu_groups = []
    gpu_per_group = len(gpus_to_use) // cfg.nproc
    for i in range(cfg.nproc):
        gpus = gpus_to_use[i * gpu_per_group: (i + 1) * gpu_per_group]
        if gpus:
            gpu_groups.append(gpus)
    if gpu_groups:
        for i, group in enumerate(gpu_groups):
            print(f"# gpu group {i}")
            print('\n'.join([f"- [gpu_id: {gid}, free_memory: {mem}M]" for i, (gid, mem) in enumerate(group)]))
    else:
        print("# [cpu]")
    gid_groups = [[g[0] for g in group] for group in gpu_groups]
    cfg.gpu_groups = gid_groups
    return gid_groups


def run_experiment(
        project: str,
        experiment: str,
        config_path: str,
        config_file: str,
        callback: Callable = None,
        **kwargs
) -> None:
    # parse configuration
    args = locals()
    args.pop("callback")
    args.pop("kwargs")
    config_path = args.pop("config_path")
    config_file = args.pop("config_file")
    for k, v in kwargs.items():
        args[k] = v
    cfg = init_config(config_path=config_path, config_file=config_file, args=args)
    # setup_environment os environment
    setup_os_environment(cfg)
    # get available gpus
    gpu_groups = compete_for_gpus(cfg)
    # run experiment
    world_size = len(gpu_groups)
    if world_size > 1:
        os.environ["MASTER_ADDR"] = "tcp://127.0.0.1"
        os.environ["MASTER_PORT"] = get_free_port()
        mp.spawn(start, args=(gpu_groups, callback, cfg), nprocs=world_size)
    else:
        # start(0 if torch.cuda.is_available() else -1, gpu_groups, callback, cfg)
        start(0 if world_size == 1 else -1, gpu_groups, callback, cfg)


def start(local_rank: int, gpu_groups: List, fn: Callable, cfg: DictConfig) -> None:
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.threads)
    if len(gpu_groups) > 1:
        dist.init_process_group(
            backend="nccl",
            init_method=f"{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
            world_size=len(gpu_groups),
            rank=local_rank
        )
    gids = [g for g in gpu_groups[local_rank]] if local_rank >= 0 else []
    os.environ["CUDA_VISIBLE_DEVICES"] = ','.join([str(g) for g in gids])
    # print/log only master node
    if not is_master() and cfg.log_master_only:
        sys.stdout = open(os.devnull, 'w')
    init_logger(
        logger=logger,
        mode='a' if cfg.checkpoint else 'w',
        verbose=cfg.verbose,
    )
    # callback
    if fn is not None:
        fn(cfg)
