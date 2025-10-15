import os
import re
import time
import subprocess
import functools
from typing import List, Tuple, Any

import torch
import torch.distributed as dist


def is_dist():
    return dist.is_available() and dist.is_initialized()


def is_master():
    return not is_dist() or dist.get_rank() == 0


def get_world_size():
    if not is_dist():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist():
        return 0
    return dist.get_rank()


def get_free_port():
    import socket
    s = socket.socket()
    s.bind(('', 0))
    port = str(s.getsockname()[1])
    s.close()
    return port


def get_device_count():
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return len(re.findall(r"\d+", os.environ["CUDA_VISIBLE_DEVICES"]))
    return 0


def device():
    return torch.device("cuda" if get_device_count() else "cpu")


def wait(fn) -> Any:
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        value = None
        if is_master():
            value = fn(*args, **kwargs)
        if is_dist():
            dist.barrier()
            value = gather(value)[0]
        return value
    return wrapper


def gather(obj: Any) -> List[Any]:
    objs = [None] * dist.get_world_size()
    dist.all_gather_object(objs, obj)
    return objs


def reduce(obj: Any, reduction: str = "sum") -> Any:
    objs = gather(obj)
    if reduction == "sum":
        return functools.reduce(lambda x, y: x + y, objs)
    elif reduction == "mean":
        return functools.reduce(lambda x, y: x + y, objs) / len(objs)
    elif reduction == "min":
        return min(objs)
    elif reduction == "max":
        return max(objs)
    else:
        raise NotImplementedError(f"Unsupported reduction {reduction}")


def gpu_free_memory() -> List[Tuple[int, int]]:
    smi_query_result = subprocess.check_output(args="nvidia-smi -q -d Memory | grep -A4 GPU", shell=True)
    gpu_info = smi_query_result.decode("utf-8").split("\n")
    total_memory = list(filter(lambda info: "Total" in info, gpu_info))
    total_memory = [int(x.split(":")[1].replace("MiB", "").strip()) for x in total_memory]
    used_memory = list(filter(lambda info: "Used" in info, gpu_info))
    used_memory = [int(x.split(":")[1].replace("MiB", "").strip()) for x in used_memory]
    free_memory = [total - used for total, used in zip(total_memory, used_memory)]
    free_memory = [(i, mem) for i, mem in enumerate(free_memory)]
    return free_memory


def get_free_gpus(
        gpu_memory_threshold: int,
        n_gpus: int = 0,
        wait: bool = True,
        sleep_time: int = 30
) -> List[Tuple[int, int]]:
    """ Borrowed from https://gist.github.com/afspies/7e211b83ca5a8902849b05ded9a10696 """
    while True:
        available = [m for m in gpu_free_memory() if m[1] >= gpu_memory_threshold]
        free_gpus = [a for a in sorted(available, key=lambda k: k[1], reverse=True)]
        if len(free_gpus) >= n_gpus or not wait:
            free_gpus = free_gpus[: n_gpus]
            break
        print(f"{n_gpus} GPUs required, {len(free_gpus)} free GPUs found, retrying in {sleep_time}s ...")
        time.sleep(sleep_time)
    return free_gpus


def get_free_gpu_by_gid(
        gid: int,
        gpu_memory_threshold: int,
        wait: bool = True,
        sleep_time: int = 30
) -> List[Tuple[int, int]]:
    while True:
        gpu = gpu_free_memory()[gid]
        if gpu[1] >= gpu_memory_threshold or not wait:
            break
        print(f"The # {gid} GPU is not free, retrying in {sleep_time}s ...")
        time.sleep(sleep_time)
    return [gpu]
