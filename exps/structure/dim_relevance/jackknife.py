# Adapted from Mahner et al. (2025)  github.com/florianmahner/object-dimensions

from typing import Tuple, Union, Optional

from exps import logger
from exps.utils.log import progress_bar

import torch
import torch.nn.functional as F


@torch.no_grad()
def jackknife_dim_relevance(
    embs: torch.Tensor,  # (n_concepts, n_dims)
    triplets: torch.LongTensor,  # (n_triplets, 3)
    ooo_index: int = 0,  # which pair denotes the "similar" pair
    *,
    apply_relu: bool = True,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Jackknife analysis for dimension relevance in an odd-one-out task.

    Parameters
    ----------
    emb : torch.Tensor
        Concept embeddings, shape (n_concepts, n_dims).
    triplets : torch.LongTensor
        Triplet indices (i, j, k) - order must match the task
        convention (default assumes i & j are the 'similar' objects,
        hence k is the odd one out).
    ooo_index : int, default 0
        Which row of the similarity matrix (0, 1, or 2) corresponds to
        the *correct* pair.  0 → sim(i, j), 1 → sim(i, k), 2 → sim(j, k).
    apply_relu : bool, default True
        Whether to apply ReLU activation to the embeddings before computing similarities.
    device : Optional[Union[str, torch.device]], default None
        Device to perform computations on. If None, uses the current device.

    Returns
    -------
    p_base : (n_triplets,) torch.Tensor
        Baseline probability assigned to the correct pair.
    p_delta : (n_triplets, n_dims) torch.Tensor
        Δ p when each dimension is removed.
    top_dim : (n_triplets,) torch.LongTensor
        Dim giving max Δ p for each triplet.
    """
    if device is None:
        device = embs.device
    device = torch.device(device)

    embs = embs.to(device)
    triplets = triplets.to(device)

    if apply_relu:
        embs = F.relu(embs)

    # --- baseline ----------------------------------------------------------
    ind_i, ind_j, ind_k = triplets.T
    sims_base = _pairwise_sims(embs, ind_i, ind_j, ind_k)
    softmax_base = F.softmax(sims_base, dim=0)  # (3, N)
    p_base = softmax_base[ooo_index]  # (N,)

    # --- jackknife ---------------------------------------------------------
    n_dims = embs.shape[1]
    n_triplets = triplets.shape[0]
    p_delta = torch.zeros(n_triplets, n_dims, dtype=embs.dtype, device=device)  # (N, D)

    # loop over dimensions (66 iterations – fast even on CPU)
    for d in progress_bar(logger, range(n_dims), desc="Jackknife analysis", leave=True):
        emb_masked = embs.clone()
        emb_masked[:, d] = 0.0  # "remove" dimension d
        sims_d = _pairwise_sims(emb_masked, ind_i, ind_j, ind_k)
        p_d = F.softmax(sims_d, dim=0)[ooo_index]  # (N,)
        p_delta[:, d] = p_base - p_d  # (p_d - p_base).abs()

    top_dim = p_delta.argmax(dim=1)

    return p_base, p_delta, top_dim


def _pairwise_sims(
    emb: torch.Tensor, ind_i: torch.LongTensor, ind_j: torch.LongTensor, ind_k: torch.LongTensor
) -> torch.Tensor:
    """
    Compute dot-product similarities for the three possible pairs
    in every triplet.  Returns a (3, N) tensor:
    row 0 → sim(i, j), row 1 → sim(i, k), row 2 → sim(j, k).
    """
    ei, ej, ek = emb[ind_i], emb[ind_j], emb[ind_k]
    sim_ij = (ei * ej).sum(-1)
    sim_ik = (ei * ek).sum(-1)
    sim_jk = (ej * ek).sum(-1)
    return torch.cat([sim_ij, sim_ik, sim_jk]).view(3, -1)


def relevance_summary(rel: torch.Tensor):
    """
    Compute per-triplet summary statistics from relevance scores.

    Parameters
    ----------
    rel : torch.Tensor, shape (n_triplets, n_dims)
        Signed relevance scores Δp for each dimension.

    Returns
    -------
    rel_max_dim : 1-D tensor, int
        Index (0-based) of the **most positive** relevance dimension.
        -1 (or NaN with PyTorch) if all scores ≤ 0.
    rel_sum : 1-D, float
        Sum of positive relevance values.
    rel_entropy : 1-D, float
        Shannon entropy (nats) over the positive-part distribution.
        0 when rel_sum == 0.
    rel_dominance : 1-D, float
        rel_max / rel_sum — how dominant the strongest dimension is.
        NaN when rel_sum == 0.
    """
    # Keep only POSITIVE contributions (humans rely on ↑p)
    pos = rel.clip(min=0)

    # Sum across dimensions
    rel_sum = pos.sum(dim=1)
    mask = rel_sum > 0

    # Dimension with max positive relevance
    rel_max_dim = pos.argmax(dim=1)
    rel_max_dim = torch.where(mask, rel_max_dim, torch.full_like(rel_max_dim, -1))

    # Entropy  −Σ p log p   (0 when all relevance ≤ 0)
    prob = torch.zeros_like(pos)
    prob[mask] = pos[mask] / rel_sum[mask, None]
    rel_entropy = -(prob * (prob + 1e-12).log()).sum(dim=1)  # (N,)

    # Dominance = max / sum
    mx = torch.zeros_like(rel_sum)
    mx[mask] = pos[mask, rel_max_dim[mask]]
    rel_dominance = torch.full_like(rel_sum, float("nan"))
    rel_dominance[mask] = mx[mask] / rel_sum[mask]

    return rel_max_dim, rel_sum, rel_entropy, rel_dominance
