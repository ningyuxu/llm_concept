from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from exps.utils.parallel import device


def compute_rsa_torch(
        m_embs: np.ndarray, n_embs: np.ndarray, sim_func: str = "spearman"
) -> Tuple[np.float64, np.float64]:
    m_embs = torch.from_numpy(m_embs).to(device())
    n_embs = torch.from_numpy(n_embs).to(device())
    if sim_func == "cosine":
        m_rdm = cosine_distance_torch(m_embs)
        n_rdm = cosine_distance_torch(n_embs)
    elif sim_func == "spearman":
        m_rdm = spearman_distance_matrix_torch(m_embs)
        n_rdm = spearman_distance_matrix_torch(n_embs)
    else:
        raise ValueError(f"Unsupported sim_func: {sim_func}")
    rho, p = spearmanr(upper_tri(m_rdm.detach().cpu().numpy()), upper_tri(n_rdm.detach().cpu().numpy()))
    return rho, p


def upper_tri(rdm: np.ndarray) -> np.ndarray:
    # returns the upper triangle
    r, c = np.triu_indices(rdm.shape[0], 1)
    return rdm[r, c]


def cosine_distance_torch(x: torch.Tensor) -> torch.Tensor:
    x_norm = F.normalize(x, p=2, dim=-1)
    cosine_sim = torch.mm(x_norm, x_norm.t())  # Cosine similarity (dot product)
    cosine_rdm = 1 - cosine_sim  # Convert to cosine distance
    return cosine_rdm


def rank_tensor(x: torch.Tensor) -> torch.Tensor:
    """
    Returns the rank of each element in the tensor, treating rows as independent samples.
    Uses GPU for efficient computation.
    """
    return torch.argsort(torch.argsort(x, dim=-1), dim=-1).float()


def spearmanr_matrix_torch(x: torch.Tensor) -> torch.Tensor:
    """
    Computes the Spearman rank correlation matrix for all pairs of rows in x.
    Arguments:
    - x: Tensor of shape [n_samples, n_features].
    Returns:
    - Spearman rank correlation matrix of shape [n_samples, n_samples].
    """
    # Rank the tensor along each row
    x_ranked = rank_tensor(x)

    # Subtract mean for each row (center the data)
    x_mean = x_ranked.mean(dim=-1, keepdim=True)
    x_centered = x_ranked - x_mean

    # Compute dot product (covariance matrix) between all pairs of rows
    covariance_matrix = torch.mm(x_centered, x_centered.t())

    # Compute the standard deviations for each row
    stddevs = torch.sqrt(torch.sum(x_centered ** 2, dim=-1, keepdim=True))

    # Normalize covariance to get the Pearson correlation between the ranked rows
    spearman_corr_matrix = covariance_matrix / (stddevs @ stddevs.t())

    return spearman_corr_matrix


def spearman_distance_matrix_torch(embs: torch.Tensor) -> torch.Tensor:
    """
    Computes the Spearman distance matrix using GPU.
    """
    # Compute Spearman correlation matrix for all pairs
    spearman_corr_matrix = spearmanr_matrix_torch(embs)

    # Convert correlation to distance: distance = 1 - correlation
    spearman_rdm = 1 - spearman_corr_matrix

    return spearman_rdm
