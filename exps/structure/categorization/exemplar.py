from typing import List, Dict
from exps.utils.parallel import device
from exps import logger
from exps.utils.log import progress_bar

import numpy as np
import torch
from scipy.stats import rankdata


def ex_categorize(embs: np.ndarray, labels: np.ndarray, metric: str, norm: bool = True) -> Dict:
    betas = np.logspace(-4, 4, 5)
    results = {
        "betas": betas.tolist(),
        "accs": [],
    }
    embs = torch.tensor(embs, dtype=torch.float32).to(device())
    num_samples = len(labels)
    uni_cats = sorted(set(labels))
    for beta in betas:
        pred_labels = np.zeros_like(labels)
        for i in progress_bar(logger, range(num_samples)):
            test_idx = i
            train_idx = list(set(range(num_samples)).difference({i}))
            train_labels, test_label = labels[train_idx], labels[test_idx]
            x_train, x_test = embs[train_idx], embs[test_idx]
            pred_labels[i] = get_pred_label(
                x_train=x_train,
                x_test=x_test,
                train_labels=train_labels,
                uni_cats=uni_cats,
                metric=metric,
                beta=beta,
                norm=norm,
            )
        accuracy = np.mean(pred_labels == labels)
        results["accs"].append(accuracy.item())
        logger.info(f"Categorization Accuracy (beta={beta}): {100 * accuracy}")
    return results


def get_pred_label(
    x_train: torch.Tensor,
    x_test: torch.Tensor,
    train_labels: np.ndarray,
    uni_cats: List,
    metric: str,
    beta: float = 100,
    norm: bool = True,
) -> int:
    if metric == "spearman":
        supports = spearman_supports_torch(
            test_points=torch.unsqueeze(x_test, dim=0), training_exemplars=x_train, beta=beta
        )
    elif metric == "cosine":
        supports = cosine_supports_torch(
            test_points=torch.unsqueeze(x_test, dim=0), training_exemplars=x_train, beta=beta
        )
    else:
        raise ValueError("Unsupported metric")
    cat_scores = []
    for cat in uni_cats:
        mask = train_labels == cat
        cat_support = supports.detach().cpu().numpy()[mask]
        cat_support_score = np.sum(cat_support)
        if norm:
            cat_support_score /= np.count_nonzero(mask) if np.count_nonzero(mask) > 0 else 1
        cat_scores.append(cat_support_score)
    pred_label = np.argmax(cat_scores, axis=-1).item()
    return pred_label


def spearman_supports_torch(
    test_points: torch.Tensor, training_exemplars: torch.Tensor, beta: float
) -> torch.Tensor:
    """
    Compute pairwise Spearman correlation-based distances for test points and training exemplars using PyTorch.
    Assumes test_points and training_exemplars have shape (n_samples, n_features).
    """

    # Convert to PyTorch tensors
    # test_points = torch.tensor(test_points, dtype=torch.float32).to(device())
    # training_exemplars = torch.tensor(training_exemplars, dtype=torch.float32).to(device())

    # Rank along features (axis=-1)
    # PyTorch doesn't have a rank function, so we'll use scipy for ranking the data
    # We rank along the last dimension (features axis)
    test_ranks = torch.tensor(
        np.apply_along_axis(rankdata, axis=-1, arr=test_points.cpu().numpy()), dtype=torch.float32
    ).to(device())
    training_ranks = torch.tensor(
        np.apply_along_axis(rankdata, axis=-1, arr=training_exemplars.cpu().numpy()), dtype=torch.float32
    ).to(device())
    # Compute mean and standard deviation for correlation calculation
    test_means = test_ranks.mean(dim=-1, keepdim=True)
    training_means = training_ranks.mean(dim=-1, keepdim=True)

    test_std = test_ranks.std(dim=-1, keepdim=True)
    training_std = training_ranks.std(dim=-1, keepdim=True)

    # Center and normalize ranks
    test_ranks = (test_ranks - test_means) / test_std
    training_ranks = (training_ranks - training_means) / training_std

    # Compute pairwise correlations (dot product of normalized ranks)
    correlations = torch.mm(test_ranks, training_ranks.T) / test_ranks.shape[-1]

    # Convert correlation to distance
    distances = 1 - correlations
    supports = torch.exp(-beta * distances).squeeze()
    return supports


def spearman_distance_matrix(test_points: np.ndarray, training_exemplars: np.ndarray) -> np.ndarray:
    """
    Compute pairwise Spearman correlation-based distances for test points and training exemplars.
    Assumes test_points and training_exemplars have shape (n_samples, n_features).
    """
    # Rank along features (axis=1)
    test_ranks = np.apply_along_axis(rankdata, axis=-1, arr=test_points)
    training_ranks = np.apply_along_axis(rankdata, axis=-1, arr=training_exemplars)

    # Compute mean and standard deviation for correlation calculation
    test_means = test_ranks.mean(axis=-1, keepdims=True)
    training_means = training_ranks.mean(axis=-1, keepdims=True)

    test_std = test_ranks.std(axis=-1, keepdims=True)
    training_std = training_ranks.std(axis=-1, keepdims=True)

    # Center and normalize ranks
    test_ranks = (test_ranks - test_means) / test_std
    training_ranks = (training_ranks - training_means) / training_std

    # Compute pairwise correlations
    correlations = np.dot(test_ranks, training_ranks.T) / test_ranks.shape[1]

    # Convert correlation to distance
    distances = 1 - correlations
    return distances


def cosine_supports_torch(
    test_points: torch.Tensor, training_exemplars: torch.Tensor, beta: float
) -> torch.Tensor:
    """
    Compute pairwise Cosine distance for test points and training exemplars using PyTorch.
    Assumes test_points and training_exemplars have shape (n_samples, n_features).
    """
    # Convert to PyTorch tensors
    # test_points = torch.tensor(test_points, dtype=torch.float32).to(device())
    # training_exemplars = torch.tensor(training_exemplars, dtype=torch.float32).to(device())

    # Normalize the test_points and training_exemplars (L2 norm along the feature axis)
    test_norm = test_points.norm(p=2, dim=-1, keepdim=True)  # Compute L2 norm for test points
    training_norm = training_exemplars.norm(
        p=2, dim=-1, keepdim=True
    )  # Compute L2 norm for training exemplars

    # Normalize each vector by its L2 norm
    test_points_normalized = test_points / test_norm
    training_exemplars_normalized = training_exemplars / training_norm

    # Compute pairwise cosine similarity (dot product between normalized vectors)
    cosine_similarities = torch.mm(test_points_normalized, training_exemplars_normalized.T)

    # Convert cosine similarity to cosine distance
    cosine_distances = 1 - cosine_similarities
    supports = torch.exp(-beta * cosine_distances).squeeze()
    return supports
