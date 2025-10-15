from typing import Dict
from exps import logger

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


def proto_categorize(embs: np.ndarray, labels: np.ndarray, metric: str) -> Dict:
    results = dict()
    num_samples = len(labels)
    uni_cats = sorted(set(labels))
    pred_labels = np.zeros_like(labels)

    for i in range(num_samples):
        test_idx = i
        train_idx = list(set(range(num_samples)).difference({i}))
        train_labels, test_label = labels[train_idx], labels[test_idx]
        x_train, x_test = embs[train_idx], embs[test_idx]

        cat_centroids = np.zeros((len(uni_cats), embs.shape[-1]))
        for c in range(len(uni_cats)):
            x_cat = x_train[np.where(train_labels == uni_cats[c])[0]]
            cat_centroids[c, :] = np.mean(x_cat, axis=0)

        if metric == "spearman":
            pred_labels[i] = get_spearman_pred(cat_centroids=cat_centroids, query_vector=x_test)
        else:
            assert metric in ["cosine", "euclidean"], f"Unsupported metric: {metric}"
            pred_labels[i] = get_dist_pred(cat_centroids=cat_centroids, query_vector=x_test, metric=metric)

    accuracy = np.mean(pred_labels == labels)
    results["acc"] = accuracy.item()
    logger.info(f"Categorization Accuracy: {100 * accuracy}")
    return results


def get_spearman_pred(cat_centroids: np.ndarray, query_vector: np.ndarray,) -> int:
    # Initialize a list to store the Spearman correlations
    spearman_correlations = []
    # Loop over each centroid vector and calculate Spearman correlation with the query vector
    for centroid in cat_centroids:
        correlation = spearmanr(centroid, query_vector)[0]
        spearman_correlations.append(correlation)
    # Convert the list to a numpy array for easy manipulation
    spearman_correlations = np.array(spearman_correlations)
    pred_label = np.argmax(spearman_correlations).item()
    return pred_label


def get_dist_pred(cat_centroids: np.ndarray, query_vector: np.ndarray, metric: str = "cosine") -> int:
    dist2cent = cdist(np.expand_dims(query_vector, axis=0), cat_centroids, metric=metric)
    pred_label = np.argmax(-dist2cent, axis=-1).item()
    return pred_label
