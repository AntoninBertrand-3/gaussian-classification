"""Nearest-center classification of Gaussian descriptors, splits and metrics."""
from typing import Callable

import numpy as np


def stratified_folds(labels: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """
    Assign each sample to a fold, stratified by class.

    Within each class the samples are shuffled (numpy default_rng(seed)) and dealt to the
    folds in turn, so class counts differ by at most one between folds.

    Parameters
    ----------
    labels : ndarray
        Integer class labels of shape (n,).
    n_folds : int
        Number of folds, >= 2.
    seed : int
        Seed of the shuffle.

    Returns
    -------
    ndarray
        Fold index in 0..n_folds-1 of each sample, shape (n,).
    """
    rng = np.random.default_rng(seed)
    folds = np.empty(len(labels), dtype=np.int64)
    offset = 0
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        folds[idx] = (offset + np.arange(len(idx))) % n_folds
        offset += len(idx)
    return folds


def predict_nearest_center(
    means: np.ndarray,
    covariances: np.ndarray,
    centers: list[tuple[np.ndarray, np.ndarray]],
    dist2: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Classify each Gaussian by its nearest class center, center first: dist2(center, P_i).

    Parameters
    ----------
    means : ndarray
        Means of shape (n, p).
    covariances : ndarray
        SPD covariances of shape (n, p, p).
    centers : list of (ndarray, ndarray)
        Center (mean (p,), SPD covariance (p, p)) of each class, in label order.
    dist2 : callable
        Squared distance or directed divergence dist2(mu0, Sigma0, mu1, Sigma1).

    Returns
    -------
    predictions : ndarray
        Predicted labels of shape (n,).
    d2 : ndarray
        Squared divergences of shape (n, n_classes).
    """
    d2 = np.array([[dist2(m, S, mu, Sigma) for m, S in centers]
                   for mu, Sigma in zip(means, covariances)])
    return d2.argmin(axis=1), d2


def classification_metrics(labels: np.ndarray, predictions: np.ndarray, n_classes: int) -> dict:
    """
    Accuracy, per-class recall, macro F1 and confusion matrix.

    Parameters
    ----------
    labels, predictions : ndarray
        True and predicted integer labels in 0..n_classes-1, shape (n,).
    n_classes : int
        Number of classes.

    Returns
    -------
    dict
        'accuracy', 'recall' (list, per class), 'macro_f1' (F1 of a class with no true and
        no predicted sample counts as 0), 'confusion' (list of lists, rows = true labels).
    """
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    tp = np.diag(confusion).astype(float)
    true_count, pred_count = confusion.sum(axis=1), confusion.sum(axis=0)
    recall = np.divide(tp, true_count, out=np.zeros(n_classes), where=true_count > 0)
    f1 = np.divide(2 * tp, true_count + pred_count, out=np.zeros(n_classes),
                   where=true_count + pred_count > 0)
    return dict(accuracy=float(tp.sum() / len(labels)), recall=recall.tolist(),
                macro_f1=float(f1.mean()), confusion=confusion.tolist())


def fit_gamma_dispersion(d2: np.ndarray, labels: np.ndarray, n_classes: int) -> np.ndarray:
    """
    Fit, for each class, a Gamma law to the squared divergences between its center and its
    training samples (maximum likelihood, location 0).

    Model: given class k, d2(center_k, P) ~ Gamma(shape a_k, scale theta_k). Nearest center is
    the special case of equal laws; a Riemannian Gaussian with dispersion sigma_k gives a
    class-dependent law of the same kind. Two parameters per class, from training data only.

    Parameters
    ----------
    d2 : ndarray
        Squared divergence of each training sample to its own class center, shape (n,), > 0.
    labels : ndarray
        Integer class labels of shape (n,).
    n_classes : int
        Number of classes.

    Returns
    -------
    ndarray
        Rows (shape a_k, scale theta_k, log prior log pi_k), shape (n_classes, 3); pi_k is the
        training class frequency.

    Raises
    ------
    ValueError
        If a class has fewer than 2 samples or a non-positive squared divergence.
    """
    from scipy.stats import gamma

    params = np.empty((n_classes, 3))
    for k in range(n_classes):
        x = d2[labels == k]
        if len(x) < 2 or (x <= 0).any():
            raise ValueError(f"class {k}: need >= 2 positive squared divergences")
        a, _, theta = gamma.fit(x, floc=0)
        params[k] = a, theta, np.log(len(x) / len(d2))
    return params


def predict_gamma_dispersion(d2: np.ndarray, params: np.ndarray) -> np.ndarray:
    """
    Maximum a posteriori class under the Gamma laws of fit_gamma_dispersion.

    Parameters
    ----------
    d2 : ndarray
        Squared divergences of each sample to each class center, shape (n, n_classes), > 0.
    params : ndarray
        Output of fit_gamma_dispersion, shape (n_classes, 3).

    Returns
    -------
    ndarray
        Predicted labels of shape (n,).
    """
    from scipy.stats import gamma

    a, theta, log_prior = params.T
    return np.argmax(gamma.logpdf(d2, a, scale=theta) + log_prior, axis=1)
