"""
Quick exploratory test of a ridge regularization of the patch covariances, d_0 only, on one fold
of the wheat disease HS patches (same descriptors and folds as scripts.run_wheat_classification).

Every patch covariance (train and test) is replaced by
    Sigma_eps = Sigma + eps * tr(Sigma) / p * I,   p = 107,
then the d_0 class centers are recomputed exactly as in the reference run
(fisher_rao.mean.riemannian_frechet_mean, start arithmetic mean, max_iter 50, tol 1e-6) and each
test patch goes to its nearest center, center first. eps = 0 reproduces the reference run.
Exploratory: the fold's test score is looked at for each eps, so no eps is selected from it.

Run from the repository root, one process per eps:
    python -u -m scripts.run_wheat_ridge --eps 1e-3 --fold 0
Output: output/run_wheat_ridge/fold<fold>_eps<eps>.json.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
from fisher_rao.distance import dist2_d0
from fisher_rao.mean import riemannian_frechet_mean

from gaussian_classification.classification import (classification_metrics, predict_nearest_center,
                                                     stratified_folds)
from gaussian_classification.wheat_disease import CLASSES, load_descriptors
from scripts.run_wheat_classification import DATA, FISHER_RAO, git_provenance

OUT = Path("output/run_wheat_ridge")
N_FOLDS, SEED, MAX_ITER, TOL = 5, 0, 50, 1e-6


def main() -> None:
    """
    Fit the regularized d_0 centers on one fold, predict its test patches, write the JSON.

    Returns
    -------
    None
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--eps", type=float, required=True)
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    data = load_descriptors(DATA, "train", ddof=0)
    mu, Sigma, labels = data["means"], data["covariances"], data["labels"]
    p = mu.shape[1]
    Sigma = Sigma + (args.eps * np.trace(Sigma, axis1=1, axis2=2) / p)[:, None, None] * np.eye(p)
    w = np.linalg.eigvalsh(Sigma)
    if w[:, 0].min() <= 0:
        raise ValueError("a regularized covariance is not positive definite")
    log10_cond = np.log10(w[:, -1] / w[:, 0])

    folds = stratified_folds(labels, N_FOLDS, SEED)
    train, test = folds != args.fold, folds == args.fold
    centers, diagnostics = [], []
    for c, name in enumerate(CLASSES):
        idx = train & (labels == c)
        m, S, diag = riemannian_frechet_mean(mu[idx], Sigma[idx], "d0", max_iter=MAX_ITER, tol=TOL)
        print(f"[eps {args.eps:g} {name}] {diag['message']}, {diag['n_iter']} it, "
              f"grad norm {diag['grad_norm']:.3g}, {diag['runtime']:.0f} s", flush=True)
        centers.append((m, S))
        diagnostics.append({k: diag[k] for k in ("objective", "grad_norm", "converged", "n_iter",
                                                 "message", "runtime")})
    pred, d2 = predict_nearest_center(mu[test], Sigma[test], centers, dist2_d0)
    metrics = classification_metrics(labels[test], pred, len(CLASSES))
    print(f"[eps {args.eps:g}] fold {args.fold} accuracy {metrics['accuracy']:.3f}, recall "
          f"{np.round(metrics['recall'], 2).tolist()}, confusion {metrics['confusion']}", flush=True)

    result = dict(
        experiment="wheat disease HS, d_0 nearest Frechet center, ridge-regularized covariances, one fold",
        regularization=dict(formula="Sigma + eps * tr(Sigma) / p * I, all patches", eps=args.eps, p=p,
                            log10_cond_median=float(np.median(log10_cond)),
                            log10_cond_max=float(log10_cond.max())),
        split=dict(kind="stratified K-fold, as scripts.run_wheat_classification", n_folds=N_FOLDS,
                   seed=SEED, fold=args.fold, n_train=int(train.sum()), n_test=int(test.sum())),
        optimizer=dict(function="fisher_rao.mean.riemannian_frechet_mean", kind="d0",
                       start="arithmetic mean", max_iter=MAX_ITER, tol=TOL),
        centers=diagnostics, metrics=metrics,
        test_stems=data["stems"][test].tolist(), test_predictions=pred.tolist(), test_d2=d2.tolist(),
        fisher_rao=git_provenance(FISHER_RAO, OUT),
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        runtime=time.perf_counter() - t0)
    (OUT / f"fold{args.fold}_eps{args.eps:g}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
