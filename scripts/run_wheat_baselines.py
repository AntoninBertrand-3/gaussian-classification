"""
Mean-only and covariance-only baselines on the wheat disease HS patches, same descriptors and
folds as scripts.run_wheat_classification (575 patches, p = 107, 1/n covariances, stratified
5-fold, seed 0), compared paired with its out-of-fold predictions (d_0, delta_c, delta_perp).

Methods, all nearest class center:
- mean_euclid: center = arithmetic mean of the patch means mu_i, squared Euclidean distance.
- mean_mahal: same centers, Mahalanobis distance with the pooled within-class covariance W of
  the patch means (training fold only, denominator N_train - K); affine invariant like d_0.
- cov_only: d_0 with every mean set to 0 (alpha = 0 in N(alpha mu, Sigma)). Center = d_0
  Frechet mean of the N(0, Sigma_i) by fisher_rao.mean.riemannian_frechet_mean (same budget as
  the reference run: max_iter 50, tol 1e-6); its mean stays 0 (recorded). Prediction with
  d_SPD^2 (fisher_rao.distance.dist2_Fisher) = 2 d_0^2 at equal means (checked numerically),
  same argmin. The center is then the SPD Karcher mean of the class covariances.
  fisher_rao.mean.geometric_mean (fixed point, unit step) was not used: on these classes its
  gradient norm does not decrease (5.6 after 5 iterations, 6.2 after 30, Health, 150 patches).

Run from the repository root:
    python -u -m scripts.run_wheat_baselines > output/run_wheat_baselines/log.txt
Outputs in output/run_wheat_baselines/: results.json, predictions.npz.
"""
import json
import platform
import time
from pathlib import Path

import numpy as np
from fisher_rao.distance import dist2_Fisher
from fisher_rao.mean import riemannian_frechet_mean
from scipy.stats import binomtest

from gaussian_classification.classification import classification_metrics, stratified_folds
from gaussian_classification.wheat_disease import CLASSES, load_descriptors
from scripts.run_wheat_classification import DATA, FISHER_RAO, git_provenance

OUT = Path("output/run_wheat_baselines")
REFERENCE = Path("output/run_wheat_classification/predictions.npz")
N_FOLDS, SEED = 5, 0
MAX_ITER, TOL = 50, 1e-6
METHODS = ("mean_euclid", "mean_mahal", "cov_only")


def mcnemar(labels: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """
    Exact paired McNemar test between two classifiers.

    Parameters
    ----------
    labels, pred_a, pred_b : ndarray
        True labels and the two predictions, shape (n,).

    Returns
    -------
    dict
        'a_only' and 'b_only' (samples right for one classifier only) and two-sided exact 'p'.
    """
    a, b = pred_a == labels, pred_b == labels
    n_a, n_b = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n_a, n_a + n_b, 0.5).pvalue if n_a + n_b else 1.0
    return dict(a_only=n_a, b_only=n_b, p=float(p))


def main() -> None:
    """
    Run the three baselines on the five folds and write the outputs.

    Returns
    -------
    None
    """
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    data = load_descriptors(DATA, "train", ddof=0)
    mu, Sigma, labels = data["means"], data["covariances"], data["labels"]
    K = len(CLASSES)
    folds = stratified_folds(labels, N_FOLDS, SEED)
    reference = np.load(REFERENCE)
    if not (np.array_equal(reference["stems"], data["stems"]) and np.array_equal(reference["folds"], folds)):
        raise ValueError("descriptors or folds differ from the reference run")

    d2 = {m: np.empty((len(labels), K)) for m in METHODS}
    fold_results = []
    for fold in range(N_FOLDS):
        train, test = folds != fold, folds == fold
        y = labels[train]
        centers_mu = np.array([mu[train][y == k].mean(axis=0) for k in range(K)])
        diff = mu[test][:, None, :] - centers_mu[None]                          # (n_test, K, p)
        d2["mean_euclid"][test] = (diff ** 2).sum(axis=-1)

        resid = mu[train] - centers_mu[y]
        W = resid.T @ resid / (train.sum() - K)
        L = np.linalg.cholesky(W)                                              # raises if W not SPD
        d2["mean_mahal"][test] = (np.linalg.solve(L, diff.reshape(-1, mu.shape[1]).T) ** 2).sum(axis=0
                                                                                         ).reshape(-1, K)
        t = time.perf_counter()
        centers, diagnostics = [], []
        for k in range(K):
            S_k = Sigma[train][y == k]
            m, G, diag = riemannian_frechet_mean(np.zeros((len(S_k), mu.shape[1])), S_k, "d0",
                                                 max_iter=MAX_ITER, tol=TOL)
            centers.append(G)
            diagnostics.append(dict({key: diag[key] for key in ("objective", "grad_norm", "converged",
                                                               "n_iter", "message")},
                                    center_mean_norm=float(np.linalg.norm(m))))
        d2["cov_only"][test] = [[dist2_Fisher(G, C) for G in centers] for C in Sigma[test]]
        fold_results.append(dict(
            fold=fold, n_train=int(train.sum()), n_test=int(test.sum()),
            log10_cond_W=float(np.log10(np.linalg.cond(W))),
            cov_only_centers=diagnostics, cov_only_time=time.perf_counter() - t,
            accuracy={m: float((d2[m][test].argmin(1) == labels[test]).mean()) for m in METHODS}))
        print(f"fold {fold}: " + ", ".join(f"{m} {a:.3f}" for m, a in fold_results[-1]["accuracy"].items())
              + "; cov_only centers (grad norm, iterations) "
              + str([(round(d["grad_norm"], 4), d["n_iter"]) for d in diagnostics]), flush=True)

    pred = {m: d2[m].argmin(axis=1) for m in METHODS}
    pred.update({m: reference[f"pred_{m}"] for m in ("d0", "c", "perp")})
    summary = {}
    for m, pr in pred.items():
        acc = [float((pr[folds == f] == labels[folds == f]).mean()) for f in range(N_FOLDS)]
        summary[m] = dict(accuracy_mean=float(np.mean(acc)), accuracy_std=float(np.std(acc, ddof=1)),
                          accuracy_folds=acc, out_of_fold=classification_metrics(labels, pr, K))
    names = list(pred)
    paired = {f"{a} vs {b}": mcnemar(labels, pred[a], pred[b])
              for i, a in enumerate(names) for b in names[i + 1:]}

    results = dict(
        experiment="wheat disease HS, mean-only and covariance-only baselines, stratified K-fold",
        data=dict(source=str(DATA), part="train", classes=CLASSES,
                  class_counts=np.bincount(labels).tolist(), reference_run=str(REFERENCE)),
        preprocessing="as scripts.run_wheat_classification (p = 107, 1/n covariances, 575 patches)",
        split=dict(kind="stratified K-fold (gaussian_classification.classification.stratified_folds)",
                   n_folds=N_FOLDS, seed=SEED, identical_to_reference=True,
                   caveat="no plot/flight information: neighbouring patches may be split across folds"),
        methods=dict(
            mean_euclid="center = arithmetic mean of mu_i, squared Euclidean distance",
            mean_mahal="center = arithmetic mean of mu_i, Mahalanobis with pooled within-class "
                       "covariance of mu_i (training fold, denominator N - K), no regularization",
            cov_only="d_0 with means set to 0: center = riemannian_frechet_mean(0, Sigma_i, 'd0', "
                     f"max_iter={MAX_ITER}, tol={TOL}), start arithmetic mean; prediction "
                     "d_SPD^2 = dist2_Fisher = 2 d_0^2 at equal means",
            d0="reference run, d_0^2", c="reference run, delta_c^2", perp="reference run, delta_perp^2"),
        prediction="argmin_k dist2(center_k, P)",
        fisher_rao=git_provenance(FISHER_RAO, OUT),
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        folds=fold_results, summary=summary,
        paired_mcnemar_exact=dict(note="out-of-fold, 575 patches; optimistic (patches may be "
                                       "correlated, no grouping available)", tests=paired),
        runtime=time.perf_counter() - t0)
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    np.savez(OUT / "predictions.npz", stems=data["stems"], labels=labels, folds=folds,
             **{f"d2_{m}": d2[m] for m in METHODS}, **{f"pred_{m}": pred[m] for m in METHODS})

    print("\nmethod       acc mean +- std   macro F1  recall H / O / R")
    for m, s in summary.items():
        r = s["out_of_fold"]["recall"]
        print(f"{m:12s} {s['accuracy_mean']:.3f} +- {s['accuracy_std']:.3f}   "
              f"{s['out_of_fold']['macro_f1']:.3f}     {r[0]:.2f} / {r[1]:.2f} / {r[2]:.2f}")
    for name, t in paired.items():
        print(f"McNemar {name}: {t['a_only']}/{t['b_only']} p = {t['p']:.3g}")
    print(f"finished in {results['runtime']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
