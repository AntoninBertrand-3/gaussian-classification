"""
Mean-only and covariance-only baselines on HyperLeaf2024 leaves, same descriptors and folds as a
reference run of scripts.run_hyperleaf_classification (same --cultivars, --bin-width), compared
paired with its predictions (d_0, delta_c, delta_perp).

Methods, all nearest class center, the reference run's stratified folds:
- mean_euclid: center = arithmetic mean of the leaf means mu_i, squared Euclidean distance.
- mean_mahal: same centers, Mahalanobis distance with the pooled within-class covariance W of the
  leaf means (training fold only, denominator N_train - K, no regularization); affine invariant like d_0.
- cov_only: d_0 with every mean set to 0. Center = d_0 Frechet mean of the N(0, Sigma_i) by
  fisher_rao.mean.riemannian_frechet_mean (its mean stays 0, recorded), i.e. the SPD Karcher mean
  of the class covariances; prediction with d_SPD^2 (fisher_rao.distance.dist2_Fisher) = 2 d_0^2 at
  equal means, same argmin.

Uncertainty: exact McNemar on the out-of-fold predictions, optimistic (no plot identifier, leaves
of one plot may be correlated).

Run from the repository root:
    python -u -m scripts.run_hyperleaf_baselines --cultivars Rembrandt Sheriff --bin-width 4
        --reference output/run_hyperleaf_rembrandt_sheriff_p51
Outputs in --out (default <reference>_baselines/): results.json, predictions.npz, log via stdout.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
from fisher_rao.distance import dist2_Fisher
from fisher_rao.mean import riemannian_frechet_mean
from scipy.stats import binomtest

from gaussian_classification.classification import classification_metrics
from gaussian_classification.hyperleaf import CULTIVARS, load_descriptors
from scripts.run_hyperleaf_classification import DATA, FISHER_RAO
from scripts.run_wheat_classification import git_provenance

METHODS = ("mean_euclid", "mean_mahal", "cov_only")
REFERENCE_METHODS = ("d0", "c", "perp")


def main() -> None:
    """
    Run the three baselines on the reference run's folds and write the outputs.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the descriptors or labels differ from those of the reference run.
    numpy.linalg.LinAlgError
        If the pooled within-class covariance W is not SPD (Cholesky fails).
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cultivars", nargs="+", required=True, choices=CULTIVARS)
    parser.add_argument("--bin-width", type=int, required=True)
    parser.add_argument("--keep-saturated", action="store_true")
    parser.add_argument("--reference", type=Path, required=True,
                        help="output folder of the run_hyperleaf_classification run with the same data options")
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    t0 = time.perf_counter()
    data = load_descriptors(DATA, args.cultivars, bin_width=args.bin_width, ddof=0,
                            drop_saturated=not args.keep_saturated)
    mu, Sigma, labels = data["means"], data["covariances"], data["labels"]
    K, p = len(args.cultivars), mu.shape[1]
    out = args.out or args.reference.with_name(args.reference.name + "_baselines")
    out.mkdir(parents=True, exist_ok=True)
    reference = np.load(args.reference / "predictions.npz")
    if not (np.array_equal(reference["ids"], data["ids"]) and np.array_equal(reference["labels"], labels)):
        raise ValueError(f"descriptors differ from the reference run {args.reference}")
    folds = reference["folds"]
    run_folds = [int(f) for f in np.unique(folds) if (reference["pred_d0"][folds == f] >= 0).all()]
    print(f"loaded {len(labels)} leaves, p = {p}, in {time.perf_counter() - t0:.0f} s; folds {run_folds}",
          flush=True)

    d2 = {m: np.full((len(labels), K), np.nan) for m in METHODS}
    fold_results = []
    for fold in run_folds:
        test = folds == fold
        train = ~test
        y = labels[train]
        centers_mu = np.array([mu[train][y == k].mean(axis=0) for k in range(K)])
        diff = mu[test][:, None, :] - centers_mu[None]                          # (n_test, K, p)
        d2["mean_euclid"][test] = (diff ** 2).sum(axis=-1)

        resid = mu[train] - centers_mu[y]
        W = resid.T @ resid / (train.sum() - K)
        L = np.linalg.cholesky(W)                                              # raises if W not SPD
        d2["mean_mahal"][test] = (np.linalg.solve(L, diff.reshape(-1, p).T) ** 2).sum(axis=0).reshape(-1, K)

        t = time.perf_counter()
        centers, diagnostics = [], []
        for k in range(K):
            S_k = Sigma[train][y == k]
            m, G, diag = riemannian_frechet_mean(np.zeros((len(S_k), p)), S_k, "d0",
                                                 max_iter=args.max_iter, tol=args.tol)
            centers.append(G)
            diagnostics.append(dict({key: diag[key] for key in ("objective", "grad_norm", "converged",
                                                               "n_iter", "message", "runtime")},
                                    center_mean_norm=float(np.linalg.norm(m))))
            print(f"[fold {fold} cov_only {args.cultivars[k]} N={len(S_k)}] {diag['message']}, "
                  f"{diag['n_iter']} it, |grad| {diag['grad_norm']:.2e}, {diag['runtime']:.1f} s", flush=True)
        d2["cov_only"][test] = [[dist2_Fisher(G, C) for G in centers] for C in Sigma[test]]
        fold_results.append(dict(
            fold=fold, n_train=int(train.sum()), n_test=int(test.sum()),
            log10_cond_W=float(np.log10(np.linalg.cond(W))),
            cov_only_centers=diagnostics, cov_only_time=time.perf_counter() - t,
            accuracy={m: float((d2[m][test].argmin(1) == labels[test]).mean()) for m in METHODS}))
        print(f"fold {fold}: " + ", ".join(f"{m} {a:.3f}" for m, a in fold_results[-1]["accuracy"].items()),
              flush=True)

    tested = np.isin(folds, run_folds)
    pred = {m: d2[m].argmin(axis=1) for m in METHODS}
    pred.update({m: reference[f"pred_{m}"] for m in REFERENCE_METHODS if f"pred_{m}" in reference})
    summary = {}
    for m, pr in pred.items():
        acc = [float((pr[folds == f] == labels[folds == f]).mean()) for f in run_folds]
        summary[m] = dict(accuracy_per_fold=acc, accuracy_mean=float(np.mean(acc)),
                          accuracy_std=float(np.std(acc)),
                          pooled=classification_metrics(labels[tested], pr[tested], K))
    names = list(pred)
    mcnemar = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            right_a, right_b = pred[a][tested] == labels[tested], pred[b][tested] == labels[tested]
            only_a, only_b = int(np.sum(right_a & ~right_b)), int(np.sum(right_b & ~right_a))
            pvalue = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
            mcnemar[f"{a}_vs_{b}"] = dict(only_first_correct=only_a, only_second_correct=only_b,
                                          exact_pvalue=float(pvalue))

    results = dict(
        experiment="HyperLeaf2024 cultivar classification, mean-only and covariance-only baselines",
        data=dict(source=str(DATA), cultivars=args.cultivars, n_leaves=len(labels),
                  class_counts=np.bincount(labels, minlength=K).tolist(),
                  excluded_short=data["excluded_short"], reference_run=str(args.reference)),
        preprocessing=f"as scripts.run_hyperleaf_classification --bin-width {args.bin_width}"
                      f"{' --keep-saturated' if args.keep_saturated else ''} (p = {p}); descriptors "
                      "identical to the reference (ids and labels checked)",
        split=dict(kind="folds of the reference run (stratified, read from its predictions.npz)",
                   folds_run=run_folds,
                   caveat="no plot/field identifier: leaves of one plot may fall in train and test"),
        methods=dict(
            mean_euclid="center = arithmetic mean of mu_i, squared Euclidean distance",
            mean_mahal="center = arithmetic mean of mu_i, Mahalanobis with pooled within-class "
                       "covariance of mu_i (training fold, denominator N - K), no regularization",
            cov_only="d_0 with means set to 0: center = riemannian_frechet_mean(0, Sigma_i, 'd0', "
                     f"max_iter={args.max_iter}, tol={args.tol}), start arithmetic mean; prediction "
                     "d_SPD^2 = dist2_Fisher = 2 d_0^2 at equal means",
            d0="reference run, d_0^2", c="reference run, delta_c^2", perp="reference run, delta_perp^2"),
        prediction="argmin_k dist2(center_k, P)",
        mcnemar=dict(note="exact McNemar on out-of-fold predictions; optimistic, leaves may be "
                          "correlated within plots", **mcnemar),
        fisher_rao=git_provenance(FISHER_RAO, out),
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        folds=fold_results, summary=summary, runtime=time.perf_counter() - t0)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    np.savez(out / "predictions.npz", ids=data["ids"], labels=labels, folds=folds,
             **{f"d2_{m}": d2[m] for m in METHODS}, **{f"pred_{m}": pred[m] for m in METHODS})

    print(f"\np = {p}\nmethod       accuracy (mean +- std)  pooled  macro F1  recall")
    for m, s in summary.items():
        print(f"{m:12s} {s['accuracy_mean']:.3f} +- {s['accuracy_std']:.3f}   {s['pooled']['accuracy']:.3f}   "
              f"{s['pooled']['macro_f1']:.3f}   {np.round(s['pooled']['recall'], 3).tolist()}")
    for name, t in mcnemar.items():
        print(f"{name}: {t['only_first_correct']}/{t['only_second_correct']} p = {t['exact_pvalue']:.2g}")
    print(f"finished in {results['runtime']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
