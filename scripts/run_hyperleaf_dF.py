"""
Fisher-Rao distance d_F on HyperLeaf2024 leaves, same descriptors and folds as a reference run of
scripts.run_hyperleaf_classification (same --cultivars, --bin-width), compared paired with the
reference predictions (d_0, delta_c, delta_perp) and, if given, the baselines of
scripts.run_hyperleaf_baselines.

Methods, nearest class center, decision argmin_k d_F^2(center_k, P), center first:
- dF_d0centers: d_F prediction with the reference run's d_0 centers (effect of the distance at
  fixed centers).
- dF: Fisher-Rao Karcher centers by fisher_rao.mean.geometric_mean_mvn (start arithmetic mean,
  initial step 1, Armijo backtracking, --tol on the Fisher norm of the mean logarithm, --max-iter
  evaluations of all logarithms); Frechet objective and Karcher residual recomputed at the returned
  center (scripts.run_rice_dF.karcher_diagnostics): a stationary point at best.
d_F is computed by BFGS on the reduced skew problem from K = 0 (fisher_rao.distance.dist2_dF, tol
1e-10): a local minimum, d_F <= d_0.

Uncertainty: per-fold accuracies; exact McNemar on the pooled out-of-fold predictions, optimistic
(no plot identifier, leaves of one plot may be correlated).

Run from the repository root:
    python -u -m scripts.run_hyperleaf_dF --cultivars Heerup Rembrandt --bin-width 17
        --reference output/run_hyperleaf_p12 --baselines output/run_hyperleaf_p12_baselines
        --out output/run_hyperleaf_dF_p12
Outputs in --out: results.json (rewritten after every fold and method), predictions.npz,
centers.npz, fisher_rao.diff when fisher-rao's working tree is not clean.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
from fisher_rao.distance import dist2_dF
from fisher_rao.mean import geometric_mean_mvn
from scipy.stats import binomtest

from gaussian_classification.classification import classification_metrics, predict_nearest_center
from gaussian_classification.hyperleaf import CULTIVARS, load_descriptors
from scripts.run_hyperleaf_classification import DATA, FISHER_RAO
from scripts.run_rice_dF import karcher_diagnostics
from scripts.run_wheat_classification import git_provenance

METHODS = ("dF_d0centers", "dF")


def main() -> None:
    """
    Run d_F with d_0 centers and with Karcher centers on the reference folds; write the outputs.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the descriptors, labels or folds differ from those of the reference or baselines run.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cultivars", nargs="+", required=True, choices=CULTIVARS)
    parser.add_argument("--bin-width", type=int, required=True)
    parser.add_argument("--reference", type=Path, required=True,
                        help="run_hyperleaf_classification output with the same data options")
    parser.add_argument("--baselines", type=Path, help="run_hyperleaf_baselines output on the same reference")
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    data = load_descriptors(DATA, args.cultivars, bin_width=args.bin_width, ddof=0)
    mu, Sigma, labels = data["means"], data["covariances"], data["labels"]
    K, p = len(args.cultivars), mu.shape[1]
    reference = np.load(args.reference / "predictions.npz")
    if not (np.array_equal(reference["ids"], data["ids"]) and np.array_equal(reference["labels"], labels)):
        raise ValueError(f"descriptors differ from the reference run {args.reference}")
    folds = reference["folds"]
    reference_centers = np.load(args.reference / "centers.npz")
    fold_ids = [int(f) for f in np.unique(folds)]
    print(f"loaded {len(labels)} leaves, p = {p}, in {time.perf_counter() - t0:.0f} s", flush=True)

    results = dict(
        experiment="HyperLeaf2024 cultivar classification, Fisher-Rao distance d_F, nearest center",
        data=dict(source=str(DATA), cultivars=args.cultivars, n_leaves=len(labels),
                  class_counts=np.bincount(labels, minlength=K).tolist(), excluded_short=data["excluded_short"],
                  reference_run=str(args.reference), baselines_run=str(args.baselines)),
        preprocessing=f"as scripts.run_hyperleaf_classification --bin-width {args.bin_width} (p = {p}); "
                      "descriptors identical to the reference (ids and labels checked)",
        split="folds of the reference run (stratified, read from its predictions.npz)",
        methods=dict(dF_d0centers="d_F^2 (dist2_dF, BFGS from K = 0, tol 1e-10) to the reference run's d_0 centers",
                     dF=f"d_F^2 to Karcher centers: geometric_mean_mvn(start arithmetic mean, step 1, "
                        f"backtracking, tol {args.tol}, max_iter {args.max_iter})"),
        decision="argmin_k d_F^2(center_k, P), center first",
        fisher_rao=git_provenance(FISHER_RAO, out),
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        folds=[])
    d2_all = {m: np.full((len(labels), K), np.nan) for m in args.methods}
    saved_centers = {}
    for fold in fold_ids:
        test = folds == fold
        train = ~test
        fold_result = dict(fold=fold, n_train=int(train.sum()), n_test=int(test.sum()), methods={})
        for method in args.methods:
            t = time.perf_counter()
            if method == "dF_d0centers":
                centers = list(zip(reference_centers[f"d0_fold{fold}_means"],
                                   reference_centers[f"d0_fold{fold}_covariances"]))
                diagnostics = "reference run's d_0 centers (see its results.json)"
            else:
                centers, diagnostics = [], []
                for k, name in enumerate(args.cultivars):
                    idx = train & (labels == k)
                    t_c = time.perf_counter()
                    m, S, iterate_means, _ = geometric_mean_mvn(mu[idx], Sigma[idx], tol=args.tol,
                                                                max_iter=args.max_iter, backtracking=True,
                                                                return_iterates=True)
                    diag = dict(karcher_diagnostics(m, S, mu[idx], Sigma[idx]), n_accepted=len(iterate_means) - 1,
                                runtime=time.perf_counter() - t_c)
                    print(f"[fold {fold} dF {name} N={idx.sum()}] {diag['n_accepted']} accepted steps, objective "
                          f"{diag['objective']:.4g}, residual {diag['residual']:.2e}, {diag['runtime']:.0f} s, "
                          f"t={time.perf_counter() - t0:.0f}s", flush=True)
                    centers.append((m, S))
                    diagnostics.append(diag)
                saved_centers[f"dF_fold{fold}_means"] = np.array([m for m, _ in centers])
                saved_centers[f"dF_fold{fold}_covariances"] = np.array([S for _, S in centers])
            t_pred = time.perf_counter()
            pred, d2 = predict_nearest_center(mu[test], Sigma[test], centers, dist2_dF)
            d2_all[method][test] = d2
            metrics = classification_metrics(labels[test], pred, K)
            fold_result["methods"][method] = dict(metrics=metrics, centers=diagnostics,
                                                  predict_time=time.perf_counter() - t_pred,
                                                  time=time.perf_counter() - t)
            print(f"[fold {fold} {method}] accuracy {metrics['accuracy']:.3f}  macro F1 {metrics['macro_f1']:.3f}  "
                  f"predict {time.perf_counter() - t_pred:.0f} s, total {time.perf_counter() - t:.0f} s", flush=True)
            (out / "results.json").write_text(json.dumps(dict(results, folds=results["folds"] + [fold_result]),
                                                         indent=1), encoding="utf-8")
        results["folds"].append(fold_result)

    pred = {m: d2_all[m].argmin(axis=1) for m in args.methods}
    others = {m: reference[f"pred_{m}"] for m in ("d0", "c", "perp")}
    if args.baselines:
        baselines = np.load(args.baselines / "predictions.npz")
        if not (np.array_equal(baselines["ids"], data["ids"]) and np.array_equal(baselines["folds"], folds)):
            raise ValueError(f"descriptors or folds differ in the baselines run {args.baselines}")
        others.update({m: baselines[f"pred_{m}"] for m in ("mean_euclid", "mean_mahal", "cov_only")})
    everything = {**pred, **others}
    results["summary"] = {}
    for m, pr in everything.items():
        accs = [float((pr[folds == f] == labels[folds == f]).mean()) for f in fold_ids]
        results["summary"][m] = dict(accuracy_per_fold=accs, accuracy_mean=float(np.mean(accs)),
                                     accuracy_std=float(np.std(accs)), pooled=classification_metrics(labels, pr, K))
    mcnemar = {}
    for a in pred:
        for b, pr in everything.items():
            if b == a:
                continue
            right_a, right_b = pred[a] == labels, pr == labels
            only_a, only_b = int(np.sum(right_a & ~right_b)), int(np.sum(right_b & ~right_a))
            mcnemar[f"{a}_vs_{b}"] = dict(
                only_first_correct=only_a, only_second_correct=only_b, changed_predictions=int((pred[a] != pr).sum()),
                exact_pvalue=float(binomtest(only_a, only_a + only_b).pvalue) if only_a + only_b else 1.0)
    results["mcnemar"] = dict(note="exact McNemar on out-of-fold predictions; optimistic, leaves may be "
                                   "correlated within plots", **mcnemar)
    results["runtime"] = time.perf_counter() - t0
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    np.savez(out / "predictions.npz", ids=data["ids"], labels=labels, folds=folds,
             **{f"d2_{m}": d2_all[m] for m in args.methods}, **{f"pred_{m}": pred[m] for m in args.methods})
    np.savez(out / "centers.npz", **saved_centers)

    print(f"\np = {p}\nmethod         accuracy (mean +- std)  pooled  macro F1")
    for m, s in results["summary"].items():
        print(f"{m:14s} {s['accuracy_mean']:.3f} +- {s['accuracy_std']:.3f}   {s['pooled']['accuracy']:.3f}   "
              f"{s['pooled']['macro_f1']:.3f}   per fold {np.round(s['accuracy_per_fold'], 3).tolist()}")
    for name, t in mcnemar.items():
        print(f"{name}: {t['only_first_correct']}/{t['only_second_correct']} p = {t['exact_pvalue']:.2g}, "
              f"{t['changed_predictions']} changed")
    print(f"finished in {results['runtime']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
