"""
Fisher-Rao distance d_F on the rice seed kernels, same descriptors and bundle split as a reference
run of scripts.run_rice_classification (same --bin-width, raw counts, all bands), compared paired
with the reference predictions (d_0, delta_c, delta_perp) and, if given, the baselines.

Methods, nearest class center, decision argmin_k d_F^2(center_k, P), center first:
- dF_d0centers: d_F prediction with the reference run's d_0 centers (isolates the effect of the
  distance at fixed centers).
- dF: Fisher-Rao Karcher centers by fisher_rao.mean.geometric_mean_mvn (Riemannian gradient descent
  with warm-started log_map_mvn, start arithmetic mean, initial step 1, Armijo backtracking,
  --tol on the Fisher norm of the mean logarithm, --max-iter evaluations of all logarithms). The
  Frechet objective (1/2N) sum d_F^2 and the Karcher residual |(1/N) sum Log_C(P_i)|_F are
  recomputed at the returned center: a stationary point at best, not a certified global minimum.
d_F itself is computed by BFGS on the reduced skew problem from K = 0 (fisher_rao.distance.dist2_dF,
tol 1e-10): a local minimum, d_F <= d_0.

Uncertainty: per-cube paired accuracy differences with a cube bootstrap (as run_rice_baselines).

Run from the repository root:
    python -u -m scripts.run_rice_dF --bin-width 16 --reference output/run_rice_p16
        --baselines output/run_rice_baselines_p16 --out output/run_rice_dF_p16
Outputs in --out: results.json (rewritten after every fold and method), predictions.npz,
centers.npz, fisher_rao.diff when fisher-rao's working tree is not clean.
"""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
from fisher_rao.distance import dist2_dF
from fisher_rao.mean import geometric_mean_mvn
from fisher_rao.mvn import fisher_norm2, log_map_mvn

from gaussian_classification.classification import classification_metrics, predict_nearest_center
from gaussian_classification.rice_seeds import load_descriptors
from scripts.run_rice_baselines import cube_bootstrap
from scripts.run_rice_classification import DATA, FISHER_RAO
from scripts.run_wheat_classification import git_provenance

METHODS = ("dF_d0centers", "dF")


def karcher_diagnostics(m: np.ndarray, S: np.ndarray, means: np.ndarray, covariances: np.ndarray) -> dict:
    """
    Frechet objective and Karcher residual of a candidate Fisher-Rao center.

    Uses d_F^2(C, P_i) = |Log_C(P_i)|_F^2 and the Riemannian gradient -(1/N) sum_i Log_C(P_i) of
    (1/2N) sum_i d_F^2(C, P_i).

    Parameters
    ----------
    m : ndarray
        Center mean, shape (p,).
    S : ndarray
        Center SPD covariance, shape (p, p).
    means : ndarray
        Means, shape (N, p).
    covariances : ndarray
        SPD covariances, shape (N, p, p).

    Returns
    -------
    dict
        'objective' (1/2N) sum d_F^2 and 'residual' Fisher norm of the mean logarithm.
    """
    logs = [log_map_mvn(m, S, mu, C) for mu, C in zip(means, covariances)]
    objective = np.mean([fisher_norm2(S, v, T) for v, T in logs]) / 2
    v, T = np.mean([v for v, _ in logs], axis=0), np.mean([T for _, T in logs], axis=0)
    return dict(objective=float(objective), residual=float(np.sqrt(fisher_norm2(S, v, T))))


def main() -> None:
    """
    Run d_F with d_0 centers and with Karcher centers on the two bundle folds; write the outputs.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the descriptors differ from those of the reference run.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bin-width", type=int, required=True)
    parser.add_argument("--reference", type=Path, required=True,
                        help="run_rice_classification output with the same --bin-width (d_0 centers, predictions)")
    parser.add_argument("--baselines", type=Path, help="run_rice_baselines output on the same reference")
    parser.add_argument("--n-species", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with open(DATA / "index.csv", newline="", encoding="utf-8") as f:
        species = list(dict.fromkeys(row["Species Full Name"] for row in csv.DictReader(f)))[:args.n_species]
    data = load_descriptors(DATA, species, bin_width=args.bin_width, ddof=0)
    mu, Sigma, labels, bundles = data["means"], data["covariances"], data["labels"], data["bundles"]
    K, p = len(species), mu.shape[1]
    reference = np.load(args.reference / "predictions.npz")
    if not np.array_equal(reference["stems"], data["stems"]):
        raise ValueError(f"descriptors differ from the reference run {args.reference}")
    reference_centers = np.load(args.reference / "centers.npz")
    cubes = np.array([stem.rsplit("-k", 1)[0] for stem in data["stems"]])
    print(f"loaded {len(labels)} kernels, p = {p}, in {time.perf_counter() - t0:.0f} s", flush=True)

    results = dict(
        experiment="rice seeds HSI, Fisher-Rao distance d_F, nearest center, split grouped by bundle",
        data=dict(source=str(DATA), species=species, n_kernels=len(labels),
                  class_counts=np.bincount(labels, minlength=K).tolist(), excluded_short=data["excluded_short"],
                  reference_run=str(args.reference), baselines_run=str(args.baselines)),
        preprocessing=f"as scripts.run_rice_classification --bin-width {args.bin_width}: raw counts, all 256 "
                      f"bands averaged in groups of {args.bin_width} (p = {p}), 1/n covariances, kernels with "
                      "< 2p pixels excluded; descriptors identical to the reference (stems checked)",
        split="grouped by bundle: fold b tests on bundle b + 1, trains on the other bundle",
        methods=dict(dF_d0centers="d_F^2 (dist2_dF, BFGS from K = 0, tol 1e-10) to the reference run's d_0 centers",
                     dF=f"d_F^2 to Karcher centers: geometric_mean_mvn(start arithmetic mean, step 1, "
                        f"backtracking, tol {args.tol}, max_iter {args.max_iter})"),
        decision="argmin_k d_F^2(center_k, P), center first",
        uncertainty="paired per-cube accuracy differences, percentile bootstrap over the 20 cubes",
        fisher_rao=git_provenance(FISHER_RAO, out),
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        folds=[])
    d2_all = {m: np.full((len(labels), K), np.nan) for m in args.methods}
    saved_centers = {}
    for fold, test_bundle in enumerate((1, 2)):
        test = bundles == test_bundle
        train = ~test
        fold_result = dict(fold=fold, test_bundle=test_bundle, n_train=int(train.sum()), n_test=int(test.sum()),
                           methods={})
        for method in args.methods:
            t = time.perf_counter()
            if method == "dF_d0centers":
                centers = list(zip(reference_centers[f"d0_fold{fold}_means"],
                                   reference_centers[f"d0_fold{fold}_covariances"]))
                diagnostics = "reference run's d_0 centers (see its results.json)"
            else:
                centers, diagnostics = [], []
                for k, name in enumerate(species):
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
        if not np.array_equal(baselines["stems"], data["stems"]):
            raise ValueError(f"descriptors differ from the baselines run {args.baselines}")
        others.update({m: baselines[f"pred_{m}"] for m in ("mean_euclid", "mean_mahal", "cov_only")})
    results["summary"] = {m: dict(accuracy_per_fold=[float((pr[bundles == b] == labels[bundles == b]).mean())
                                                     for b in (1, 2)],
                                  pooled=classification_metrics(labels, pr, K)) for m, pr in {**pred, **others}.items()}
    results["paired_cube_bootstrap"] = {
        f"{a} - {b}": dict(cube_bootstrap(pred[a] == labels, pr == labels, cubes),
                           changed_predictions=int((pred[a] != pr).sum()))
        for a in pred for b, pr in {**others, **{k: v for k, v in pred.items() if k != a}}.items()}
    results["runtime"] = time.perf_counter() - t0
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    np.savez(out / "predictions.npz", stems=data["stems"], labels=labels, bundles=bundles,
             **{f"d2_{m}": d2_all[m] for m in args.methods}, **{f"pred_{m}": pred[m] for m in args.methods})
    np.savez(out / "centers.npz", **saved_centers)

    print(f"\np = {p}\nmethod         fold 1  fold 2  pooled  macro F1")
    for m, s in results["summary"].items():
        print(f"{m:14s} {s['accuracy_per_fold'][0]:.3f}   {s['accuracy_per_fold'][1]:.3f}   "
              f"{s['pooled']['accuracy']:.3f}   {s['pooled']['macro_f1']:.3f}")
    for name, t in results["paired_cube_bootstrap"].items():
        print(f"{name}: {t['mean']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] cubes "
              f"+{t['cubes_better']}/-{t['cubes_worse']}/={t['cubes_equal']}, {t['changed_predictions']} changed")
    print(f"finished in {results['runtime']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
