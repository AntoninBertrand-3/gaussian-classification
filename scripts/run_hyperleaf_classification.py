"""
Nearest-center classification of HyperLeaf2024 wheat leaves by cultivar (default Heerup vs
Rembrandt) with d_0 and the directed triangle divergences delta_c, delta_perp of Collas et al.
(ICASSP 2022).

Each leaf is N(mu, Sigma) of its leaf pixels (nonzero pixels, minus those saturated in any band),
204 bands averaged in groups of --bin-width, 1/n covariance (see gaussian_classification.hyperleaf).
Split: stratified --n-folds folds, seed --seed (no plot or field identifier is available, so no
grouped split is possible). Each class center is the Frechet mean of the method's divergence,
center first, computed by fisher_rao.mean.riemannian_frechet_mean (start arithmetic mean, capped
at --max-iter iterations: see the diagnostics). Decision: argmin_k dist2(center_k, P).

Run from the repository root:
    python -u -m scripts.run_hyperleaf_classification --out output/run_hyperleaf_p51 > output/run_hyperleaf_p51/log.txt
Outputs in --out: results.json (rewritten after every fold and method), predictions.npz,
centers.npz, descriptors_summary.json, fisher_rao.diff when fisher-rao's working tree is not clean.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
from fisher_rao.distance import dist2_d0, dist2_delta_c, dist2_delta_perp
from fisher_rao.mean import riemannian_frechet_mean
from scipy.stats import binomtest

from gaussian_classification.classification import (classification_metrics, predict_nearest_center,
                                                     stratified_folds)
from gaussian_classification.hyperleaf import CULTIVARS, load_descriptors
from scripts.run_wheat_classification import git_provenance

DATA = Path("data/hyperleaf")
MANIFEST = Path("output/download_hyperleaf.json")
FISHER_RAO = Path("../fisher-rao")
METHODS = {"d0": dist2_d0, "c": dist2_delta_c, "perp": dist2_delta_perp}
DEFINITIONS = {
    "d0": "d_0^2 (fisher_rao.distance.dist2_d0), approximation of the Fisher-Rao distance",
    "c": "delta_c^2 (dist2_delta_c), directed triangle divergence, Collas et al. Cor. 1, center first",
    "perp": "delta_perp^2 (dist2_delta_perp), directed triangle divergence, Collas et al. Cor. 2, center first",
}


def main() -> None:
    """
    Run the cross-validated comparison and write the outputs.

    Returns
    -------
    None
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cultivars", nargs="+", default=["Heerup", "Rembrandt"], choices=CULTIVARS)
    parser.add_argument("--bin-width", type=int, default=4)
    parser.add_argument("--keep-saturated", action="store_true")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", type=int, nargs="+",
                        help="run only these folds (default all); summary and McNemar then cover their test leaves only")
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--out", type=Path, default=Path("output/run_hyperleaf_classification"))
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    K = len(args.cultivars)

    t0 = time.perf_counter()
    data = load_descriptors(DATA, args.cultivars, bin_width=args.bin_width, ddof=0,
                            drop_saturated=not args.keep_saturated)
    labels = data["labels"]
    eigenvalues = np.linalg.eigvalsh(data["covariances"])
    log10_cond = np.log10(eigenvalues[:, -1] / eigenvalues[:, 0])
    dropped = 1 - data["n_pixels"] / data["n_leaf"]
    summary = dict(n_leaves=len(labels), class_counts=np.bincount(labels, minlength=K).tolist(),
                   excluded_short=data["excluded_short"],
                   n_pixels=dict(min=int(data["n_pixels"].min()), median=float(np.median(data["n_pixels"])),
                                 max=int(data["n_pixels"].max())),
                   saturated_pixel_share=dict(median=float(np.median(dropped)), max=float(dropped.max())),
                   log10_condition=dict(min=float(log10_cond.min()), median=float(np.median(log10_cond)),
                                        max=float(log10_cond.max())))
    (OUT / "descriptors_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"loaded {len(labels)} leaves in {time.perf_counter() - t0:.0f} s; {summary}", flush=True)

    p = data["means"].shape[1]
    folds = stratified_folds(labels, args.n_folds, args.seed)
    results = dict(
        experiment="HyperLeaf2024 cultivar classification, nearest Frechet center, stratified CV",
        data=dict(source=str(DATA), competition="https://www.kaggle.com/competitions/hyperleaf2024",
                  download_record=str(MANIFEST), cultivars=args.cultivars,
                  subset="labelled training leaves (train.csv) of these cultivars", **summary),
        preprocessing=dict(
            bands=f"204 bands averaged in consecutive groups of {args.bin_width}: p = {p}",
            radiometry="values of the competition TIFFs as distributed (uint16), no further calibration",
            pixels="leaf = pixels nonzero in at least one band; " +
                   ("all leaf pixels kept" if args.keep_saturated else
                    "pixels equal to 65535 in any band removed") + "; leaves with < 2p pixels excluded",
            estimator="sample mean and covariance, denominator n (ddof = 0)"),
        split=dict(kind=f"stratified {args.n_folds}-fold (gaussian_classification.classification."
                        f"stratified_folds), seed {args.seed}",
                   caveat="no plot/field identifier: leaves of one plot may fall in train and test"),
        optimizer=dict(function="fisher_rao.mean.riemannian_frechet_mean", start="arithmetic mean",
                       max_iter=args.max_iter, tol=args.tol),
        methods={k: DEFINITIONS[k] for k in args.methods},
        decision="argmin_k dist2(center_k, P), center first",
        fisher_rao=git_provenance(FISHER_RAO, OUT),
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        folds=[], summary={},
    )
    predictions = {k: np.full(len(labels), -1) for k in args.methods}
    d2_all = {k: np.full((len(labels), K), np.nan) for k in args.methods}
    saved_centers = {}

    run_folds = args.folds if args.folds is not None else list(range(args.n_folds))
    results["split"]["folds_run"] = run_folds
    for fold in run_folds:
        test = folds == fold
        train = ~test
        fold_result = dict(fold=fold, n_train=int(train.sum()), n_test=int(test.sum()), methods={})
        for method in args.methods:
            centers, center_diagnostics = [], []
            t_fit = time.perf_counter()
            for c, name in enumerate(args.cultivars):
                idx = train & (labels == c)
                m, S, diag = riemannian_frechet_mean(data["means"][idx], data["covariances"][idx], method,
                                                     max_iter=args.max_iter, tol=args.tol)
                print(f"[fold {fold} {method} {name} N={idx.sum()}] {diag['message']}, {diag['n_iter']} it, "
                      f"|grad| {diag['grad_norm']:.2e}, {diag['runtime']:.1f} s, "
                      f"t={time.perf_counter() - t0:.0f}s", flush=True)
                centers.append((m, S))
                center_diagnostics.append({k: diag[k] for k in ("objective", "grad_norm", "converged",
                                                                "n_iter", "n_evals", "message", "runtime")})
            fit_time = time.perf_counter() - t_fit
            saved_centers[f"{method}_fold{fold}_means"] = np.array([m for m, _ in centers])
            saved_centers[f"{method}_fold{fold}_covariances"] = np.array([S for _, S in centers])
            t_pred = time.perf_counter()
            pred, d2 = predict_nearest_center(data["means"][test], data["covariances"][test],
                                              centers, METHODS[method])
            predictions[method][test], d2_all[method][test] = pred, d2
            metrics = classification_metrics(labels[test], pred, K)
            fold_result["methods"][method] = dict(metrics=metrics, centers=center_diagnostics,
                                                  fit_time=fit_time, predict_time=time.perf_counter() - t_pred)
            print(f"[fold {fold} {method}] accuracy {metrics['accuracy']:.3f}  macro F1 "
                  f"{metrics['macro_f1']:.3f}  fit {fit_time:.0f} s", flush=True)
            (OUT / "results.json").write_text(json.dumps(dict(results, folds=results["folds"] + [fold_result]),
                                                         indent=1), encoding="utf-8")
        results["folds"].append(fold_result)

    tested = np.isin(folds, run_folds)
    for k in args.methods:
        accs = [f["methods"][k]["metrics"]["accuracy"] for f in results["folds"]]
        results["summary"][k] = dict(accuracy_per_fold=accs, accuracy_mean=float(np.mean(accs)),
                                     accuracy_std=float(np.std(accs)),
                                     pooled=classification_metrics(labels[tested], predictions[k][tested], K))
    mcnemar = {}
    for i, a in enumerate(args.methods):
        for b in args.methods[i + 1:]:
            right_a, right_b = predictions[a][tested] == labels[tested], predictions[b][tested] == labels[tested]
            only_a, only_b = int(np.sum(right_a & ~right_b)), int(np.sum(right_b & ~right_a))
            pvalue = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
            mcnemar[f"{a}_vs_{b}"] = dict(only_first_correct=only_a, only_second_correct=only_b,
                                          exact_pvalue=float(pvalue))
    results["mcnemar"] = dict(note="exact McNemar on out-of-fold predictions; optimistic, leaves "
                                   "may be correlated within plots", **mcnemar)
    results["runtime"] = time.perf_counter() - t0
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    np.savez(OUT / "predictions.npz", ids=data["ids"], labels=labels, folds=folds,
             fertilizer=data["fertilizer"], **{f"pred_{k}": v for k, v in predictions.items()},
             **{f"d2_{k}": v for k, v in d2_all.items()})
    np.savez(OUT / "centers.npz", **saved_centers)
    for k in args.methods:
        s = results["summary"][k]
        print(f"{k}: accuracy {s['accuracy_mean']:.3f} +- {s['accuracy_std']:.3f}, pooled "
              f"{s['pooled']['accuracy']:.3f}, recall {np.round(s['pooled']['recall'], 3).tolist()}", flush=True)
    print(f"McNemar {mcnemar}", flush=True)
    print(f"finished in {results['runtime']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
