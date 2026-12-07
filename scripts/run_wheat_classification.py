"""
Nearest-center classification of the wheat disease HS patches (train set, 3 classes) with
d_0 and the directed triangle divergences delta_c, delta_perp of Collas et al. (ICASSP 2022).

Each patch is N(mu, Sigma) of its valid pixels (107 bands, 1/n covariance, see
gaussian_classification.wheat_disease). Stratified K-fold on the 575 kept labelled patches
(the competition 'val' set has no labels). Each class center is the Frechet mean of the
method's divergence, center first, computed by fisher_rao.mean.riemannian_frechet_mean
(Riemannian gradient descent with analytic gradients, capped at --max-iter iterations: the
centers may not be stationary, see the diagnostics). Two decisions from the same centers:
'nearest', argmin_k dist2(center_k, P), and 'gamma', maximum a posteriori under a Gamma law of
dist2(center_k, P) fitted per class on the training samples (class dispersion, training priors).

Run from the repository root:
    python -u -m scripts.run_wheat_classification > output/run_wheat_classification/log.txt
Outputs in --out (default output/run_wheat_classification/): results.json (rewritten after every fold and
method), predictions.npz, fisher_rao.diff when fisher-rao's working tree is not clean.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
from fisher_rao.distance import dist2_d0, dist2_delta_c, dist2_delta_perp
from fisher_rao.mean import riemannian_frechet_mean

from gaussian_classification.classification import (classification_metrics, fit_gamma_dispersion,
                                                     predict_gamma_dispersion, predict_nearest_center,
                                                     stratified_folds)
from gaussian_classification.wheat_disease import BANDS, CLASSES, load_descriptors

DATA = Path("data/wheat_disease/Kaggle_Prepared")
FISHER_RAO = Path("../fisher-rao")
METHODS = {"d0": dist2_d0, "c": dist2_delta_c, "perp": dist2_delta_perp}
DEFINITIONS = {
    "d0": "d_0^2 (fisher_rao.distance.dist2_d0), approximation of the Fisher-Rao distance",
    "c": "delta_c^2 (dist2_delta_c), directed triangle divergence, Collas et al. Cor. 1, center first",
    "perp": "delta_perp^2 (dist2_delta_perp), directed triangle divergence, Collas et al. Cor. 2, center first",
}


def git_provenance(repo: Path, out: Path) -> dict:
    """
    Commit hash and cleanliness of a git working tree; save its diff when it is not clean.

    Parameters
    ----------
    repo : Path
        Repository root.
    out : Path
        Output folder of the diff.

    Returns
    -------
    dict
        'commit', 'clean' and, if not clean, 'diff_file' and 'diff_sha256' of the saved diff
        of tracked files (untracked files are listed in 'untracked').
    """
    run = lambda *args: subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                                       text=True, check=True).stdout
    info = dict(commit=run("rev-parse", "HEAD").strip(), clean=run("status", "--porcelain") == "")
    if not info["clean"]:
        diff = run("diff", "HEAD")
        (out / "fisher_rao.diff").write_text(diff, encoding="utf-8", newline="\n")
        info.update(diff_file=str(out / "fisher_rao.diff"),
                    diff_sha256=hashlib.sha256(diff.encode()).hexdigest(),
                    untracked=run("ls-files", "--others", "--exclude-standard").split())
    return info


def main() -> None:
    """
    Run the cross-validated comparison and write the outputs.

    Returns
    -------
    None
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--out", type=Path, default=Path("output/run_wheat_classification"))
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    data = load_descriptors(DATA, "train", ddof=0)
    labels = data["labels"]
    folds = stratified_folds(labels, args.folds, args.seed)
    print(f"loaded {len(labels)} patches in {time.perf_counter() - t0:.1f} s; class counts "
          f"{np.bincount(labels).tolist()}; excluded zero {len(data['excluded_zero'])}, "
          f"short {len(data['excluded_short'])}", flush=True)

    results = dict(
        experiment="wheat disease HS, nearest Frechet center, stratified K-fold",
        data=dict(source=str(DATA), competition="beyond-visible-spectrum-ai-for-agriculture-2026",
                  download_record="output/download_wheat_disease.json", part="train",
                  classes=list(CLASSES), class_counts=np.bincount(labels).tolist(),
                  excluded_zero=data["excluded_zero"], excluded_short=data["excluded_short"]),
        preprocessing=dict(bands=f"first 125 bands, indices {BANDS.start}..{BANDS.stop - 1} kept "
                                 "(spdnet-datasets 9900979 window), p = 107",
                           pixels="pixels not identically zero; patches with < 2p of them excluded",
                           estimator="sample mean and covariance, denominator n (ddof = 0)"),
        split=dict(kind="stratified K-fold, per-class shuffle (numpy default_rng)", n_folds=args.folds,
                   seed=args.seed, caveat="no plot/flight information: neighbouring patches may be "
                                          "split across folds, leakage not measurable"),
        optimizer=dict(function="fisher_rao.mean.riemannian_frechet_mean", start="arithmetic mean",
                       max_iter=args.max_iter, tol=args.tol, armijo=1e-4, max_backtracks=30,
                       retraction="second order, r = x + Xx/2, Q = I + X + (XX - xx^T)/2"),
        methods={k: DEFINITIONS[k] for k in args.methods},
        decisions=dict(nearest="argmin_k dist2(center_k, P), center first",
                       gamma="argmax_k log Gamma(dist2(center_k, P); a_k, theta_k) + log pi_k, (a_k, theta_k) "
                             "fitted by maximum likelihood (location 0) on dist2 of class-k training samples "
                             "to center_k, pi_k = training class frequency"),
        fisher_rao=git_provenance(FISHER_RAO, OUT),
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        folds=[], summary={},
    )
    predictions = {k: np.full(len(labels), -1) for k in args.methods}
    predictions_gamma = {k: np.full(len(labels), -1) for k in args.methods}
    saved_centers = {}
    d2_all = {k: np.full((len(labels), len(CLASSES)), np.nan) for k in args.methods}

    for fold in range(args.folds):
        train, test = folds != fold, folds == fold
        fold_result = dict(fold=fold, n_train=int(train.sum()), n_test=int(test.sum()), methods={})
        for method in args.methods:
            centers, center_diagnostics = [], []
            t_fit = time.perf_counter()
            for c, name in enumerate(CLASSES):
                idx = train & (labels == c)
                tag = f"[fold {fold} {method} {name} N={idx.sum()}]"
                log = lambda it, F, g, a, tag=tag: print(
                    f"{tag} it {it:3d}  F={F:.6e}  |grad|={g:.3e}  step={a:.3g}  "
                    f"t={time.perf_counter() - t0:.0f}s", flush=True)
                m, S, diag = riemannian_frechet_mean(data["means"][idx], data["covariances"][idx], method,
                                                     max_iter=args.max_iter, tol=args.tol, callback=log)
                print(f"{tag} done: {diag['message']}, {diag['n_iter']} it, {diag['runtime']:.1f} s",
                      flush=True)
                centers.append((m, S))
                center_diagnostics.append({k: diag[k] for k in ("objective", "grad_norm", "converged",
                                                                "n_iter", "n_evals", "message", "runtime",
                                                                "objectives", "grad_norms", "steps")})
            fit_time = time.perf_counter() - t_fit
            train_idx = np.flatnonzero(train)
            d2_train = np.array([METHODS[method](*centers[labels[i]], data["means"][i], data["covariances"][i])
                                 for i in train_idx])
            gamma_params = fit_gamma_dispersion(d2_train, labels[train_idx], len(CLASSES))
            saved_centers[f"{method}_fold{fold}_means"] = np.array([m for m, _ in centers])
            saved_centers[f"{method}_fold{fold}_covariances"] = np.array([S for _, S in centers])
            saved_centers[f"{method}_fold{fold}_gamma"] = gamma_params
            t_pred = time.perf_counter()
            pred, d2 = predict_nearest_center(data["means"][test], data["covariances"][test],
                                              centers, METHODS[method])
            pred_gamma = predict_gamma_dispersion(d2, gamma_params)
            predictions[method][test], d2_all[method][test] = pred, d2
            predictions_gamma[method][test] = pred_gamma
            metrics = classification_metrics(labels[test], pred, len(CLASSES))
            metrics_gamma = classification_metrics(labels[test], pred_gamma, len(CLASSES))
            fold_result["methods"][method] = dict(metrics=metrics, metrics_gamma=metrics_gamma,
                                                  gamma_params=gamma_params.tolist(), centers=center_diagnostics,
                                                  fit_time=fit_time, predict_time=time.perf_counter() - t_pred)
            print(f"[fold {fold} {method}] accuracy {metrics['accuracy']:.3f}  macro F1 "
                  f"{metrics['macro_f1']:.3f}  | gamma: accuracy {metrics_gamma['accuracy']:.3f}  macro F1 "
                  f"{metrics_gamma['macro_f1']:.3f}  fit {fit_time:.0f} s", flush=True)

            done = [f["methods"] for f in results["folds"]] + [fold_result["methods"]]
            for k in args.methods:
                accs = [f[k]["metrics"]["accuracy"] for f in done if k in f]
                f1s = [f[k]["metrics"]["macro_f1"] for f in done if k in f]
                accs_g = [f[k]["metrics_gamma"]["accuracy"] for f in done if k in f]
                f1s_g = [f[k]["metrics_gamma"]["macro_f1"] for f in done if k in f]
                results["summary"][k] = dict(n_folds_done=len(accs), accuracy_mean=float(np.mean(accs)),
                                             accuracy_std=float(np.std(accs, ddof=1)) if len(accs) > 1 else None,
                                             macro_f1_mean=float(np.mean(f1s)),
                                             macro_f1_std=float(np.std(f1s, ddof=1)) if len(f1s) > 1 else None,
                                             gamma_accuracy_mean=float(np.mean(accs_g)),
                                             gamma_macro_f1_mean=float(np.mean(f1s_g)))
            (OUT / "results.json").write_text(json.dumps(dict(results, folds=results["folds"] + [fold_result]),
                                                         indent=1), encoding="utf-8")
        results["folds"].append(fold_result)

    done_all = all((predictions[k] >= 0).all() for k in args.methods)
    if done_all:
        results["out_of_fold"] = {k: classification_metrics(labels, predictions[k], len(CLASSES))
                                  for k in args.methods}
        results["out_of_fold_gamma"] = {k: classification_metrics(labels, predictions_gamma[k], len(CLASSES))
                                        for k in args.methods}
    results["runtime"] = time.perf_counter() - t0
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    np.savez(OUT / "predictions.npz", stems=data["stems"], labels=labels, folds=folds,
             **{f"pred_{k}": v for k, v in predictions.items()},
             **{f"pred_gamma_{k}": v for k, v in predictions_gamma.items()},
             **{f"d2_{k}": v for k, v in d2_all.items()})
    np.savez(OUT / "centers.npz", **saved_centers)
    print(f"finished in {results['runtime']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
