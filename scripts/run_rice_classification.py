"""
Nearest-center classification of rice seed kernels (Zenodo 3241923, first --n-species species of
index.csv order) with d_0 and the directed triangle divergences delta_c, delta_perp of Collas et al.
(ICASSP 2022).

Each kernel is N(mu, Sigma) of its pixels after removing the --drop-bands range and averaging
adjacent bands in groups of --bin-width (all 256 bands in pairs: p = 128), 1/n covariance, raw
counts or, with --calibrate, reflectance from the batch dark cube and the cube's spectralon tile
(see gaussian_classification.rice_seeds).
Split grouped by bundle: each species has two bundles of 48 kernels imaged in two cubes; fold b
tests on bundle b + 1 and trains on the other one, so train and test kernels never share an image.
Each class center is the Frechet mean of the method's divergence, center first, computed by
fisher_rao.mean.riemannian_frechet_mean (Riemannian gradient descent, analytic gradients, capped
at --max-iter iterations: the centers may not be stationary, see the diagnostics).
Decision: argmin_k dist2(center_k, P).

Run from the repository root:
    python -u -m scripts.run_rice_classification > output/run_rice_classification/log.txt
Outputs in --out (default output/run_rice_classification/): results.json (rewritten after every
fold and method), predictions.npz, centers.npz, descriptors_summary.json, fisher_rao.diff when
fisher-rao's working tree is not clean.
"""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
from fisher_rao.distance import dist2_d0, dist2_delta_c, dist2_delta_perp
from fisher_rao.mean import riemannian_frechet_mean

from gaussian_classification.classification import classification_metrics, predict_nearest_center
from gaussian_classification.rice_seeds import (EDGE_COLUMNS, MAX_EXTENT, MIN_PIXELS, SATURATED_BANDS,
                                                TILE_EDGE, TILE_FACTOR, TILE_MARGIN, load_descriptors)
from scripts.run_wheat_classification import git_provenance

DATA = Path("data/rice_seeds")
MANIFEST = Path("output/download_rice_seeds.json")
FISHER_RAO = Path("../fisher-rao")
METHODS = {"d0": dist2_d0, "c": dist2_delta_c, "perp": dist2_delta_perp}
DEFINITIONS = {
    "d0": "d_0^2 (fisher_rao.distance.dist2_d0), approximation of the Fisher-Rao distance",
    "c": "delta_c^2 (dist2_delta_c), directed triangle divergence, Collas et al. Cor. 1, center first",
    "perp": "delta_perp^2 (dist2_delta_perp), directed triangle divergence, Collas et al. Cor. 2, center first",
}


def main() -> None:
    """
    Run the bundle-grouped comparison and write the outputs.

    Returns
    -------
    None
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n-species", type=int, default=10)
    parser.add_argument("--bin-width", type=int, default=2)
    parser.add_argument("--calibrate", action="store_true",
                        help="reflectance (x - dark) / (white - dark) per band and sample")
    parser.add_argument("--drop-bands", type=int, nargs=2, metavar=("START", "STOP"),
                        help=f"half-open band range removed; {SATURATED_BANDS} holds the saturated "
                             "tile bands, required with --calibrate")
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--out", type=Path, default=Path("output/run_rice_classification"))
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with open(DATA / "index.csv", newline="", encoding="utf-8") as f:
        species = list(dict.fromkeys(row["Species Full Name"] for row in csv.DictReader(f)))
    species = species[:args.n_species]
    drop = tuple(args.drop_bands) if args.drop_bands else None
    data = load_descriptors(DATA, species, bin_width=args.bin_width, ddof=0, calibrate=args.calibrate,
                            drop_bands=drop)
    labels, bundles = data["labels"], data["bundles"]
    eigenvalues = np.linalg.eigvalsh(data["covariances"])
    log10_cond = np.log10(eigenvalues[:, -1] / eigenvalues[:, 0])
    summary = dict(n_kernels=len(labels), class_counts=np.bincount(labels).tolist(),
                   excluded_short=data["excluded_short"],
                   n_pixels=dict(min=int(data["n_pixels"].min()), median=float(np.median(data["n_pixels"])),
                                 max=int(data["n_pixels"].max())),
                   log10_condition=dict(min=float(log10_cond.min()), median=float(np.median(log10_cond)),
                                        max=float(log10_cond.max())))
    (OUT / "descriptors_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"loaded {len(labels)} kernels in {time.perf_counter() - t0:.0f} s; {summary}", flush=True)

    p = data["means"].shape[1]
    results = dict(
        experiment="rice seeds HSI, nearest Frechet center, split grouped by bundle",
        data=dict(source=str(DATA), record="https://zenodo.org/records/3241923",
                  download_record=str(MANIFEST), species=species, **summary),
        preprocessing=dict(
            bands=f"256 bands (383-1006 nm), band range {drop} (half-open, 0-based) removed, "
                  f"{len(data['bands'])} kept, averaged in consecutive groups of {args.bin_width}: p = {p}",
            radiometry=("reflectance (x - dark) / (white - dark) per band and sample; dark = mean over "
                        "lines of the batch folder's black.raw; white = mean of the cube's spectralon "
                        f"tile rows ({TILE_EDGE} rows cut at each end); no saturated tile count in "
                        "the kept bands (checked)") if args.calibrate
                       else "raw 12-bit counts, no dark/white calibration",
            segmentation=f"mean-over-bands image, kernel area above tile start - {TILE_MARGIN} rows "
                         f"(tile start: row mean > {TILE_FACTOR} x image median), {EDGE_COLUMNS} border "
                         f"columns removed, Otsu threshold, 4-connected components >= {MIN_PIXELS} px "
                         f"with bounding box <= {MAX_EXTENT} px in both directions, "
                         "exactly 48 per cube required",
            pixels="all pixels of the kernel component; kernels with < 2p pixels excluded",
            estimator="sample mean and covariance, denominator n (ddof = 0)"),
        split=dict(kind="grouped by bundle: fold b tests on bundle b + 1, trains on the other bundle",
                   caveat="bundles of a species are mostly imaged in the same batch (folder); "
                          "species and acquisition batch are partly confounded"),
        optimizer=dict(function="fisher_rao.mean.riemannian_frechet_mean", start="arithmetic mean",
                       max_iter=args.max_iter, tol=args.tol),
        methods={k: DEFINITIONS[k] for k in args.methods},
        decision="argmin_k dist2(center_k, P), center first",
        fisher_rao=git_provenance(FISHER_RAO, OUT),
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        folds=[], summary={},
    )
    predictions = {k: np.full(len(labels), -1) for k in args.methods}
    d2_all = {k: np.full((len(labels), len(species)), np.nan) for k in args.methods}
    saved_centers = {}

    for fold, test_bundle in enumerate((1, 2)):
        test = bundles == test_bundle
        train = ~test
        fold_result = dict(fold=fold, test_bundle=test_bundle, n_train=int(train.sum()),
                           n_test=int(test.sum()), methods={})
        for method in args.methods:
            centers, center_diagnostics = [], []
            t_fit = time.perf_counter()
            for c, name in enumerate(species):
                idx = train & (labels == c)
                tag = f"[fold {fold} {method} {name} N={idx.sum()}]"
                m, S, diag = riemannian_frechet_mean(data["means"][idx], data["covariances"][idx], method,
                                                     max_iter=args.max_iter, tol=args.tol)
                print(f"{tag} {diag['message']}, {diag['n_iter']} it, |grad| {diag['grad_norm']:.2e}, "
                      f"{diag['runtime']:.1f} s, t={time.perf_counter() - t0:.0f}s", flush=True)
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
            metrics = classification_metrics(labels[test], pred, len(species))
            fold_result["methods"][method] = dict(metrics=metrics, centers=center_diagnostics,
                                                  fit_time=fit_time, predict_time=time.perf_counter() - t_pred)
            print(f"[fold {fold} {method}] accuracy {metrics['accuracy']:.3f}  macro F1 "
                  f"{metrics['macro_f1']:.3f}  fit {fit_time:.0f} s", flush=True)
            (OUT / "results.json").write_text(json.dumps(dict(results, folds=results["folds"] + [fold_result]),
                                                         indent=1), encoding="utf-8")
        results["folds"].append(fold_result)

    for k in args.methods:
        accs = [f["methods"][k]["metrics"]["accuracy"] for f in results["folds"]]
        results["summary"][k] = dict(accuracy_per_fold=accs, accuracy_mean=float(np.mean(accs)),
                                     pooled=classification_metrics(labels, predictions[k], len(species)))
    results["runtime"] = time.perf_counter() - t0
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    np.savez(OUT / "predictions.npz", stems=data["stems"], labels=labels, bundles=bundles,
             **{f"pred_{k}": v for k, v in predictions.items()}, **{f"d2_{k}": v for k, v in d2_all.items()})
    np.savez(OUT / "centers.npz", **saved_centers)
    for k in args.methods:
        print(f"{k}: accuracy per fold {results['summary'][k]['accuracy_per_fold']}, pooled "
              f"{results['summary'][k]['pooled']['accuracy']:.3f}", flush=True)
    print(f"finished in {results['runtime']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
