"""
Nearest-center classification of the CI4R-MULTI3 77 GHz micro-Doppler spectrograms (11 human
activities) with d_0, the directed triangle divergences delta_c, delta_perp of Collas et al.
(ICASSP 2022), and mean-only / covariance-only baselines, on exactly the same descriptors and folds.

Each recording is N(mu, Sigma) of its time columns over p Doppler bins (see gaussian_classification.ci4r).
Split: leave one participant out (participants inferred from the file names, see the loader).

Methods (decision argmin_k dist2(center_k, P), center first):
- d0, c, perp: center = Frechet mean of the method's divergence, fisher_rao.mean.riemannian_frechet_mean
  (start arithmetic mean, at most --max-iter iterations; diagnostics recorded).
- mean_euclid: center = arithmetic mean of the mu_i, squared Euclidean distance.
- mean_mahal: same centers, Mahalanobis with the pooled within-class covariance W of the mu_i
  (training fold, denominator N - K, no regularization).
- cov_only: center = d_0 Frechet mean of the N(0, Sigma_i) (SPD Karcher mean), prediction
  d_SPD^2 = dist2_Fisher = 2 d_0^2 at equal means.

Uncertainty: per-participant accuracies and paired per-participant differences (only 4 groups:
descriptive, no interval); exact McNemar on pooled predictions, optimistic.

Run from the repository root:
    python -u -m scripts.run_ci4r_classification --out output/run_ci4r_p64 > output/run_ci4r_p64/log.txt
Outputs in --out: results.json (rewritten after every fold), predictions.npz, centers.npz,
descriptors_summary.json, fisher_rao.diff when fisher-rao's working tree is not clean.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
from fisher_rao.distance import dist2_d0, dist2_delta_c, dist2_delta_perp, dist2_Fisher
from fisher_rao.mean import riemannian_frechet_mean
from scipy.stats import binomtest

from gaussian_classification.ci4r import CLASSES, load_descriptors
from gaussian_classification.classification import classification_metrics, predict_nearest_center
from scripts.run_wheat_classification import git_provenance

DATA = Path("data/ci4r")
FISHER_RAO = Path("../fisher-rao")
GEOMETRIC = {"d0": dist2_d0, "c": dist2_delta_c, "perp": dist2_delta_perp}
METHODS = (*GEOMETRIC, "mean_euclid", "mean_mahal", "cov_only")
DEFINITIONS = {
    "d0": "d_0^2 (fisher_rao.distance.dist2_d0), approximation of the Fisher-Rao distance",
    "c": "delta_c^2 (dist2_delta_c), directed triangle divergence, Collas et al. Cor. 1, center first",
    "perp": "delta_perp^2 (dist2_delta_perp), directed triangle divergence, Collas et al. Cor. 2, center first",
    "mean_euclid": "center = arithmetic mean of mu_i, squared Euclidean distance",
    "mean_mahal": "center = arithmetic mean of mu_i, Mahalanobis with pooled within-class covariance "
                  "of mu_i (training fold, denominator N - K), no regularization",
    "cov_only": "center = riemannian_frechet_mean(0, Sigma_i, 'd0'), prediction d_SPD^2 = dist2_Fisher",
}


def main() -> None:
    """
    Run the leave-one-participant-out comparison and write the outputs.

    Returns
    -------
    None

    Raises
    ------
    numpy.linalg.LinAlgError
        If the pooled within-class covariance of the means is not SPD (mean_mahal).
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--band", type=float, default=0.5)
    parser.add_argument("--p", type=int, default=64)
    parser.add_argument("--folds", nargs="+", help="participants to test (default all)")
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--out", type=Path, default=Path("output/run_ci4r_classification"))
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    K = len(CLASSES)

    t0 = time.perf_counter()
    data = load_descriptors(DATA, "77GHz", band=args.band, p=args.p, ddof=0)
    mu, Sigma, labels, groups = data["means"], data["covariances"], data["labels"], data["participants"]
    eigenvalues = np.linalg.eigvalsh(Sigma)
    log10_cond = np.log10(eigenvalues[:, -1] / eigenvalues[:, 0])
    participants = sorted(set(groups))
    summary = dict(
        n_recordings=len(labels), class_counts=np.bincount(labels, minlength=K).tolist(),
        duplicates=data["duplicates"], constant_bin=data["constant_bin"],
        participants={g: np.bincount(labels[groups == g], minlength=K).tolist() for g in participants},
        n_time=dict(min=int(data["n_time"].min()), max=int(data["n_time"].max())),
        max_jet_distance=float(data["max_jet_distance"].max()),
        log10_condition=dict(min=float(log10_cond.min()), median=float(np.median(log10_cond)),
                             max=float(log10_cond.max())))
    (OUT / "descriptors_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"loaded {len(labels)} recordings in {time.perf_counter() - t0:.0f} s; {summary}", flush=True)

    run_folds = args.folds or participants
    results = dict(
        experiment="CI4R-MULTI3 77 GHz activity classification, nearest center, leave one participant out",
        data=dict(source=str(DATA), page="https://github.com/ci4r/CI4R-Activity-Recognition-datasets",
                  download_record="output/download_ci4r_77GHz.json", sensor="77GHz", classes=CLASSES,
                  **summary),
        preprocessing=dict(
            image="jet colour map inverted (nearest of matplotlib's 256 jet entries), rows flipped "
                  "(row 0 = most negative Doppler)",
            features=f"central {args.band} of the Doppler rows averaged into p = {args.p} contiguous bins; "
                     "one observation per time column",
            estimator="sample mean and covariance over the T time columns, denominator T (ddof = 0); "
                      "recordings with a constant bin excluded; exact duplicates (MD5) dropped"),
        split=dict(kind="leave one participant out (participant = characters 7-8 of the file name, "
                        "00 merged into 14, convention of spdnet-datasets)", folds_run=run_folds),
        optimizer=dict(function="fisher_rao.mean.riemannian_frechet_mean", start="arithmetic mean",
                       max_iter=args.max_iter, tol=args.tol),
        methods={k: DEFINITIONS[k] for k in args.methods},
        decision="argmin_k dist2(center_k, P), center first",
        fisher_rao=git_provenance(FISHER_RAO, OUT),
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        folds=[], summary={})
    d2_all = {k: np.full((len(labels), K), np.nan) for k in args.methods}
    saved_centers = {}

    for g in run_folds:
        test = groups == g
        train = ~test
        y = labels[train]
        present = np.unique(y)
        if len(present) < K:
            raise ValueError(f"fold {g}: classes {sorted(set(range(K)) - set(present))} absent from training")
        fold_result = dict(participant=g, n_train=int(train.sum()), n_test=int(test.sum()), methods={})
        for method in args.methods:
            t_fit, diagnostics = time.perf_counter(), []
            if method in ("mean_euclid", "mean_mahal"):
                centers_mu = np.array([mu[train][y == k].mean(axis=0) for k in range(K)])
                diff = mu[test][:, None, :] - centers_mu[None]                     # (n_test, K, p)
                if method == "mean_euclid":
                    d2 = (diff ** 2).sum(axis=-1)
                else:
                    resid = mu[train] - centers_mu[y]
                    W = resid.T @ resid / (train.sum() - K)
                    L = np.linalg.cholesky(W)                                      # raises if W not SPD
                    d2 = (np.linalg.solve(L, diff.reshape(-1, args.p).T) ** 2).sum(axis=0).reshape(-1, K)
                    diagnostics = dict(log10_cond_W=float(np.log10(np.linalg.cond(W))))
            else:
                centers = []
                for k, name in enumerate(CLASSES):
                    idx = train & (labels == k)
                    m0 = np.zeros((idx.sum(), args.p)) if method == "cov_only" else mu[idx]
                    m, S, diag = riemannian_frechet_mean(m0, Sigma[idx], "d0" if method == "cov_only" else method,
                                                         max_iter=args.max_iter, tol=args.tol)
                    print(f"[fold {g} {method} {name} N={idx.sum()}] {diag['message']}, {diag['n_iter']} it, "
                          f"|grad| {diag['grad_norm']:.2e}, {diag['runtime']:.1f} s, "
                          f"t={time.perf_counter() - t0:.0f}s", flush=True)
                    centers.append((m, S))
                    diagnostics.append({key: diag[key] for key in ("objective", "grad_norm", "converged",
                                                                   "n_iter", "n_evals", "message", "runtime")})
                saved_centers[f"{method}_fold{g}_means"] = np.array([m for m, _ in centers])
                saved_centers[f"{method}_fold{g}_covariances"] = np.array([S for _, S in centers])
                if method == "cov_only":
                    d2 = np.array([[dist2_Fisher(S, C) for _, S in centers] for C in Sigma[test]])
                else:
                    _, d2 = predict_nearest_center(mu[test], Sigma[test], centers, GEOMETRIC[method])
            d2_all[method][test] = d2
            metrics = classification_metrics(labels[test], d2.argmin(axis=1), K)
            fold_result["methods"][method] = dict(metrics=metrics, centers=diagnostics,
                                                  time=time.perf_counter() - t_fit)
            print(f"[fold {g} {method}] accuracy {metrics['accuracy']:.3f}  macro F1 {metrics['macro_f1']:.3f}  "
                  f"{time.perf_counter() - t_fit:.0f} s", flush=True)
            (OUT / "results.json").write_text(json.dumps(dict(results, folds=results["folds"] + [fold_result]),
                                                         indent=1), encoding="utf-8")
        results["folds"].append(fold_result)

    tested = np.isin(groups, run_folds)
    predictions = {k: np.where(tested, np.nan_to_num(v, nan=np.inf).argmin(axis=1), -1) for k, v in d2_all.items()}
    for k in args.methods:
        accs = [f["methods"][k]["metrics"]["accuracy"] for f in results["folds"]]
        results["summary"][k] = dict(accuracy_per_participant=dict(zip(run_folds, accs)),
                                     accuracy_mean=float(np.mean(accs)), accuracy_std=float(np.std(accs)),
                                     pooled=classification_metrics(labels[tested], predictions[k][tested], K))
    paired = {}
    for i, a in enumerate(args.methods):
        for b in args.methods[i + 1:]:
            right_a, right_b = predictions[a][tested] == labels[tested], predictions[b][tested] == labels[tested]
            only_a, only_b = int(np.sum(right_a & ~right_b)), int(np.sum(right_b & ~right_a))
            diffs = [results["summary"][a]["accuracy_per_participant"][g]
                     - results["summary"][b]["accuracy_per_participant"][g] for g in run_folds]
            paired[f"{a}_vs_{b}"] = dict(
                only_first_correct=only_a, only_second_correct=only_b,
                mcnemar_pvalue=float(binomtest(only_a, only_a + only_b).pvalue) if only_a + only_b else 1.0,
                accuracy_difference_per_participant=dict(zip(run_folds, diffs)))
    results["paired"] = dict(note="McNemar on pooled predictions is optimistic (recordings of one "
                                  "participant are correlated); per-participant differences are the "
                                  "grouped evidence", **paired)
    results["runtime"] = time.perf_counter() - t0
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    np.savez(OUT / "predictions.npz", files=data["files"], labels=labels, participants=groups,
             **{f"pred_{k}": v for k, v in predictions.items()}, **{f"d2_{k}": v for k, v in d2_all.items()})
    np.savez(OUT / "centers.npz", **saved_centers)
    for k in args.methods:
        s = results["summary"][k]
        print(f"{k:12s} " + " ".join(f"{g}:{a:.3f}" for g, a in s["accuracy_per_participant"].items())
              + f"  mean {s['accuracy_mean']:.3f} +- {s['accuracy_std']:.3f}  pooled {s['pooled']['accuracy']:.3f}"
              f"  macro F1 {s['pooled']['macro_f1']:.3f}", flush=True)
    for name, t in paired.items():
        print(f"{name}: {t['only_first_correct']}/{t['only_second_correct']} p = {t['mcnemar_pvalue']:.2g}; "
              f"per participant {np.round(list(t['accuracy_difference_per_participant'].values()), 3).tolist()}")
    print(f"finished in {results['runtime']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
