"""
Mean-only and covariance-only baselines on the rice seed kernels, same descriptors and split as a
reference run of scripts.run_rice_classification (same --bin-width, raw counts, all bands), compared
paired with its predictions (d_0, delta_c, delta_perp).

Methods, all nearest class center, split grouped by bundle (fold b tests on bundle b + 1):
- mean_euclid: center = arithmetic mean of the kernel means mu_i, squared Euclidean distance.
- mean_mahal: same centers, Mahalanobis distance with the pooled within-class covariance W of the
  kernel means (training fold only, denominator N_train - K); affine invariant like d_0.
- cov_only: d_0 with every mean set to 0. Center = d_0 Frechet mean of the N(0, Sigma_i) by
  fisher_rao.mean.riemannian_frechet_mean (its mean stays 0, recorded), i.e. the SPD Karcher mean
  of the class covariances; prediction with d_SPD^2 (fisher_rao.distance.dist2_Fisher) = 2 d_0^2 at
  equal means, same argmin.

Uncertainty: per-cube accuracy (20 cubes = species x bundle), paired differences between methods,
95 % percentile bootstrap over cubes (N_BOOT resamples, seed BOOT_SEED). Cubes, not kernels, are
resampled because kernels of one cube share an image and its illumination.

Run from the repository root:
    python -u -m scripts.run_rice_baselines --bin-width 8 --reference output/run_rice_p32
Outputs in --out (default output/run_rice_baselines_p<p>/): results.json, predictions.npz.
"""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
from fisher_rao.distance import dist2_Fisher
from fisher_rao.mean import riemannian_frechet_mean

from gaussian_classification.classification import classification_metrics
from gaussian_classification.rice_seeds import load_descriptors
from scripts.run_rice_classification import DATA, FISHER_RAO
from scripts.run_wheat_classification import git_provenance

METHODS = ("mean_euclid", "mean_mahal", "cov_only")
REFERENCE_METHODS = ("d0", "c", "perp")
N_BOOT, BOOT_SEED = 10_000, 0


def cube_bootstrap(correct_a: np.ndarray, correct_b: np.ndarray, cubes: np.ndarray) -> dict:
    """
    Paired difference of per-cube accuracies between two classifiers, with a cube bootstrap CI.

    Parameters
    ----------
    correct_a, correct_b : ndarray
        Boolean correctness of the two classifiers, shape (n,).
    cubes : ndarray
        Cube identifier of every sample, shape (n,).

    Returns
    -------
    dict
        'mean' difference of the per-cube accuracies (a - b), 'ci95' percentile interval,
        'cubes_better' / 'cubes_worse' / 'cubes_equal' counts for a.
    """
    names = np.unique(cubes)
    diff = np.array([correct_a[cubes == c].mean() - correct_b[cubes == c].mean() for c in names])
    rng = np.random.default_rng(BOOT_SEED)
    boot = diff[rng.integers(0, len(diff), size=(N_BOOT, len(diff)))].mean(axis=1)
    return dict(mean=float(diff.mean()), ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                cubes_better=int((diff > 0).sum()), cubes_worse=int((diff < 0).sum()),
                cubes_equal=int((diff == 0).sum()))


def main() -> None:
    """
    Run the three baselines on the two bundle folds and write the outputs.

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
                        help="output folder of the run_rice_classification run with the same --bin-width")
    parser.add_argument("--n-species", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    t0 = time.perf_counter()
    with open(DATA / "index.csv", newline="", encoding="utf-8") as f:
        species = list(dict.fromkeys(row["Species Full Name"] for row in csv.DictReader(f)))[:args.n_species]
    data = load_descriptors(DATA, species, bin_width=args.bin_width, ddof=0)
    mu, Sigma, labels, bundles = data["means"], data["covariances"], data["labels"], data["bundles"]
    K, p = len(species), mu.shape[1]
    out = args.out or Path(f"output/run_rice_baselines_p{p}")
    out.mkdir(parents=True, exist_ok=True)
    reference = np.load(args.reference / "predictions.npz")
    if not np.array_equal(reference["stems"], data["stems"]):
        raise ValueError(f"descriptors differ from the reference run {args.reference}")
    cubes = np.array([stem.rsplit("-k", 1)[0] for stem in data["stems"]])
    print(f"loaded {len(labels)} kernels, p = {p}, in {time.perf_counter() - t0:.0f} s", flush=True)

    d2 = {m: np.full((len(labels), K), np.nan) for m in METHODS}
    fold_results = []
    for fold, test_bundle in enumerate((1, 2)):
        test = bundles == test_bundle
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
            print(f"[fold {fold} cov_only {species[k]} N={len(S_k)}] {diag['message']}, {diag['n_iter']} it, "
                  f"|grad| {diag['grad_norm']:.2e}, {diag['runtime']:.1f} s", flush=True)
        d2["cov_only"][test] = [[dist2_Fisher(G, C) for G in centers] for C in Sigma[test]]
        fold_results.append(dict(
            fold=fold, test_bundle=test_bundle, n_train=int(train.sum()), n_test=int(test.sum()),
            log10_cond_W=float(np.log10(np.linalg.cond(W))),
            cov_only_centers=diagnostics, cov_only_time=time.perf_counter() - t,
            accuracy={m: float((d2[m][test].argmin(1) == labels[test]).mean()) for m in METHODS}))
        print(f"fold {fold}: " + ", ".join(f"{m} {a:.3f}" for m, a in fold_results[-1]["accuracy"].items()),
              flush=True)

    pred = {m: d2[m].argmin(axis=1) for m in METHODS}
    pred.update({m: reference[f"pred_{m}"] for m in REFERENCE_METHODS if f"pred_{m}" in reference})
    summary = {}
    for m, pr in pred.items():
        acc = [float((pr[bundles == b] == labels[bundles == b]).mean()) for b in (1, 2)]
        summary[m] = dict(accuracy_per_fold=acc, pooled=classification_metrics(labels, pr, K))
    names = list(pred)
    paired = {f"{a} - {b}": cube_bootstrap(pred[a] == labels, pred[b] == labels, cubes)
              for i, a in enumerate(names) for b in names[i + 1:]}

    results = dict(
        experiment="rice seeds HSI, mean-only and covariance-only baselines, split grouped by bundle",
        data=dict(source=str(DATA), species=species, n_kernels=len(labels),
                  class_counts=np.bincount(labels, minlength=K).tolist(),
                  excluded_short=data["excluded_short"], reference_run=str(args.reference)),
        preprocessing=f"as scripts.run_rice_classification --bin-width {args.bin_width}: raw counts, all "
                      f"256 bands averaged in groups of {args.bin_width} (p = {p}), 1/n covariances, "
                      "kernels with < 2p pixels excluded; descriptors identical to the reference (stems checked)",
        split=dict(kind="grouped by bundle: fold b tests on bundle b + 1, trains on the other bundle",
                   caveat="species and acquisition batch are partly confounded (batch 20170203 holds "
                          "only KhangDan18-01 and NepThomBacHai-02)"),
        methods=dict(
            mean_euclid="center = arithmetic mean of mu_i, squared Euclidean distance",
            mean_mahal="center = arithmetic mean of mu_i, Mahalanobis with pooled within-class "
                       "covariance of mu_i (training fold, denominator N - K), no regularization",
            cov_only="d_0 with means set to 0: center = riemannian_frechet_mean(0, Sigma_i, 'd0', "
                     f"max_iter={args.max_iter}, tol={args.tol}), start arithmetic mean; prediction "
                     "d_SPD^2 = dist2_Fisher = 2 d_0^2 at equal means",
            d0="reference run, d_0^2", c="reference run, delta_c^2", perp="reference run, delta_perp^2"),
        prediction="argmin_k dist2(center_k, P)",
        uncertainty=f"paired per-cube accuracy differences, percentile bootstrap over the 20 cubes, "
                    f"{N_BOOT} resamples, seed {BOOT_SEED}",
        fisher_rao=git_provenance(FISHER_RAO, out),
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        folds=fold_results, summary=summary, paired_cube_bootstrap=paired,
        runtime=time.perf_counter() - t0)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    np.savez(out / "predictions.npz", stems=data["stems"], labels=labels, bundles=bundles,
             **{f"d2_{m}": d2[m] for m in METHODS}, **{f"pred_{m}": pred[m] for m in METHODS})

    print(f"\np = {p}\nmethod       fold 0  fold 1  pooled  macro F1")
    for m, s in summary.items():
        print(f"{m:12s} {s['accuracy_per_fold'][0]:.3f}   {s['accuracy_per_fold'][1]:.3f}   "
              f"{s['pooled']['accuracy']:.3f}   {s['pooled']['macro_f1']:.3f}")
    for name, t in paired.items():
        print(f"{name}: {t['mean']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] "
              f"cubes +{t['cubes_better']}/-{t['cubes_worse']}/={t['cubes_equal']}")
    print(f"finished in {results['runtime']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
