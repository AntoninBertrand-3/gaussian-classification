# Project state

Last updated: 2026-12-08.

## Origin (2026-12-03)

This repository was split off from fisher-rao, which was becoming overloaded. Decisions:

- applications go here; geometry stays in fisher-rao and is imported, never copied;
- fisher-rao's package was renamed `src` -> `fisher_rao` for this (fisher-rao commit 2680a3f),
  so that `pip install -e ../fisher-rao` exposes `fisher_rao.*` only;
- first application: BreizhCrops, to reproduce Collas et al. (ICASSP 2022), then our own experiments.

## Geometry available from fisher-rao (commit 2680a3f)

All in the metric of `../fisher-rao/docs/notation.md`.

- `fisher_rao.distance`: `dist2_dF` (Fisher-Rao distance, BFGS on the reduced skew problem J(K)
  from K = 0, local minimum), `dist2_d0` (cheap approximation d_0^2 = J(0)), `dist2_Fisher`
  (affine-invariant SPD distance, d_SPD^2 = sum log^2 eig), `dist2_delta_c`, `dist2_delta_perp`
  (directed triangle divergences of Collas et al., Corollaries 1 and 2, center first), `dist2_L2`.
- `fisher_rao.mean`: `geometric_mean_mvn` (Fisher-Rao Karcher mean; use `backtracking=True` on
  spread classes), `triangle_frechet_mean` (Frechet means of delta_c / delta_perp, analytic
  gradients, two starts, diagnostics), `geometric_mean` (SPD geometric mean), `frechet_mean`
  (generic, finite differences, slow), `arithmetic_mean`.
- `fisher_rao.mvn`: `exp_map_mvn`, `log_map_mvn` (stable for far endpoints since commit 6c2f31c),
  `fisher_norm2`.
- `fisher_rao.covariance`: `estimate_descriptors` (sample means and unbiased covariances of
  batches, SPD check, no regularization).

Reference documentation of the triangle divergences and their gradients:
`../fisher-rao/docs/triangle_divergences.md`.

## Prior result: UCI HAR (in fisher-rao, commit 6c2f31c)

`../fisher-rao/scripts/run_har_classification.py`, outputs `../fisher-rao/output/har_classification.*`.
Windows of 128 samples of total_acc and body_gyro (n = 6) as MVNs, nearest class center, official
split (9 test subjects, 2947 windows). Numerical observation on this split:

| method | accuracy | macro F1 |
|---|---|---|
| delta_c | 0.787 | 0.782 |
| delta_perp | 0.778 | 0.774 |
| d_F (Karcher centers) | 0.776 | 0.771 |
| covariance only (SPD) | 0.668 | 0.669 |
| mean only (Euclidean) | 0.549 | 0.533 |

delta_c vs d_F: 100 vs 69 discordant windows (McNemar p = 0.02, optimistic since windows are
correlated); better on only 5 of 9 subjects. No superiority claimed.
Lessons: 9 channels give nearly singular covariances (total_acc - body_acc ~ constant gravity);
Karcher means of spread classes need backtracking; d_F evaluations dominate the cost
(~7 ms each at n = 6).

## BreizhCrops

Done (2026-12-03): paper read, protocol written in `docs/collas_protocol.md`, with the code
sources (pyCovariance c3f3bd7, BreizhCrops 6de796e). Key facts:

- L1C 2017, 13 bands, 45 dates drawn at random by BreizhCrops' default transform (unseeded);
- official split train frh01+frh02+frh03 = 485 649, test frh04 = 122 614: matches the paper
  exactly (checked on the index files);
- test set has 2 sunflower and 11 nut parcels: AA is fragile;
- pyCovariance divergences are 2x the paper's (complex-Gaussian metric): no effect on the
  classification; center first in both mean and prediction;
- the paper's SCM uses 1/n; fisher-rao's `estimate_descriptors` used 1/(n-1) only. Since
  2026-12-04 it takes `ddof` (0 = paper's 1/n, 1 = default 1/(n-1)); fisher-rao commit 3e9034a,
  tests pass (78).

In progress (2026-12-03):

- Download done (2026-12-04): frh01-04 H5 in `data/breizhcrops/2017/L1C/`, sizes equal to
  BreizhCrops' FILESIZES (`python -m scripts.download_breizhcrops`, log in
  `output/download_breizhcrops.log`).
  `belle-ile` (1 341 parcels, subset of frh04) is also in `data/` for development.
- Loader `gaussian_classification/breizhcrops.py` + `test/test_breizhcrops.py` (pass).
  H5 columns are in raw order B1, B10, B11, B12, B2..B9, QA10, QA20, QA60, doa (checked);
  the official transform uses other band names but the same 13 columns.
- Exploration `python -m scripts.explore_breizhcrops` (figures + summary.json in
  `output/explore_breizhcrops/`), run so far on belle-ile only. First observations there:
  55 % of observations QA60-flagged (clouds kept by the paper); Sigma_hat SPD with
  log10 condition ~5.6; band correlations similar across classes (cloud-driven? unverified);
  series of 50 or 101 dates.
  Run on frh01-04 (2026-12-04, 300 parcels per class and region, seed 0): class counts match
  the official split; 67 % of observations QA60-flagged; 8 468 sampled Sigma_hat all SPD, log10
  condition median 5.4 (max 6.2). Series have either ~50 or ~100 dates (all parcels share the
  ~50-date calendar, some get ~50 more; orbit overlap? unverified). Share of ~50-date parcels:
  ~39 % frh01, ~26 % frh02, ~28 % frh03, ~61 % frh04 (test): a train/test shift in how many
  dates the 45 are drawn from.
  Next: compare clear-only vs all-date Sigma_hat.

To do:

1. Implement the loader (default-transform equivalent, seeded) and Gaussian estimation in
   `gaussian_classification/`, with tests.
2. Reproduce Table 1 (several seeds for the date draw), then define our own experiments.

## Wheat disease (ICPR 2026 Kaggle, task 1) -- 2026-12-07

Candidate second dataset, found through spdnet-datasets
(`src/spdnet_datasets/hyperspectral/kaggle_wheat.py`). Downloaded with
`python -m scripts.download_wheat_disease` into `data/wheat_disease/Kaggle_Prepared/`
(Kaggle competition `beyond-visible-spectrum-ai-for-agriculture-2026`, rules accepted; Kaggle
token in `~/.kaggle/access_token`). Archive 200 MB, 277 MB extracted, 2 700 files; SHA-256 and
per-folder counts in `output/download_wheat_disease.json` (no checksum published).
train/{HS,MS,RGB}: 600 patches each, Health/Other/Rust 200 each (checked from file names);
val/{HS,MS,RGB}: 300 unlabelled patches (competition submission).
Per spdnet-datasets (unverified by us): HS patches 32x32, 125 or 126 bands uint16; their
loader drops band 126 and noisy bands to p = 107; 23 train patches are all zero; no plot/flight
information, so no grouped split is possible.
Checked on the data (2026-12-07): 489 patches with 125 bands, 111 with 126; 23 all-zero
(Health 9, Other 14) and 2 with < 2p valid pixels (96, 162) are excluded: 575 kept
(Health 191, Other 184, Rust 200). Band window of spdnet-datasets 9900979 (first 125 bands,
drop 8 first and 10 last, p = 107). Sigma_hat (1/n) all SPD, log10 condition median 7.2, max 9.1.
Loader `gaussian_classification/wheat_disease.py`, classifier/folds/metrics
`gaussian_classification/classification.py`, tests pass (9).

First classification (2026-12-07), `python -m scripts.run_wheat_classification`, outputs in
`output/run_wheat_classification/` (results.json, predictions.npz, log.txt, fisher_rao.diff):
nearest Frechet center, center first, centers by `fisher_rao.mean.riemannian_frechet_mean`
(new, analytic gradients, uncommitted on top of fisher-rao 3e9034a, diff saved; committed
unchanged as fisher-rao 91a11ee on 2026-12-08, mean.py diff checked identical for both runs), start =
arithmetic mean, **capped at 50 iterations**: none of the 45 centers reached tol = 1e-6.
Stratified 5-fold, seed 0, 575 patches; 66 min on this laptop. Numerical observation:

| method | acc. mean +- std (5 folds) | macro F1 | out-of-fold recall H/O/R | center grad norm median H/O/R |
|---|---|---|---|---|
| d_0 | 0.614 +- 0.047 | 0.603 | 0.32 / 0.76 / 0.76 | 0.022 / 0.91 / 0.007 |
| delta_c | 0.633 +- 0.030 | 0.615 | 0.30 / 0.77 / 0.83 | 0.21 / 0.12 / 0.04 |
| delta_perp | 0.621 +- 0.054 | 0.617 | 0.37 / 0.75 / 0.75 | 0.19 / 0.94 / 0.16 |

Paired exact McNemar on the 575 out-of-fold predictions: d_0 vs delta_c 16/27 discordant
(p = 0.13), d_0 vs delta_perp 14/18 (p = 0.60), delta_c vs delta_perp 28/21 (p = 0.39):
no difference detected; p-values optimistic (patches of one plot may be correlated, no
grouping available). Health is mostly predicted as Rust (~50 % of Health) by all methods.
Open: effect of the 50-iteration cap (Other centers of d_0 and delta_perp far from
stationary), geometric-mean start, baselines (mean only, covariance only, Euclidean).

d_0 only, converged centers + Gamma dispersion rule (2026-12-07, **aborted after fold 0** at the
user's request during fold 1; partial log and fold-0-only results.json in
`output/run_wheat_d0_converged_gamma/`):
same folds (seed 0), tol 1e-2, max_iter 500; fold 0 centers converged in 57 / 109 / 45 iterations
(Health / Other / Rust). Fold 0, 115 test patches, numerical observation: nearest center with
converged centers 0.643 (identical to the 50-iteration centers); Gamma rule (per-class Gamma law of
d_0^2 to the center, fitted on the training samples, training priors) 0.522, i.e. -12 points.
Cause not analysed (hypothesis: in-sample d^2 too concentrated). Rule kept in
`gaussian_classification/classification.py` (fit_gamma_dispersion, predict_gamma_dispersion).

Summary in French (protocol, results, description of the class Gaussians): `docs/wheat_disease_summary.txt`
(2026-12-08; its section 3 statistics were computed ad hoc, no script yet).
