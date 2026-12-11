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

Mean-only / covariance-only baselines (2026-12-08), `python -m scripts.run_wheat_baselines`,
outputs in `output/run_wheat_baselines/`; same descriptors and folds as run 1 (checked), fisher-rao
91a11ee (only untracked egg-info, empty diff). 33 min. Numerical observation, 575 patches:

| method | acc. mean +- std (5 folds) | macro F1 | out-of-fold recall H/O/R |
|---|---|---|---|
| mean only, Euclidean | 0.527 +- 0.035 | 0.519 | 0.21 / 0.76 / 0.61 |
| mean only, Mahalanobis (pooled within-class cov. of mu) | 0.586 +- 0.060 | 0.589 | 0.48 / 0.66 / 0.61 |
| covariance only (d_0 with alpha = 0, i.e. d_SPD) | 0.586 +- 0.027 | 0.576 | 0.29 / 0.74 / 0.72 |
| d_0 (run 1) | 0.614 +- 0.047 | 0.603 | 0.32 / 0.76 / 0.76 |

McNemar (optimistic): cov_only vs d_0 31/47 (p = 0.09), mean_mahal vs d_0 82/98 (p = 0.26),
cov_only vs delta_c 28/55 (p = 0.004), mean_mahal vs cov_only 101/101: mean-only Mahalanobis and
covariance-only are right on largely different patches (both 236, at least one 438, d_0 353).
cov_only centers: riemannian_frechet_mean on N(0, Sigma_i), 50 iterations max, final Fisher grad
norm <= 4e-4 (3 of 15 flagged converged, 1 line-search failure at 2e-6), center means exactly 0.
`fisher_rao.mean.geometric_mean` (fixed point, unit step) does NOT converge on these classes
(grad norm 5.6 -> 6.2 over 30 iterations) and reports nothing: check HAR's cov_only result.

Ridge test, d_0 only, fold 0 only (2026-12-08, exploratory, no selection), `python -m
scripts.run_wheat_ridge --eps E --fold 0`, outputs `output/run_wheat_ridge/`. Every covariance
(train and test) -> Sigma + eps tr(Sigma)/p I, centers recomputed as run 1 (50 it). 115 test patches:

| eps | log10 cond median | accuracy | recall H/O/R | changed / gained / lost vs eps = 0 |
|---|---|---|---|---|
| 0 (run 1) | 7.2 | 0.643 | 0.28 / 0.81 / 0.85 | - |
| 1e-5 | 6.8 | 0.643 | 0.28 / 0.78 / 0.88 | 4 / 2 / 2 |
| 1e-4 | 6.0 | 0.600 | 0.33 / 0.78 / 0.70 | 19 / 7 / 12 |
| 1e-3 | 5.0 | 0.470 | 0.26 / 0.67 / 0.50 | 46 / 11 / 31 |
| 1e-2 | 4.0 | 0.461 | 0.28 / 0.64 / 0.48 | 48 / 11 / 32 |

Numerical observation: ridge never helps d_0 here and hurts as soon as it reaches the small
eigenvalues (Rust recall first); the low-variance directions seem informative, not noise
(heuristic). Ridge track dropped for now.

Second split seed (2026-12-08): run 1 repeated with `--seed 1` (one process per method, outputs in
`output/run_wheat_classification_seed1/{d0,c,perp}/`, fisher-rao 91a11ee), 18 min. Numerical
observation, 575 patches, 5 folds:

| method | acc. seed 0 | acc. seed 1 (mean +- std) | recall H/O/R seed 1 | Gamma rule seed 1 | same prediction in both seeds |
|---|---|---|---|---|---|
| d_0 | 0.614 | 0.633 +- 0.030 | 0.34 / 0.77 / 0.79 | 0.523 | 93.9 % |
| delta_c | 0.633 | 0.633 +- 0.034 | 0.32 / 0.77 / 0.80 | 0.536 | 94.4 % |
| delta_perp | 0.621 | 0.617 +- 0.025 | 0.35 / 0.76 / 0.74 | 0.518 | 93.4 % |

McNemar seed 1: d_0 vs delta_c 24/24 (p = 1), d_0 vs delta_perp 22/13 (p = 0.18), delta_c vs
delta_perp 28/19 (p = 0.24). The d_0 - delta_c gap of seed 0 (-1.9 points) vanishes with seed 1:
the split alone moves d_0 by 1.9 points (353 -> 364 correct). No ranking between the three.
Gamma rule below nearest center on all 15 folds of seed 1 (-4 to -17 points).

## Rice seeds HSI (Zenodo 3241923, Fabiyi et al., IEEE Access 2020) -- 2026-12-09

Data: first 10 species of `index.csv` (BC15, CT286, CH12, NepCoTien, NepThomBacHai, AH1000,
HaPhat28, KhangDan18, LocTroi183, LTH35), 2 bundles x 48 kernels each = 20 ENVI cubes
(256 bands, 383-1006 nm, 12-bit counts) + the 3 batch dark cubes. Downloaded by
`python -m scripts.download_rice_seeds` (HTTP range reads of the 17.3 GB zip, CRC-32 checked;
manifest with SHA-256 in `output/download_rice_seeds.json`, 48 files, 3.33 GB). Two earlier
attempts stopped (Zenodo IncompleteRead before retries were added; then the process was killed by
Claude Code for low system memory); logs `output/download_rice_seeds_attempt{1,2}.log`.

Loader `gaussian_classification/rice_seeds.py`. Segmentation fix (2026-12-09): 9 of the 20 cubes
contain non-kernel objects (paper label against the right border, thin bright vertical lines near
the left border). Components whose bounding box exceeds MAX_EXTENT = 80 px are now discarded;
kernel boxes are <= 55 x 30, rejected objects >= 87 rows high; all 20 cubes give exactly 48
kernels (checked on these 10 species only). Kernels have 164-644 pixels (median 411).

Protocol (`python -m scripts.run_rice_classification`): one N(mu, Sigma) per kernel (1/n
covariance, bands averaged in groups of --bin-width), kernels with < 2p pixels excluded; split
grouped by bundle (fold b tests on bundle b + 1, trains on the other: train and test never share
an image); centers = Frechet means of the method, center first (riemannian_frechet_mean, start
arithmetic mean, tol 1e-6); decision argmin_k dist2(center_k, P). Uncertainty: bootstrap over the
20 cubes of the per-cube accuracy (paired between methods), 10 000 resamples, seed 0 (ad hoc
computation, not in a script yet). fisher-rao 91a11ee for every run (only untracked egg-info,
empty diff).

**Batch confound (main caveat).** Species and acquisition batch are partly confounded: the only two
cubes of batch `20170203` are KhangDan18-01 and NepThomBacHai-02 (other bundles in `20170111`).
Their spectralon tile is ~20 % darker (764 vs ~940 counts at band 30) and, unlike the 18 others,
not saturated. On raw counts every method predicts each of these species as the other (delta_c,
p = 128: KhangDan18-01 48/48 -> NepThomBacHai; NepThomBacHai-02 34/48 -> KhangDan18); recall
KhangDan18 0.00, NepThomBacHai 0.02-0.08 in every raw run. All raw-count numbers below include this.

Raw counts, all bands (numerical observation, this split only):

| p (bin width) | kernels | max_iter | d_0 | delta_c | delta_perp | runtime | output |
|---|---|---|---|---|---|---|---|
| 128 (2) | 929 (31 < 2p) | 50 | 0.459 | 0.482 | 0.465 | 22 min | `output/run_rice_classification/` |
| 64 (4) | 960 | 50 (d_0 also 300) | 0.466 | 0.478 | 0.459 | 2.5 + 3 min | `output/run_rice_p64/`, `output/run_rice_p64_d0_300/` |
| 32 (8) | 960 | 300 | 0.439 | 0.492 | 0.443 | 41 s | `output/run_rice_p32/` |

Pooled accuracy over the two folds (~460-480 test kernels per fold). Per fold: p = 128 d_0
.448/.469, c .454/.510, perp .450/.480; p = 64 d_0 .454/.477, c .438/.519, perp .433/.485;
p = 32 d_0 .423/.454, c .452/.531, perp .415/.471. On the 929 kernels common to the three runs:
p = 128 .459/.482/.465, p = 64 .463/.475/.459, p = 32 .436/.487/.442 (d_0/c/perp).

Paired per-cube differences (bootstrap 95 % CI over 20 cubes):
- p = 128: c - d_0 +2.5 [-0.5, +5.5]; c - perp +2.1 [-1.8, +6.4]; perp - d_0 +0.3 [-1.7, +2.3].
- p = 64 (d_0 with 300 it): c - d_0 +1.3 [-1.2, +3.9]; perp - d_0 -0.6 [-3.0, +1.5]; c - perp +1.9 [-0.9, +4.8].
- p = 32: c - d_0 +5.3 [+2.7, +8.1]; c - perp +4.9 [+1.8, +8.0]; perp - d_0 +0.4 [-1.8, +2.5].

Reading: delta_c is stable across p (0.475-0.492), d_0 and delta_perp drop 2-3 points at p = 32.
The p = 32 intervals excluding 0 are 2 of 9 comparisons, with a crude 20-cube bootstrap (2 cubes per
species) and under the batch confound: a signal to check, not an established superiority.

Center convergence: p = 128, 50 it: d_0 CH12 (fold 0, |grad| 9.6e-2) and LocTroi183 (fold 1,
2.5e-2) far from stationary, several delta_perp centers stopped at 3e-6 to 1.3e-3, delta_c all but
one converged. p = 64, 50 it: 13/20 d_0 centers not converged (|grad| up to 0.11); with 300 it 15/20
converge (26-270 it; NepCoTien fold 0 still 3.6e-2, LocTroi183 1.7e-2) and NO prediction changes
(0/960). p = 32, 300 it: d_0 19/20 (worst 1.1e-3), delta_c and delta_perp 20/20.

Radiometric calibration (code done, run incomplete). `load_descriptors(calibrate=True,
drop_bands=...)`: reflectance (x - dark) / (white - dark) per band and sample, dark = mean over
lines of the batch `black.raw` (~210 counts, stable), white = mean of the tile rows (TILE_EDGE = 8
rows cut at each end). The tile saturates (4095) in bands 89-133 of 18/20 cubes: those bands must
be dropped (SATURATED_BANDS = (88, 134), checked: the loader refuses a saturated kept band). Run
`--calibrate --drop-bands 88 134` (p = 105, 955 kernels, log10 cond 4.6-5.5) stopped by the user
during fold 1: fold 0 d_0 .553, delta_c .577, delta_perp .562; fold 1 d_0 .542
(`output/run_rice_calibrated/`). Correction 2026-12-11: the run in fact finished (log 'finished in
530 s', complete results.json and predictions.npz dated 2026-12-09 13:09): fold 1 c .575, perp .538;
pooled d_0 .548, delta_c .576, delta_perp .550. Not comparable yet:
kernel set and bands differ from the raw runs; the raw control `--drop-bands 88 134` never ran.

d_F on this data: not feasible as is. `dist2_dF` at p = 128 (BFGS over 8128 skew parameters, tol
1e-10) did not finish one center-to-kernel distance in > 10 min (stopped), so prediction alone
would take > 66 days; `fisher_rao.mean.geometric_mean_mvn` (Karcher mean for d_F, Riemannian
gradient descent with warm-started log_map_mvn) needs 48 such logs per class and iteration.
Cost at p = 32 (496 skew parameters) not measured yet.

p = 256 (no binning) not run: only 106/960 kernels have >= 2p = 512 pixels (8 species with none);
>= 257 (bare SPD) keeps 925 but with n barely above p.

Mean-only / covariance-only baselines (2026-12-09), `python -m scripts.run_rice_baselines
--bin-width B --reference <run>`, outputs `output/run_rice_baselines_p{32,64,128}/`; same
descriptors (stems checked) and bundle split as the reference runs above (p = 32: run_rice_p32,
p = 64: run_rice_p64, p = 128: run_rice_classification), raw counts. Definitions as the wheat
baselines: mean_euclid, mean_mahal (pooled within-class covariance W of the kernel means, training
bundle, N - K, no regularization; log10 cond W 7.4 / 8.1 / 8.3 at p = 32 / 64 / 128), cov_only
(SPD Karcher mean = d_0 center of N(0, Sigma_i), 300 it max, 20/20 converged at every p, center
means exactly 0; prediction d_SPD). CI = per-cube paired bootstrap now computed in the script.
12 s / 29 s / 191 s. Numerical observation, this split only, pooled accuracy:

| p | mean_euclid | mean_mahal | cov_only | d_0 | delta_c | delta_perp |
|---|---|---|---|---|---|---|
| 32 | 0.208 | 0.667 | 0.495 | 0.439 | 0.492 | 0.443 |
| 64 | 0.208 | 0.686 | 0.503 | 0.466 | 0.478 | 0.459 |
| 128 | 0.210 | 0.663 | 0.493 | 0.459 | 0.482 | 0.465 |

mean_mahal - d_0: +22.8 [+14.9, +30.8] (p = 32), +22.1 [+14.8, +29.3] (64), +20.2 [+13.1, +27.2]
(128) points, better on 16/20 cubes, worse on 1. mean_mahal - delta_c: +17.5 / +20.8 / +17.7, all CI
above +10. cov_only vs d_0 / delta_c / delta_perp: +0.2 to +5.6 points, every CI contains 0.
Recall mean_mahal: 0.60-0.96 on the 8 unconfounded species, 0.00 on KhangDan18 and NepThomBacHai
at every p. cov_only is the only method recognizing them in part (KhangDan18 0.35-0.40,
NepThomBacHai 0.10-0.20) but is weaker elsewhere.

Reading (heuristic, unverified): the full-Gaussian divergences weigh mean differences by each
kernel's pixel covariance Sigma_i (within-kernel spread), mean_mahal by the between-kernel
within-class spread of the means W, which is the variability that matters for classifying kernels;
on this data the second is far better. Mean-only Euclidean is near chance-level x2 (illumination
scale dominates raw counts). On wheat the same baselines gave mean_mahal 0.586 vs d_0 0.614, so the
reversal is data-dependent.

Open: calibrated comparison at p = 32/64/128 with the matching raw control (all six methods);
d_F cost at p = 32.

## HyperLeaf2024 (Kaggle, Laprade et al., CVPRW 2024) -- 2026-12-10

Data: labelled training leaves (train.csv) of Heerup (410) and Rembrandt (430), downloaded by
`python -m scripts.download_hyperleaf` into `data/hyperleaf/images/` (840 TIFFs, 5.82 GB, SHA-256
in `output/download_hyperleaf.json`; first attempt interrupted at 726 files by Kaggle 429 rate
limits, resumed 2026-12-10). Cubes uint16 (204 bands, 48 x 352), background 0 in every band.
Loader `gaussian_classification/hyperleaf.py` (+ `test/test_hyperleaf.py`): leaf = nonzero pixels,
pixels equal to 65535 in any band removed (median 1 % of a leaf, max 95 %), bands averaged by
`bin_width`, 1/n covariance, leaves with < 2p pixels excluded. No plot/field id: no grouped split.

Run 1 (`python -m scripts.run_hyperleaf_classification --bin-width 4 --out output/run_hyperleaf_p51`):
p = 51, 840 leaves (none excluded), log10 cond 5.7-7.6 (median 6.4); stratified 5-fold seed 0;
centers riemannian_frechet_mean, start arithmetic mean, max_iter 300, tol 1e-6; fisher-rao 91a11ee
(only untracked egg-info, empty diff). All 30 centers stationary to |grad| <= 1.9e-6 (3 d_0 centers
stopped by line-search failure at 1.2-1.9e-6). Wall time 8565 s, inflated by a concurrent p = 102
run (see below) and possibly sleep: runtimes not reliable. Numerical observation, this split only:

| method | acc. per fold | mean +- std | macro F1 | recall Heerup / Rembrandt |
|---|---|---|---|---|
| d_0 | .601 .583 .637 .631 .577 | 0.606 +- 0.024 | 0.605 | 0.578 / 0.633 |
| delta_c | .673 .631 .637 .643 .589 | 0.635 +- 0.027 | 0.635 | 0.654 / 0.616 |
| delta_perp | .595 .565 .601 .595 .554 | 0.582 +- 0.019 | 0.581 | 0.554 / 0.609 |

Exact McNemar on the 840 out-of-fold predictions: d_0 vs delta_c 13/37 (p = 9e-4), d_0 vs
delta_perp 25/5 (p = 3e-4), delta_c vs delta_perp 55/11 (p = 4e-8); optimistic (leaves of one plot
may be correlated). Order delta_c >= d_0 >= delta_perp on every fold (c - d_0: +7.1, +4.8, 0, +1.2,
+1.2 points). Accuracy by fertilizer level 0 / 0.5 / 1: d_0 .683/.533/.582, c .709/.583/.609,
perp .652/.483/.564.

p = 102 (`--bin-width 2`, `output/run_hyperleaf_p102/`): 833 leaves (7 Heerup with < 204 unsaturated
pixels excluded, so different folds); stopped by the user after ~2 h 10 without one center finished.

Second split seed (2026-12-10), `--seed 1 --out output/run_hyperleaf_p51_seed1`, same descriptors
(ids checked), fisher-rao 91a11ee (empty diff), 1333 s alone on the laptop. 30 centers stationary to
|grad| <= 2.7e-6 (3 d_0 centers stopped by line-search failure). Numerical observation:

| method | acc. per fold seed 1 | mean +- std | macro F1 | recall H / R | correct s0 / s1 | same prediction s0 vs s1 |
|---|---|---|---|---|---|---|
| d_0 | .685 .560 .690 .577 .536 | 0.610 +- 0.065 | 0.609 | 0.598 / 0.621 | 509 / 512 | 93.9 % |
| delta_c | .702 .601 .696 .607 .613 | 0.644 +- 0.045 | 0.644 | 0.668 / 0.621 | 533 / 541 | 93.8 % |
| delta_perp | .655 .565 .649 .554 .524 | 0.589 +- 0.053 | 0.589 | 0.578 / 0.600 | 489 / 495 | 94.5 % |

McNemar seed 1: d_0 vs delta_c 6/35 (p = 5e-6), d_0 vs delta_perp 24/7 (p = 3e-3), delta_c vs
delta_perp 52/6 (p = 3e-10). delta_c > d_0 on 5/5 folds (+0.6 to +7.7 points), delta_c > delta_perp
on 5/5, d_0 > delta_perp on 4/5. Unlike wheat, the delta_c - d_0 gap holds across both seeds
(+2.9 and +3.4 points pooled); still one dataset, two cultivars, ungrouped split.

Dimension (2026-12-10), seed 0, same 840 leaves and folds as run 1 (ids and folds checked),
`--bin-width 6` (p = 34, `output/run_hyperleaf_p34/`, 613 s) and `--bin-width 12` (p = 17,
`output/run_hyperleaf_p17/`, 108 s); fisher-rao 91a11ee, empty diff. All centers stationary
(|grad| <= 2.7e-6; 2 d_0 centers at p = 34 stopped by line-search failure). Numerical observation,
pooled accuracy (mean +- std over folds), McNemar counts only-first / only-second correct:

| p | log10 cond median | d_0 | delta_c | delta_perp | d_0 vs c | d_0 vs perp | c vs perp |
|---|---|---|---|---|---|---|---|
| 51 | 6.4 | 0.606 +- 0.024 | 0.635 +- 0.027 | 0.582 +- 0.019 | 13/37 | 25/5 | 55/11 |
| 34 | 6.3 | 0.612 +- 0.041 | 0.650 +- 0.041 | 0.590 +- 0.030 | 9/41 | 22/4 | 61/11 |
| 17 | 5.8 | 0.594 +- 0.042 | 0.617 +- 0.039 | 0.582 +- 0.029 | 18/37 | 12/2 | 47/18 |

Same order delta_c > d_0 > delta_perp at every p; best accuracies at p = 34; p = 17 loses 1-3 points
and narrows the gaps (c - d_0 per fold at p = 17: +4.2, +3.6, -1.8, +4.2, +1.2).

Kvium (350) and Sheriff (400) downloaded 2026-12-10 (`--cultivars Heerup Kvium Rembrandt Sheriff`):
all 1590 labelled leaves on disk, every cube 6 927 522 bytes, manifest rewritten for the four
cultivars (11.01 GB, file list = train.csv). Two interruptions: process stopped by Claude Code for
low system memory (one truncated cube deleted), then an HTTP read stalled on a 0-byte file for
9 min (process killed, file deleted); the script has no request timeout.

Kvium vs Sheriff, p = 51, seed 0 (2026-12-10, `--cultivars Kvium Sheriff --bin-width 4 --out
output/run_hyperleaf_kvium_sheriff_p51`): 750 leaves (350 / 400, none excluded; saturated pixel share
median 1.2 %, max 40 %; log10 cond 5.4-6.8). **Stopped by the user after fold 0** (partial
results.json, no predictions.npz). Fold 0, ~150 test leaves: d_0 0.627, delta_c 0.733, delta_perp 0.627.

Pairwise, fold 0 only (2026-12-10): `--folds` option added to the run script (summary and McNemar
then cover the tested leaves only). p = 51, seed 0, stratified 5-fold of each pair, fold 0
(150-166 test leaves), outputs `output/run_hyperleaf_<a>_<b>_p51_fold0/`. Numerical observation, one
fold, no usable uncertainty:

| pair | d_0 | delta_c | delta_perp | McNemar d_0 / c |
|---|---|---|---|---|
| Heerup / Kvium | 0.559 | 0.586 | 0.572 | 3 / 7 |
| Heerup / Sheriff | 0.753 | 0.790 | 0.759 | 1 / 7 |
| Rembrandt / Kvium | 0.558 | 0.558 | 0.551 | 0 / 0 |
| Rembrandt / Sheriff | 0.807 | 0.819 | 0.795 | 1 / 3 |

Kvium is hard to separate from Heerup and Rembrandt (~0.56), Sheriff is not (0.75-0.82). Warnings:
Rembrandt / Sheriff delta_c Sheriff center hit max_iter 300 at |grad| 3.4e-5 (not stationary to tol);
Rembrandt / Kvium `log.txt` stops at 17:14 mid-run while results.json / predictions.npz are complete
(21:12): convergence trace of 3 centers missing (cause unverified, probably laptop sleep).

Rembrandt vs Sheriff, 5 folds (2026-12-10, `--cultivars Rembrandt Sheriff --bin-width 4 --max-iter
500 --out output/run_hyperleaf_rembrandt_sheriff_p51`): 830 leaves, p = 51, seed 0, 1654 s. max_iter
raised 300 -> 500 because the delta_c Sheriff center needs 298-480 iterations (all reach |grad| <= 1e-6
now); fold 0 predictions identical to the fold-0-only run (only the delta_c Sheriff distances move).
2 d_0 Rembrandt centers stopped by line-search failure (|grad| 1.2-1.3e-6). Numerical observation:

| method | acc. per fold | mean +- std | macro F1 | recall Rembrandt / Sheriff |
|---|---|---|---|---|
| d_0 | .807 .669 .729 .627 .747 | 0.716 +- 0.063 | 0.716 | 0.693 / 0.740 |
| delta_c | .819 .717 .735 .717 .753 | 0.748 +- 0.038 | 0.748 | 0.726 / 0.772 |
| delta_perp | .795 .675 .735 .596 .705 | 0.701 +- 0.066 | 0.701 | 0.693 / 0.710 |

McNemar (optimistic): d_0 vs c 11/38 (p = 1e-4), d_0 vs perp 20/8 (p = 0.04), c vs perp 57/18
(p = 7e-6). delta_c >= d_0 on 5/5 folds (+0.6 to +9.0 points); fold 0 (0.81) was the easiest fold.

Mean-only / covariance-only baselines (2026-12-10), new script `scripts/run_hyperleaf_baselines.py`
(definitions of the wheat / rice baselines: mean_euclid, mean_mahal with pooled within-class
covariance W of the leaf means on the training fold, N - K, no regularization; cov_only = SPD Karcher
mean = d_0 center of N(0, Sigma_i), max_iter 500, prediction d_SPD). Same descriptors and folds as the
reference run (ids, labels checked, folds read from its predictions.npz); fisher-rao 91a11ee, empty
diff. All cov_only centers converged (|grad| <= 1e-6, ~25 it). Numerical observation, pooled accuracy:

| pair (reference) | mean_euclid | mean_mahal | cov_only | d_0 | delta_c | delta_perp |
|---|---|---|---|---|---|---|
| Rembrandt / Sheriff (`run_hyperleaf_rembrandt_sheriff_p51`) | 0.682 | **0.990** | 0.707 | 0.716 | 0.748 | 0.701 |
| Heerup / Rembrandt (`run_hyperleaf_p51`) | 0.549 | **0.840** | 0.567 | 0.606 | 0.635 | 0.582 |

Rembrandt / Sheriff mean_mahal per fold .988-.994 (log10 cond W 7.4); McNemar mean_mahal vs delta_c
203/2. Heerup / Rembrandt mean_mahal per fold .786-.887. cov_only vs delta_c 33/67 (p = 9e-4) on
R / S; cov_only ~ d_0 ~ delta_perp. So the Gaussian methods, which measure mean differences in the
leaf's own pixel covariance, are far below a supervised linear discriminant on the leaf means
(between-leaf scatter W). Heuristic reading, unverified: the cultivar signal lies in directions of
small leaf-to-leaf variance that the pixel covariance does not single out; a cultivar / acquisition
confound (plots imaged separately) cannot be excluded without plot or date metadata.

4 cultivars, fold 0 only (2026-12-10, `--cultivars Heerup Kvium Rembrandt Sheriff --bin-width 4
--folds 0 --out output/run_hyperleaf_4cultivars_p51_fold0`): 1590 leaves (410 / 350 / 430 / 400, none
excluded), p = 51, seed 0, 318 test leaves, 589 s. All 12 centers to |grad| <= 1e-6 except d_0 Heerup
(line-search failure at 1.9e-6). Numerical observation, one fold (chance 0.25):

| method | accuracy | macro F1 | recall Heerup / Kvium / Rembrandt / Sheriff |
|---|---|---|---|
| d_0 | 0.381 | 0.359 | 0.110 / 0.643 / 0.407 / 0.400 |
| delta_c | 0.450 | 0.444 | 0.268 / 0.614 / 0.395 / 0.550 |
| delta_perp | 0.377 | 0.351 | 0.085 / 0.643 / 0.430 / 0.388 |

McNemar (optimistic): d_0 vs c 6/28 (p = 2e-4), d_0 vs perp 6/5, c vs perp 32/9 (p = 4e-4). Many leaves
are predicted Kvium (145/318 for d_0); Heerup is mostly absorbed by Kvium. log.txt copied from the
console capture (the script logs only through stdout redirection).

Open: baselines on the other pairs and 4 cultivars; why mean_mahal wins (LDA on leaf means, acquisition confound?); Kvium vs Sheriff folds 1-4; 4-cultivar folds 1-4;
p = 102 cost.

## CI4R-MULTI3 micro-Doppler (Gurbuz lab, 77 GHz) -- 2026-12-10

Found through spdnet-datasets (`src/spdnet_datasets/radar_microdoppler/ci4r.py`, also dopnet.py,
mvdoppler.py not yet read). Source https://github.com/ci4r/CI4R-Activity-Recognition-datasets, no
licence stated. `python -m scripts.download_ci4r --sensor 77GHz`: 653 PNG spectrograms from the public
GCS bucket `cross-frequency_dataset` into `data/ci4r/11_class_activity_data/77GHz/<class>/`, 150 MB,
every MD5 equal to the bucket listing, manifest `output/download_ci4r_77GHz.json` (size, MD5, SHA-256).
Only rendered images exist (jet colour map, no axes, no physical scale), 804 x 1475 (Doppler x time).

Loader `gaussian_classification/ci4r.py` (+ `test/test_ci4r.py`): jet inverted by nearest entry of
matplotlib's 256-entry table (entries 28-32 share one uint8 colour: error <= 2/255 there), rows flipped,
central `band` of the Doppler rows averaged into p bins, N(mu, Sigma) of the T = 1475 time columns,
1/T covariance (columns strongly correlated: effective n << T). Exact duplicates (MD5) dropped (7
"(copy)" files); recordings with a constant bin excluded (1: Crawl/04110014_1574698309, participant 14).
Participant = characters 7-8 of the file name, 00 merged into 14 (spdnet-datasets convention,
undocumented by the source). Checked by us: code 00 = 9 Towards recordings of 2019-11-25, code 14 =
same date and no Towards, so the merge is plausible; 4 participants (10: 116, 14: 96, 29: 221, 30: 212
recordings after exclusions), each with all 11 classes; 29 and 30 recorded on two dates each.

Run (`python -m scripts.run_ci4r_classification --out output/run_ci4r_p64`): band 0.5, p = 64, 645
recordings, log10 cond 4.1-8.0 (median 5.4); leave one participant out; d0 / c / perp / cov_only centers
riemannian_frechet_mean, start arithmetic mean, max_iter 500, tol 1e-6, all 176 centers converged
(|grad| <= 1e-6, 5-25 it, ~1 s each); mean_mahal log10 cond W 5.8; fisher-rao 91a11ee (only untracked
egg-info, empty diff); 254 s. Numerical observation, this split only, chance 0.09:

| method | participant 10 / 14 / 29 / 30 | mean +- std | pooled | macro F1 |
|---|---|---|---|---|
| d_0 | .414 .667 .529 .759 | 0.592 +- 0.132 | 0.605 | 0.603 |
| delta_c | .414 .667 .525 .764 | 0.592 +- 0.134 | 0.605 | 0.603 |
| delta_perp | .422 .667 .525 .759 | 0.593 +- 0.129 | 0.605 | 0.603 |
| mean_euclid | .509 .583 .561 .538 | 0.548 +- 0.028 | 0.547 | 0.538 |
| mean_mahal | .526 .552 .502 .618 | 0.550 +- 0.043 | 0.552 | 0.551 |
| cov_only | .431 .667 .511 .759 | 0.592 +- 0.128 | 0.602 | 0.600 |

d_0, delta_c, delta_perp and cov_only are practically the same classifier here (McNemar 2/2, 1/1,
2/2; vs cov_only 7/5): the covariance term dominates, the mean adds nothing. Gaussian methods vs
mean-only: pooled McNemar d_0 vs mean_euclid 95/58 (p = 0.004, optimistic), but per participant the
sign changes (d_0 - mean_euclid: -9.5, +8.3, -3.2, +22.2 points): no grouped evidence of an advantage
with 4 participants. Recall: Away ~1.0 for all; Bend and Toes ~0.22 for the Gaussian methods; mean
methods better on Bend / Crawl, Gaussian ones on Kneel / Pick / Towards. Unlike HyperLeaf, mean_mahal
does not dominate.

Open: band and p sensitivity; xethru / 24 GHz sensors (xethru needs a regularized estimator per
spdnet-datasets); Dop-NET and MVDoppler; why the mean term is negligible (ratio of the two terms of d_0).

## Results summary (2026-12-11)

`python -m scripts.make_results_summary` writes `output/results_summary.txt` (French): per dataset a
description of data and preprocessing, then per complete run the samples per class, train / test
sizes per fold, and per method accuracy, balanced accuracy, macro F1 and per-class recall as mean +-
std over folds (ddof = 0 everywhere; some earlier tables, e.g. wheat run 1, used ddof = 1, hence
slightly different stds), recomputed from predictions.npz; HAR read from ../fisher-rao/output.
Incomplete runs listed with fold 0 only.

## Rice p = 16 and Fisher-Rao d_F (2026-12-11)

Raw counts, all 256 bands averaged by 16 (p = 16), 960 kernels (none excluded), bundle split.
`run_rice_classification --bin-width 16 --max-iter 300 --out output/run_rice_p16` (29 s, all 60
centers converged), `run_rice_baselines --bin-width 16 --reference output/run_rice_p16` (11 s), then
new `scripts/run_rice_dF.py` (`--bin-width 16 --reference output/run_rice_p16 --baselines
output/run_rice_baselines_p16 --out output/run_rice_dF_p16`, 3069 s): d_F (dist2_dF, BFGS from K = 0,
local minimum) with (i) the d_0 centers of the reference run and (ii) Fisher-Rao Karcher centers
(geometric_mean_mvn, backtracking, tol 1e-6, max_iter 300): 20/20 centers with Karcher residual
<= 9.8e-7 (13-45 accepted steps, 28-112 s each); d_F prediction ~0.085 s per distance.
fisher-rao 91a11ee, empty diff. Numerical observation, this split only (pooled accuracy; per bundle):

| method | bundle 1 | bundle 2 | pooled | macro F1 |
|---|---|---|---|---|
| d_F, Karcher centers | .402 | .440 | 0.421 | 0.411 |
| d_F, d_0 centers | .398 | .444 | 0.421 | 0.410 |
| d_0 | .400 | .442 | 0.421 | 0.411 |
| delta_c | .435 | .487 | 0.461 | 0.454 |
| delta_perp | .402 | .454 | 0.428 | 0.421 |
| mean_euclid | .219 | .194 | 0.206 | 0.187 |
| mean_mahal | .625 | .573 | 0.599 | 0.570 |
| cov_only | .452 | .475 | 0.464 | 0.452 |

Per-cube paired bootstrap (20 cubes): d_F - d_0 -0.0 [-0.5, +0.5] points, 16 / 960 predictions
changed; d_F (d_0 centers) vs d_F (Karcher centers) 17 changed; d_F - delta_c -4.1 [-6.7, -1.6]
(better on 5 cubes, worse on 13); d_F - delta_perp -0.7 [-1.8, +0.6]; d_F - cov_only -4.3 [-13.9,
+4.1]; d_F - mean_mahal -17.8 [-24.7, -11.0]. So on rice at p = 16, d_0 is a faithful proxy of d_F
for classification (same accuracy, 1.7 % of predictions differ), and delta_c beats both (signal on
one dataset, one dimension, crude 20-cube bootstrap, under the batch confound). Going from p = 32 to
16 loses 2-7 points for every method; order unchanged.

HyperLeaf Heerup / Rembrandt p = 12 (`--bin-width 17 --max-iter 500 --out output/run_hyperleaf_p12`,
2026-12-11, 43 s): 840 leaves, log10 cond 4.5-6.0 (median 5.1), same seed-0 folds; all centers
converged. d_0 0.596 +- 0.036 (.577 .583 .661 .607 .554), delta_c 0.619 +- 0.030 (.595 .625 .637 .661
.577), delta_perp 0.586 +- 0.025; McNemar d_0 vs c 12/31 (p = 0.005), c vs perp 41/13. The chained
baselines and d_F runs were stopped by Claude Code for low system memory while the baselines were
loading (empty log, no output): not run yet (`run_hyperleaf_p12_baselines/` holds only that log).
Update (2026-12-11): baselines rerun since (`output/run_hyperleaf_p12_baselines/`): mean_euclid
0.531 +- 0.040, mean_mahal 0.714 +- 0.022, cov_only 0.600 +- 0.025 (ddof = 0). d_F
(`scripts/run_hyperleaf_dF.py`, `output/run_hyperleaf_dF_p12/`): fold 0 only, d_F with d_0 centers
0.577 (d_0 on that fold: 0.577); Karcher-center d_F not run. Both added to `output/results_summary.txt`.

Wheat seed-1 outputs (`output/run_wheat_classification_seed1/`) deleted at the user's request
(2026-12-11, recoverable from commit 2bc3585); the seed-1 numbers above stay as a record.
