# Project state

Last updated: 2026-12-03.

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

## BreizhCrops: to do

1. Read Collas et al. (ICASSP 2022) and write `docs/collas_protocol.md`: bands/features, how a
   parcel becomes a Gaussian, estimator, regions/splits, classes, center estimation, classifier,
   metrics, reported numbers. Mark unspecified points. Nothing is assumed yet.
2. Obtain BreizhCrops (official source and size to check), into `data/`.
3. Implement the loader and Gaussian estimation in `gaussian_classification/`, with tests.
4. Reproduce the paper's table, then define our own experiments.
