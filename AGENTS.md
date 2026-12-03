# AGENTS.md

## Purpose

This repository applies the geometry of multivariate normal distributions (MVNs) to
classification. Each observation (a pixel or parcel time series, a sensor window, ...) is
described by a Gaussian P = N(mu, Sigma) and classified with a geometric distance or
divergence between Gaussians.

The geometry itself lives in the sibling repository **fisher-rao**
(https://github.com/AntoninBertrand-3/fisher-rao), installed as a package. This repository
holds everything downstream of it: dataset loading, preprocessing, Gaussian estimation,
classifiers, experiments and their results.

## Current objective

1. Reproduce the BreizhCrops experiments of Collas et al., *On the Use of Geodesic Triangles
   between Gaussian Distributions for Classification Problems*, ICASSP 2022,
   DOI 10.1109/ICASSP43922.2022.9747872, as faithfully as the paper allows.
2. Then run our own, cleanly specified experiments on BreizhCrops: Fisher-Rao distance d_F
   (and its approximation d_0) against the triangle divergences delta_c and delta_perp,
   mean only and covariance only.

Read `docs/state.md` before any substantial work: it records what has been decided and done.

---

# 1. Relationship with fisher-rao

- Install it in editable mode: `pip install -e ../fisher-rao`. Import as
  `from fisher_rao.distance import dist2_dF`.
- **Never copy geometry code** (distances, means, Exp/Log, SPD utilities) into this
  repository. A missing or faulty geometric function is added or fixed in fisher-rao, with
  tests there, and committed there.
- The canonical notation and Fisher metric are those of `../fisher-rao/docs/notation.md`:
  g((dmu, dSigma), (dmu', dSigma')) = dmu^T Sigma^{-1} dmu' + 1/2 Tr(Sigma^{-1} dSigma Sigma^{-1} dSigma').
  Do not silently change normalizations. If a paper uses another one, derive the conversion.
- Every result file records the fisher-rao commit hash used (`git -C ../fisher-rao rev-parse HEAD`)
  and whether its working tree was clean.

# 2. Reproduction discipline

When reproducing a published experiment:

- write down the paper's protocol exactly as stated (data, bands/features, Gaussian estimation,
  splits, centers/classifier, metrics, reported numbers), with section/table references;
- mark explicitly what the paper does not specify and the choice we made instead;
- list every deviation from the paper (optimizer, estimator denominator, preprocessing, ...);
- compare our numbers with the published ones in the same table, without tuning on the test set.

Do not call an alternative divergence "the Fisher-Rao distance". delta_c and delta_perp are
directed divergences (center first), not d_F.

# 3. Research-status discipline

Classify every claim as proved / literature-backed, derived and checked, numerical observation,
heuristic, or unverified. A higher accuracy on one split is a numerical observation, not a
general superiority. When comparing classifiers, state the test set, its size, and an
uncertainty that respects the data dependence (e.g. grouped by parcel, tile or region, not
i.i.d. tests on correlated samples).

Centers obtained by optimization (Karcher / Frechet means) are stationary points, not certified
global minima: record their diagnostics (objective, gradient norm, starts, iterations).

# 4. Code organization

- `gaussian_classification/`: stable, tested, reusable code of this repository (dataset loaders,
  Gaussian estimation from raw data, nearest-center classifier, metrics).
- `scripts/run_*.py`: experiments, run from the repository root with
  `python -m scripts.run_<name>`; outputs go to `output/`.
- `test/`: `unittest` tests, one `test_<module>.py` per module of `gaussian_classification/`.
- `docs/`: durable state (`state.md`), protocols, reproduction notes.
- `data/`: downloaded datasets, never versioned.

Keep data loading, Gaussian estimation, geometry and classification separate, so that methods
are compared on exactly the same descriptors and splits.

# 5. Code style

- NumPy-style docstring for every function, internal helpers included: one-line summary,
  `Parameters`, `Returns`, `Raises` when relevant, array shapes, SPD assumptions.
- Readability first. Few helper functions: inline thin wrappers; keep helpers that carry a real
  mathematical role or avoid recomputation.
- Type hints on signatures. Mathematical names (`mu`, `Sigma`) where they match the notation.
- Vectorize with NumPy; use structure-aware linear algebra (`solve`, `eigh`, Cholesky); no
  explicit inverses where a solve works; precompute what does not change inside a loop.
- Never assume a covariance is SPD: check it. No silent regularization; if regularization is
  needed, expose it as a parameter and record it in the outputs.

# 6. Reproducible experiments

Each experiment records: data source and version, split, preprocessing, Gaussian estimator,
methods and their exact definitions, optimizer settings and tolerances, seeds, fisher-rao commit,
metrics (accuracy, per-class recall, macro F1, confusion matrix), runtimes. Save machine-readable
results (JSON/CSV/NPZ) under `output/`; figures must be regenerable from them.

# 7. Testing

```bash
python -m unittest discover -s test -t .
```

Run the relevant tests after any change; add tests for new stable code. Do not weaken a tolerance
to make a test pass without understanding the failure.

# 8. Git discipline

Do not commit, push, rewrite history, create branches or delete user work unless asked.
Inspect `git status` before broad modifications. After substantial work, summarize the files
changed, tests and experiments run, and unresolved warnings.

# 9. Communication

Be precise and concise. State the tested domain of every numerical conclusion. When stuck,
report the exact obstruction.
