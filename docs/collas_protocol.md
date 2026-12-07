# Protocol of Collas et al. (ICASSP 2022) on BreizhCrops

Source: A. Collas, F. Bouchard, G. Ginolhac, A. Breloy, C. Ren, J.-P. Ovarlez, *On the Use of
Geodesic Triangles between Gaussian Distributions for Classification Problems*, ICASSP 2022,
DOI 10.1109/ICASSP43922.2022.9747872, HAL hal-03752879v1 (version read on 2026-12-03).

Other sources consulted on 2026-12-03:

- ICASSP 2022 slides and poster of the author
  (`antoinecollas.github.io/assets/pdf/{slides,posters}/2022_ICASSP.pdf`);
- code: **pyCovariance** (https://github.com/antoinecollas/pyCovariance, commit
  `c3f3bd75f92dd413589822c6316c4297156d9873`, 2023-01-17), linked as the paper's code on the
  author's publication page;
- dataset code: **BreizhCrops** (https://github.com/dl4sits/BreizhCrops, commit
  `6de796ed36a457c8520322d6110b8f2862fd8c25`, 2022-05-11, package version 0.0.3.0);
- BreizhCrops L1C 2017 index files `frh0{1,2,3,4}.csv` and `classmapping.csv` from
  `breizhcrops.s3.eu-central-1.amazonaws.com` (metadata only, the time series were not downloaded).

Status labels follow AGENTS.md section 3: **[paper]** stated in the paper, **[code]** read in
pyCovariance or BreizhCrops code, **[checked]** verified by us on data or by derivation,
**[unspecified]** not stated anywhere we found, **[choice]** our decision.

---

## 1. Protocol as stated in the paper

### 1.1 Data (Section 5)

- BreizhCrops [15], Sentinel-2 crop time series over Brittany. **[paper]**
- One parcel ("crop") = one batch X = [x_1, ..., x_n] in R^{p x n}, p = 13 spectral bands,
  n = 45 observations over time. **[paper]**
- K = 9 classes (e.g. nuts, barley, wheat), heavily imbalanced. **[paper]**
- Training set 485 649 batches, test set 122 614 batches. **[paper]**
- Single preprocessing step: "all data are centered using the global mean". **[paper]**

### 1.2 Gaussian model and estimators (Section 2, eq. (4)-(6); Section 5)

- x ~ N(mu, Sigma), mu in R^p, Sigma in S++_p. **[paper]**
- Maximum-likelihood estimators, **denominator n**:
  mu_hat = (1/n) sum x_i, Sigma_hat = (1/n) sum (x_i - mu_hat)(x_i - mu_hat)^T (eq. (6)). **[paper]**
- "Sigma_hat, mu known": Sigma_hat = (1/n) sum x_i x_i^T (Section 5). **[paper]**

### 1.3 Geometry (Sections 2-3)

- Fisher metric (7): <xi, eta> = xi_mu^T Sigma^{-1} eta_mu + 1/2 Tr(Sigma^{-1} xi_Sigma Sigma^{-1} eta_Sigma).
  **Identical to `../fisher-rao/docs/notation.md`; no conversion.** **[paper] [checked]**
- S++ distance (1): d^2(Sigma_1, Sigma_2) = ||log(Sigma_1^{-1/2} Sigma_2 Sigma_1^{-1/2})||_F^2
  (metric Tr(Sigma^{-1} xi Sigma^{-1} eta), without the 1/2). **[paper]**
- Corollary 1, with Delta mu = mu_2 - mu_1, c = |Sigma_1^{-1} Sigma_2|^{1/p}:
  delta_c^2(v_1, v_2) = 2 acosh( c^{-1/2}/2 (c + 1 + 1/2 Delta mu^T Sigma_1^{-1} Delta mu) )^2
  + (p-1)/2 log(c)^2 + 1/2 ||log(c Sigma_2^{-1/2} Sigma_1 Sigma_2^{-1/2})||_F^2. **[paper]**
  The step 1/2 rho^2 -> rho^2 in the proof was redone by hand and is consistent. **[checked, by hand]**
- Corollary 2:
  delta_perp^2(v_1, v_2) = 1/2 [ acosh(1 + Delta mu^T Sigma_1^{-1} Delta mu)^2
  + ||log(Sigma_2^{-1/2}(Sigma_1 + 1/2 Delta mu Delta mu^T) Sigma_2^{-1/2})||_F^2 ]. **[paper]**
- Both are directed divergences, not d_F. In the classifier the first argument is the center
  (eq. (18) and pyCovariance, section 2.3). This matches fisher-rao's `dist2_delta_c`,
  `dist2_delta_perp` ("center first"). **[paper] [code]**

### 1.4 Classifier and centers (Sections 4-5)

- Nearest centroid: descriptor per batch; one center of mass per class on the training set;
  each test descriptor goes to the nearest center. **[paper]**
- Center of mass (18): argmin_v (1/(2M)) sum_i delta^2(v, v_i). **[paper]**
- Computed by Riemannian gradient descent (Algorithm 1) with the gradient of Proposition 1, the
  second-order retraction of Proposition 2, Euclidean gradient by automatic differentiation,
  implemented with Pymanopt. **[paper]**
- Euclidean descriptors (X, mu_hat): Frobenius distance, arithmetic mean. S++ descriptors:
  distance (1) and Riemannian mean (3), "a gradient descent achieves this minimization [4]". **[paper]**

### 1.5 Metrics and reported numbers (Table 1)

OA = overall accuracy; AA = average accuracy, interpreted as the mean of per-class recalls
(the paper does not define it; standard remote-sensing usage). **[paper] [unspecified: AA definition]**

| descriptor | geometry | OA (%) | AA (%) |
|---|---|---|---|
| X | R^{p x n}, Frobenius | 10.1 | 18.5 |
| mu_hat | R^p | 13.2 | 14.8 |
| Sigma_hat, mu known | S++_p | 43.9 | 28.1 |
| Sigma_hat, mu unknown | S++_p | 46.7 | 30.1 |
| (mu_hat, Sigma_hat) | N_p with delta_c | 54.3 | 37.0 |
| (mu_hat, Sigma_hat) | N_p with delta_perp | 53.3 | 35.7 |

No d_F result, no repetitions, no uncertainty. **[paper]**

---

## 2. What the code tells us

### 2.1 BreizhCrops (dl4sits/BreizhCrops, commit 6de796e)

- **Level and bands.** The 13-band configuration is L1C (top of atmosphere); L2A has 10 bands.
  Default L1C bands, in this order: B1, B10, B11, B12, B2, B3, B4, B5, B6, B7, B8, B8A, B9.
  **[code]** The slides plot raw reflectances on a 0-10^4 scale. **[slides]**
- **Default transform** (`get_default_transform`): select the 13 bands, multiply by 1e-4,
  then draw **45 time indices at random** (`np.random.choice`, without replacement when the
  series has at least 45 dates, with replacement otherwise), sort them, keep those rows. **[code]**
  This is almost certainly the origin of n = 45 in the paper, but the paper does not say so.
- **Official split** (`examples/train.py`, mode `evaluation`): train = frh01 + frh02 + frh03,
  test = frh04. **[code]**
- **Counts** (L1C 2017 index, after the class mapping and removing zero-length series, as the
  loader does): frh01 178 613, frh02 140 645, frh03 166 391, frh04 122 614;
  train = **485 649**, test = **122 614**. These match the paper exactly. **[checked]**
- **Classes** (`classmapping.csv`): barley, wheat, rapeseed, corn, sunflower, orchards, nuts,
  permanent meadows, temporary meadows (K = 9). **[code] [checked]**
- **Test-set class counts (frh04)**: temporary meadows 38 391, corn 31 333, permanent meadows
  26 117, wheat 16 993, barley 5 978, rapeseed 3 236, orchards 553, **nuts 11, sunflower 2**.
  Train: nuts 38, sunflower 17. **[checked]**
  Consequence: AA weighs the recall over 2 sunflower parcels and 11 nut parcels as much as over
  38 391 meadows; AA differences of a few points can come from a handful of parcels.
- **Series lengths**: min 49, so the 45 dates are always drawn **without replacement**.
  Median length is 100-102 in frh01-03 but **50 in frh04**, so the test parcels keep 45 of
  ~50 dates while training parcels keep 45 of ~100. **[checked]**
- Size of the L1C H5 files to download: frh01 2.56 GB, frh02 2.25 GB, frh03 2.49 GB,
  frh04 1.56 GB (about 8.9 GB in total, uncompressed). **[code]**

### 2.2 pyCovariance (antoinecollas/pyCovariance, commit c3f3bd7)

The repository contains the divergences and the nearest-centroid classifier, but **no
BreizhCrops script**. Its first commit is dated 2022-09-13, after the conference: it is not
guaranteed to be the code that produced Table 1. **[code]**

Correspondence with Table 1 (our reading):

| Table 1 row | pyCovariance feature |
|---|---|
| X | `identity_euclidean` |
| mu_hat | `mean_vector_euclidean` |
| Sigma_hat, mu known | `covariance(assume_centered=True)` (name `Covariance`) |
| Sigma_hat, mu unknown | `covariance(assume_centered=False)` (name `Centered_covariance`) |
| delta_c | `location_covariance_scale_triangle` (`div_scale`) |
| delta_perp | `location_covariance_orth_triangle` (`div_orth`) |

Details:

- **Estimators**: `Gaussian_estimation` and `compute_scm` use denominator N (MLE), as in the paper. **[code]**
- **Normalization**: `ComplexGaussianIG` uses the complex-Gaussian Fisher metric
  2 u_mu^H Sigma^{-1} v_mu + Tr(Sigma^{-1} u_Sigma Sigma^{-1} v_Sigma), i.e. **twice** metric (7).
  Accordingly `div_scale^2` = 4 acosh(.)^2 + (p-1) log(c)^2 + ||log(.)||^2 = 2 delta_c^2 and
  `div_orth^2` = acosh(.)^2 + ||log(.)||^2 = 2 delta_perp^2. **[code] [checked, by hand]**
  A constant factor changes neither the nearest center nor the argmin in (18), so classification
  results are unaffected; reported divergence values would differ by a factor 2.
- **Argument order**: the mean minimizes `dist(theta, X_i)` and the prediction uses
  `distance_fct(mean, X[j])`: **center first** in both. **[code]**
- **Centers for delta_c, delta_perp** (`Feature.mean`): no Riemannian log is implemented for
  `ComplexGaussianIG`, so the Euclidean gradient comes from autograd, is converted by
  `egrad2rgrad`, and the step is a steepest descent with Pymanopt's `LineSearchBackTracking`
  and the second-order retraction of Proposition 2. Initialization: arithmetic mean of the mu's
  and of the Sigma's (because acosh(1+x) is not differentiable at x = 0, a data point cannot be
  the start). Stopping: gradient norm < 1e-6 (`min_grad_norm_mean` default of these features),
  or step < 1e-8, or 1000 iterations; a warning is issued if not converged. **[code]**
- **Centers for S++**: closed-form Riemannian log/exp of `HermitianPositiveDefinite`, fixed
  step 1 divided by 10 at iterations 250 and 750, stop at gradient norm < 1e-8 or 1000 iterations,
  initialized at a random data point (`rnd.randint`, no seed in the library). **[code]**
- **Retraction safeguard**: if the retracted covariance has an eigenvalue < 1e-14, the step is
  halved up to 20 times. **[code]**
- Complex manifolds are used on real data; imaginary parts are discarded at the end. **[code]**

---

## 3. Points left unspecified and our choices

| # | point | paper / code | our choice |
|---|---|---|---|
| U1 | which 45 dates | not in paper; BreizhCrops default draws 45 at random, unseeded | **[choice]** reproduce the default transform with a fixed, recorded seed; also report the spread over several seeds |
| U2 | processing level | not in paper; 13 bands imply L1C | **[choice]** L1C, year 2017 |
| U3 | reflectance scale | BreizhCrops default multiplies by 1e-4 | **[choice]** apply it. A global scale changes no nearest-center decision: Euclidean distances all scale by the same factor and the S++ / N_p divergences are affine invariant **[checked, by derivation]** |
| U4 | "global mean" centering | computed on what? per band only? | **[choice]** per-band mean over all dates of all **training** parcels, applied to train and test (no test information). Record it |
| U5 | split | not named in paper | official `evaluation` split; counts match **[checked]** |
| U6 | S++ mean algorithm and tolerances | "gradient descent [4]" | pyCovariance settings (section 2.2) as reference; our optimizer recorded |
| U7 | triangle-center optimizer | Algorithm 1 + Pymanopt, no step / stopping rule | pyCovariance settings as reference; we use fisher-rao's `triangle_frechet_mean` (analytic gradients) and record its diagnostics. **Deviation** |
| U8 | AA definition | not defined | mean of per-class recalls over the 9 classes |
| U9 | SPD check / regularization | not mentioned | check every Sigma_hat; no regularization; report failures |
| U10 | order of bands | irrelevant for all descriptors except X (Frobenius is permutation invariant too) | BreizhCrops order |
| U11 | float precision | BreizhCrops returns float32 tensors | **[choice]** float64 after loading; record it |
| U12 | ties, empty classes | not mentioned | none expected; argmin takes the first |

## 4. Known deviations from the paper (to be listed again in the results)

1. Center optimizer for delta_c, delta_perp: fisher-rao `triangle_frechet_mean` instead of
   Pymanopt steepest descent with autodiff (U7). Same objective (18).
2. Covariance estimator: the paper uses 1/n; fisher-rao's `estimate_descriptors` currently uses
   1/(n-1). For the reproduction, the denominator must be a parameter. This must be added in
   fisher-rao, with a test, not here.
3. Random date sampling: our draw cannot equal theirs (unseeded); results are compared as
   distributions over seeds, not as exact numbers.

## 5. Open questions

- Is pyCovariance at c3f3bd7 the code used for Table 1? Its history starts after the paper.
  A question to the authors would settle it.
- X with Frobenius distance on randomly drawn dates compares unaligned dates
  (frh04 keeps 45 of ~50 dates, training parcels 45 of ~100). This may explain the low 10.1 % OA.
  **[heuristic, unverified]**
- With p = 13 and n = 45, Sigma_hat is generically SPD, but bands B1, B9, B10 (aerosol, water
  vapour, cirrus) may be nearly collinear or nearly constant on some parcels. To check on data.
