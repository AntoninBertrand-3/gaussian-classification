# Gaussian classification

Classification of data described by multivariate normal distributions (MVNs) with geometric
distances and divergences between Gaussians: Fisher-Rao distance, its approximation d_0, the
geodesic-triangle divergences of Collas et al. (ICASSP 2022), and mean-only / covariance-only
baselines.

The geometry comes from the sibling repository
[fisher-rao](https://github.com/AntoninBertrand-3/fisher-rao), installed as a package.

## Installation

Clone both repositories side by side, then from this repository:

```bash
pip install -r requirements.txt
```

(`requirements.txt` installs fisher-rao in editable mode from `../fisher-rao`.)

## Layout

- `gaussian_classification/` — tested, reusable code (loaders, Gaussian estimation, classifiers);
- `scripts/run_*.py` — experiments, run as `python -m scripts.run_<name>`, outputs in `output/`;
- `test/` — `python -m unittest discover -s test -t .`;
- `docs/state.md` — current state of the project;
- `data/` — downloaded datasets (not versioned).

## Current work

Reproduction of the BreizhCrops experiments of Collas et al. (ICASSP 2022), then our own
comparison of Fisher-Rao and triangle-divergence classifiers.
