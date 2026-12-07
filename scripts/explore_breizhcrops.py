"""
Exploration of BreizhCrops L1C 2017: class balance, acquisition calendars, cloudiness, class
profiles, and the Gaussian descriptors (mu_hat, Sigma_hat) used by Collas et al. (ICASSP 2022).

Statistics over whole regions (class counts, series lengths) use the full index files.
Statistics over time series use a stratified sample: at most --per-class parcels per class
and region, drawn with --seed. Figures and a JSON summary go to output/explore_breizhcrops/.

Run from the repository root:
    python -m scripts.explore_breizhcrops [--regions frh01 frh02 frh03 frh04] [--per-class 300]
"""
import argparse
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from gaussian_classification.breizhcrops import (
    BANDS_H5, CLASSES, DATE_COLUMN, N_BANDS, QA60_COLUMN, load_series, read_index, sample_dates)

DATA_ROOT = Path("data/breizhcrops")
OUT = Path("output/explore_breizhcrops")
# Reference palette (dataviz skill, light mode): categorical slots 1-2, text inks, surface.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", [BLUE, "#ededed", "#ec4647"])
# Bands sorted by central wavelength (nm), as indices into the 13 spectral columns of BANDS_H5.
WAVELENGTH = {"B1": 443, "B2": 490, "B3": 560, "B4": 665, "B5": 705, "B6": 740, "B7": 783,
              "B8": 842, "B8A": 865, "B9": 945, "B10": 1375, "B11": 1610, "B12": 2190}
BY_WAVELENGTH = sorted(range(N_BANDS), key=lambda j: WAVELENGTH[BANDS_H5[j]])
B4, B8 = BANDS_H5.index("B4"), BANDS_H5.index("B8")
MONTH_STARTS = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])
MONTHS = "JFMAMJJASOND"


def style_axes(ax: plt.Axes) -> None:
    """
    Apply the recessive axis style: no top/right spines, light grid, secondary text color.

    Parameters
    ----------
    ax : matplotlib Axes
        Axes to style in place.
    """
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def month_axis(ax: plt.Axes) -> None:
    """
    Label a day-of-year x axis with month initials.

    Parameters
    ----------
    ax : matplotlib Axes
        Axes whose x axis is the day of year 2017 (0 = 1 January).
    """
    ax.set_xticks(MONTH_STARTS + 15, list(MONTHS))
    ax.set_xlim(0, 365)


def day_of_year(dates_ns: np.ndarray) -> np.ndarray:
    """
    Convert acquisition dates stored as float nanoseconds since the epoch to day of year 2017.

    Parameters
    ----------
    dates_ns : ndarray
        Dates of any shape, ns since 1970-01-01 (H5 column 'doa').

    Returns
    -------
    doy : ndarray
        Same shape, integer day of year with 0 = 2017-01-01.
    """
    days = dates_ns.astype("int64").astype("datetime64[ns]").astype("datetime64[D]")
    return (days - np.datetime64("2017-01-01")).astype(int)


def main() -> None:
    """
    Compute the exploration statistics, write the figures and output/explore_breizhcrops/summary.json.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--regions", nargs="+", default=["frh01", "frh02", "frh03", "frh04"])
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.titlecolor": TEXT,
                         "axes.labelcolor": TEXT_2, "figure.dpi": 130})

    # ---- whole-region statistics from the index files, and the stratified sample
    index, sample = {}, {}
    for region in args.regions:
        index[region] = read_index(DATA_ROOT, region)
        labels = index[region]["label"]
        chosen = np.concatenate([
            rng.choice(np.flatnonzero(labels == k), min(args.per_class, np.sum(labels == k)),
                       replace=False)
            for k in range(len(CLASSES)) if np.any(labels == k)])
        series = load_series(DATA_ROOT / "2017" / "L1C" / f"{region}.h5", index[region]["path"][chosen])
        sample[region] = {"label": labels[chosen], "series": series}
        print(f"{region}: {len(labels)} parcels, sample of {len(chosen)}", flush=True)

    train = [r for r in args.regions if r != "frh04"]
    test = [r for r in args.regions if r == "frh04"]
    counts = {r: np.bincount(index[r]["label"], minlength=len(CLASSES)) for r in args.regions}
    summary = {
        "regions": args.regions, "per_class": args.per_class, "seed": args.seed,
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "class_counts": {r: dict(zip(CLASSES, counts[r].tolist())) for r in args.regions},
        "length_quantiles": {r: dict(zip(["min", "q10", "median", "q90", "max"],
                                         np.quantile(index[r]["length"], [0, .1, .5, .9, 1]).tolist()))
                             for r in args.regions},
    }

    # ---- Figure 1: class balance, train (frh01-03) vs test (frh04)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    order = np.argsort(sum(counts[r] for r in args.regions))
    y = np.arange(len(CLASSES))
    groups = [("train (frh01-03)", train, BLUE, -0.2), ("test (frh04)", test, ORANGE, 0.2)]
    for name, regions, color, shift in groups:
        if regions:
            c = sum(counts[r] for r in regions)[order]
            ax.barh(y + shift, np.where(c > 0, c, np.nan), height=0.38, color=color, label=name)
            for yi, ci in zip(y, c):
                if ci < 100:  # label only the rare classes, where the count matters
                    ax.text(max(ci, 1) * 1.15, yi + shift, str(ci), va="center", fontsize=7, color=TEXT)
    ax.set_yticks(y, [CLASSES[k] for k in order])
    ax.set_xscale("log")
    ax.set_xlabel("parcels (log scale)")
    ax.set_title("Parcels per class" + (f": {counts['frh04'][CLASSES.index('sunflower')]} sunflower and "
                 f"{counts['frh04'][CLASSES.index('nuts')]} nut parcels in the test region" if test else ""),
                 loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "class_counts.png")
    plt.close(fig)

    # ---- Figure 2: series length and acquisition calendar per region (small multiples)
    fig, axes = plt.subplots(2, len(args.regions), figsize=(2.6 * len(args.regions), 4.4),
                             squeeze=False, sharey="row")
    calendar = {}
    for j, region in enumerate(args.regions):
        ax = axes[0, j]
        ax.hist(index[region]["length"], bins=np.arange(40, 110, 2), color=BLUE)
        ax.set_title(f"{region}: dates per parcel", loc="left")
        ax.axvline(45, color=TEXT_2, linewidth=1, linestyle="--")
        ax.set_xlabel("number of dates (dashed: n = 45)")
        style_axes(ax)
        ax = axes[1, j]
        doy = np.concatenate([day_of_year(X[:, DATE_COLUMN]) for X in sample[region]["series"]])
        days, n = np.unique(doy, return_counts=True)
        calendar[region] = days.tolist()
        ax.bar(days, n / len(sample[region]["series"]), width=2, color=BLUE)
        ax.set_title(f"{region}: acquisition dates", loc="left")
        ax.set_ylabel("fraction of sampled parcels" if j == 0 else "")
        month_axis(ax)
        style_axes(ax)
    axes[0, 0].set_ylabel("parcels")
    fig.tight_layout()
    fig.savefig(OUT / "lengths_and_calendar.png")
    plt.close(fig)
    summary["distinct_dates_in_sample"] = {r: len(d) for r, d in calendar.items()}

    # ---- Figure 3: cloudiness per date (QA60 != 0), all regions pooled
    all_series = [X for r in args.regions for X in sample[r]["series"]]
    doy = np.concatenate([day_of_year(X[:, DATE_COLUMN]) for X in all_series])
    cloudy = np.concatenate([X[:, QA60_COLUMN] != 0 for X in all_series])
    fig, ax = plt.subplots(figsize=(7, 2.6))
    weeks = doy // 7
    frac = np.array([cloudy[weeks == w].mean() if np.any(weeks == w) else np.nan for w in range(53)])
    ax.bar(np.arange(53) * 7 + 3.5, frac, width=6, color=BLUE)
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction flagged")
    ax.set_title(f"Observations flagged cloudy or cirrus by QA60, per week "
                 f"(overall {cloudy.mean():.0%}); Collas et al. keep them", loc="left")
    month_axis(ax)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "cloudiness.png")
    plt.close(fig)
    summary["fraction_qa60_flagged"] = float(cloudy.mean())

    # ---- Figure 4: one parcel, all 13 bands over the year, cloudy dates marked
    X = next(S for S, l in zip(sample[args.regions[0]]["series"], sample[args.regions[0]]["label"])
             if l == CLASSES.index("corn"))
    d = day_of_year(X[:, DATE_COLUMN])
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for t in d[X[:, QA60_COLUMN] != 0]:
        ax.axvspan(t - 1, t + 1, color=GRID, zorder=0)
    for j in BY_WAVELENGTH:
        if j not in (B4, B8):
            ax.plot(d, X[:, j] * 1e-4, color="#b3b3b3", linewidth=0.6)
    ax.plot(d, X[:, B4] * 1e-4, color=BLUE, linewidth=1.4)
    ax.plot(d, X[:, B8] * 1e-4, color=ORANGE, linewidth=1.4)
    for j, name in [(B8, "B8 (NIR)"), (B4, "B4 (red)")]:
        ax.annotate(name, (d[-1], X[-1, j] * 1e-4), xytext=(4, 0), textcoords="offset points",
                    fontsize=7, color=TEXT, va="center")
    ax.set_ylabel("TOA reflectance")
    ax.set_title(f"One corn parcel ({args.regions[0]}): B4 blue, B8 orange, other bands grey; "
                 "shaded = QA60 cloud", loc="left")
    month_axis(ax)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "example_parcel.png")
    plt.close(fig)

    # ---- Figure 5: NDVI median and interquartile band per class, clear observations only
    fig, axes = plt.subplots(3, 3, figsize=(8, 6), sharex=True, sharey=True)
    for k, ax in enumerate(axes.flat):
        series = [X for r in args.regions for X, l in zip(sample[r]["series"], sample[r]["label"]) if l == k]
        if not series:
            ax.set_axis_off()
        else:
            doy = np.concatenate([day_of_year(X[:, DATE_COLUMN]) for X in series])
            clear = np.concatenate([X[:, QA60_COLUMN] == 0 for X in series])
            ndvi = np.concatenate([(X[:, B8] - X[:, B4]) / (X[:, B8] + X[:, B4]) for X in series])
            weeks = doy[clear] // 7
            q = np.array([np.quantile(ndvi[clear][weeks == w], [.25, .5, .75]) if np.sum(weeks == w) >= 5
                          else [np.nan] * 3 for w in range(53)])
            t = np.arange(53) * 7 + 3.5
            ax.fill_between(t, q[:, 0], q[:, 2], color=BLUE, alpha=0.2, linewidth=0)
            ax.plot(t, q[:, 1], color=BLUE, linewidth=1.5)
        ax.set_title(f"{CLASSES[k]} (n = {len(series)})", loc="left")
        month_axis(ax)
        style_axes(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("NDVI")
    fig.suptitle("Weekly NDVI median and interquartile range, QA60-clear observations, sampled parcels",
                 x=0.01, ha="left", fontsize=9, color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "ndvi_profiles.png")
    plt.close(fig)

    # ---- Gaussian descriptors as in Collas et al.: 45 random dates, mean and SCM with 1/n
    desc = {}
    for r in args.regions:
        B = sample_dates(sample[r]["series"], 45, rng)
        mu = B.mean(axis=1)
        C = B - mu[:, None, :]
        desc[r] = (mu, C.transpose(0, 2, 1) @ C / B.shape[1], sample[r]["label"])
    mu = np.concatenate([desc[r][0] for r in args.regions])
    Sigma = np.concatenate([desc[r][1] for r in args.regions])
    labels = np.concatenate([desc[r][2] for r in args.regions])
    eig = np.linalg.eigvalsh(Sigma)
    log_cond = np.log10(eig[:, -1] / eig[:, 0])
    summary["descriptors"] = {
        "n_sampled": int(len(labels)),
        "n_not_positive_definite": int(np.sum(eig[:, 0] <= 0)),
        "min_eigenvalue": float(eig[:, 0].min()),
        "log10_condition_quantiles": dict(zip(["min", "q10", "median", "q90", "max"],
                                              np.quantile(log_cond, [0, .1, .5, .9, 1]).tolist())),
    }

    # Figure 6: per-class mean spectrum mu_hat (median and IQR over parcels), bands by wavelength
    fig, axes = plt.subplots(3, 3, figsize=(8, 6), sharex=True, sharey=True)
    names = [BANDS_H5[j] for j in BY_WAVELENGTH]
    for k, ax in enumerate(axes.flat):
        m = mu[labels == k][:, BY_WAVELENGTH]
        if not len(m):
            ax.set_axis_off()
        else:
            q = np.quantile(m, [.25, .5, .75], axis=0)
            ax.fill_between(range(N_BANDS), q[0], q[2], color=BLUE, alpha=0.2, linewidth=0)
            ax.plot(range(N_BANDS), q[1], color=BLUE, linewidth=1.5, marker="o", markersize=3)
        ax.set_title(f"{CLASSES[k]} (n = {len(m)})", loc="left")
        ax.set_xticks(range(N_BANDS), names, rotation=90, fontsize=7)
        style_axes(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("mean reflectance")
    fig.suptitle("Descriptor mu_hat (45 random dates, clouds kept): median and IQR per class",
                 x=0.01, ha="left", fontsize=9, color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "mu_hat_per_class.png")
    plt.close(fig)

    # Figure 7: per-class mean correlation matrix of Sigma_hat, bands by wavelength
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 9))
    for k, ax in enumerate(axes.flat):
        S = Sigma[labels == k][:, BY_WAVELENGTH][:, :, BY_WAVELENGTH]
        if not len(S):
            ax.set_axis_off()
            ax.set_title(f"{CLASSES[k]}: not in sample", loc="left")
            continue
        sd = np.sqrt(np.diagonal(S, axis1=1, axis2=2))
        R = (S / sd[:, :, None] / sd[:, None, :]).mean(axis=0)
        im = ax.imshow(R, cmap=DIVERGING, vmin=-1, vmax=1)
        ax.set_title(f"{CLASSES[k]} (n = {len(S)})", loc="left")
        ax.set_xticks(range(N_BANDS), names, rotation=90, fontsize=6)
        ax.set_yticks(range(N_BANDS), names, fontsize=6)
        ax.tick_params(length=0, colors=TEXT_2)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.5, label="mean correlation")
    fig.suptitle("Descriptor Sigma_hat: mean band correlation per class", x=0.01, ha="left",
                 fontsize=9, color=TEXT)
    fig.savefig(OUT / "sigma_hat_correlation.png")
    plt.close(fig)

    # Figure 8: conditioning of Sigma_hat (SPD check)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.hist(log_cond, bins=60, color=BLUE)
    ax.set_xlabel("log10 condition number of Sigma_hat (13 x 13, n = 45, denominator n)")
    ax.set_ylabel("parcels")
    ax.set_title(f"All {len(labels)} sampled Sigma_hat positive definite: "
                 f"{summary['descriptors']['n_not_positive_definite'] == 0}; "
                 f"median log10 cond = {np.median(log_cond):.1f}", loc="left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "sigma_hat_condition.png")
    plt.close(fig)

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
