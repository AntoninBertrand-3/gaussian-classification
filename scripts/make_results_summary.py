"""
Text summary of every complete classification run of this repository (and of the UCI HAR run of
fisher-rao), recomputed from the saved out-of-fold predictions.

For each run: samples per class, train / test sizes per fold, and per method the accuracy,
balanced accuracy (mean per-class recall), macro F1 and per-class recall, each as mean +- standard
deviation over the folds (population std, ddof = 0; folds = stratified CV folds, rice bundles,
CI4R participants or HAR test subjects), plus the pooled out-of-fold accuracy. Incomplete runs are
listed at the end with their fold-0 numbers only. Dataset descriptions are written here by hand
from docs/state.md and the loaders.

Run from the repository root:
    python -m scripts.make_results_summary
Output: output/results_summary.txt
"""
import json
import time
from pathlib import Path

import numpy as np

from gaussian_classification.ci4r import CLASSES as CI4R_CLASSES

OUT = Path("output/results_summary.txt")
HAR = Path("../fisher-rao/output/har_classification.npz")
HAR_DATA = Path("../fisher-rao/data/UCI HAR Dataset")
NAMES = {"d0": "d_0", "c": "delta_c", "perp": "delta_perp", "dF": "d_F (Fisher-Rao)",
         "dF_d0centers": "d_F, centres d_0",
         "mean_euclid": "moy. seule, eucl.", "mean_mahal": "moy. seule, Mahal.",
         "cov_only": "cov. seule (d_SPD)", "mean_only": "moy. seule, eucl."}
WIDTH = 110
RICE = ["BC15", "CT286", "CH12", "NepCoTien", "NepThomBacHai", "AH1000", "HaPhat28", "KhangDan18",
        "LocTroi183", "LTH35"]


def fold_scores(labels: np.ndarray, pred: np.ndarray, K: int) -> dict:
    """
    Accuracy, balanced accuracy, macro F1 and per-class recall of one fold.

    Parameters
    ----------
    labels, pred : ndarray
        True and predicted labels in 0..K-1, shape (n,).
    K : int
        Number of classes.

    Returns
    -------
    dict
        'accuracy', 'balanced_accuracy' (mean recall over the classes present in the fold),
        'macro_f1' (mean F1 over the classes present), 'recall' (K,) with NaN for absent classes.
    """
    confusion = np.zeros((K, K))
    np.add.at(confusion, (labels, pred), 1)
    tp, support, predicted = np.diag(confusion), confusion.sum(axis=1), confusion.sum(axis=0)
    present = support > 0
    recall = np.where(present, tp / np.maximum(support, 1), np.nan)
    f1 = 2 * tp[present] / (support[present] + predicted[present])
    return dict(accuracy=tp.sum() / len(labels), balanced_accuracy=np.nanmean(recall),
                macro_f1=f1.mean(), recall=recall)


def run_block(title: str, labels: np.ndarray, folds: np.ndarray, preds: dict, classes: list,
              fold_name: str, train_counts: np.ndarray | None = None) -> str:
    """
    Tables of one run: counts and per-class recall, then global metrics per method.

    Parameters
    ----------
    title : str
        Run title.
    labels, folds : ndarray
        Labels and test fold of every evaluated sample, shape (n,).
    preds : dict
        Method key -> out-of-fold predictions, shape (n,).
    classes : list of str
        Class names in label order.
    fold_name : str
        What a fold is (shown in the header).
    train_counts : ndarray, optional
        Training samples per class when train and test are fixed sets (HAR); otherwise the training
        set of a fold is the other folds.

    Returns
    -------
    str
        The formatted block.
    """
    K, fold_ids = len(classes), np.unique(folds)
    scores = {m: [fold_scores(labels[folds == f], p[folds == f], K) for f in fold_ids] for m, p in preds.items()}
    n_test = np.array([(folds == f).sum() for f in fold_ids])
    ms = lambda x: f"{np.nanmean(x):.3f} +- {np.nanstd(x):.3f}"
    lines = [title, "-" * len(title),
             f"{len(labels)} échantillons, {K} classes, {len(fold_ids)} plis ({fold_name}) ; "
             f"test par pli : {n_test.mean():.0f} +- {n_test.std():.0f} (min {n_test.min()}, max {n_test.max()})"
             + ("" if train_counts is not None else
                f" ; entraînement par pli : {len(labels) - n_test.mean():.0f} +- {n_test.std():.0f}"), ""]

    head = f"  {'classe':15s} {'n total':>7s} {'n test/pli':>12s}" + ("" if train_counts is None else f" {'n train':>7s}")
    head += "".join(f" {NAMES[m][:18]:>18s}" for m in preds)
    lines += ["  Rappel par classe (moyenne +- écart-type sur les plis) :", head]
    for k, name in enumerate(classes):
        per_fold = np.array([(labels[folds == f] == k).sum() for f in fold_ids])
        row = f"  {name[:15]:15s} {(labels == k).sum():7d} {per_fold.mean():6.1f} +- {per_fold.std():3.1f}"
        if train_counts is not None:
            row += f" {train_counts[k]:7d}"
        row += "".join(f" {ms([s['recall'][k] for s in scores[m]]):>18s}" for m in preds)
        lines.append(row)
    lines += ["", f"  {'méthode':20s} {'accuracy':>16s} {'balanced acc.':>16s} {'macro F1':>16s} {'acc. poolée':>12s}"]
    for m, p in preds.items():
        s = scores[m]
        lines.append(f"  {NAMES[m]:20s} {ms([x['accuracy'] for x in s]):>16s} "
                     f"{ms([x['balanced_accuracy'] for x in s]):>16s} {ms([x['macro_f1'] for x in s]):>16s} "
                     f"{(p == labels).mean():12.3f}")
    if len(fold_ids) <= 9:
        lines += ["", "  Accuracy par pli (" + ", ".join(str(f) for f in fold_ids) + ") :"]
        lines += [f"    {NAMES[m]:20s} " + " ".join(f"{x['accuracy']:.3f}" for x in scores[m]) for m in preds]
    return "\n".join(lines) + "\n"


def load_run(*paths: str, fold_key: str = "folds") -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Labels, folds and predictions of one or several prediction files of the same samples.

    Parameters
    ----------
    *paths : str
        Run folders holding predictions.npz.
    fold_key : str, optional
        Name of the fold array in the files ('folds' or 'bundles').

    Returns
    -------
    labels, folds : ndarray
        Shape (n,).
    preds : dict
        Method key -> predictions (n,), every 'pred_<method>' array of the files, Gamma rules excluded.

    Raises
    ------
    ValueError
        If two files disagree on labels or folds, or a prediction is missing (-1).
    """
    files = [np.load(Path(p) / "predictions.npz") for p in paths]
    labels, folds = files[0]["labels"], files[0][fold_key]
    preds = {}
    for z, p in zip(files, paths):
        if not (np.array_equal(z["labels"], labels) and np.array_equal(z[fold_key], folds)):
            raise ValueError(f"{p}: labels or folds differ from {paths[0]}")
        for k in z.files:
            if k.startswith("pred_") and not k.startswith("pred_gamma"):
                if (z[k] < 0).any():
                    raise ValueError(f"{p}: {k} has samples without prediction")
                preds[k[5:]] = z[k]
    return labels, folds, preds


def section(title: str, description: str, blocks: list[str]) -> str:
    """
    One dataset: title, description, result blocks.

    Parameters
    ----------
    title : str
        Dataset name.
    description : str
        Data and preprocessing description.
    blocks : list of str
        Run blocks from run_block.

    Returns
    -------
    str
        The formatted section.
    """
    return "\n".join(["=" * WIDTH, title, "=" * WIDTH, description.strip(), ""] + blocks) + "\n"


def main() -> None:
    """
    Build every section and write the summary file.

    Returns
    -------
    None
    """
    parts = [f"""RÉSUMÉ DES RÉSULTATS -- classification de gaussiennes N(mu, Sigma) par centre le plus proche
Généré le {time.strftime('%Y-%m-%d')} par scripts/make_results_summary.py, à partir des predictions.npz de output/
(et de ../fisher-rao/output/har_classification.npz pour HAR). Détails et historique : docs/state.md.

Principe commun
  Chaque échantillon (feuille, grain, patch, enregistrement, fenêtre) est décrit par la gaussienne
  N(mu, Sigma) de ses observations (pixels, colonnes de temps, instants). Pour chaque classe, centre =
  moyenne de Fréchet de la divergence (centre en premier), calculée sur l'entraînement par
  fisher_rao.mean.riemannian_frechet_mean (départ moyenne arithmétique) ; prédiction = argmin_k
  dist2(centre_k, P). Covariances sans régularisation, SPD vérifiées.
  Méthodes :
    d_0                 approximation de la distance de Fisher-Rao (ce n'est PAS d_F)
    delta_c, delta_perp divergences triangulaires dirigées de Collas et al. (ICASSP 2022), Cor. 1 et 2
    d_F                 distance de Fisher-Rao, centres = moyenne de Karcher (HAR, riz p = 16 ;
                        HyperLeaf p = 12 pli 0 seul) ; "d_F, centres d_0" = d_F aux centres de d_0
    moy. seule, eucl.   centre = moyenne des mu, distance euclidienne
    moy. seule, Mahal.  mêmes centres, Mahalanobis avec la covariance intra-classe poolée des mu
                        (entraînement, dénominateur N - K) : en pratique une LDA sur les mu
    cov. seule (d_SPD)  centre = moyenne de Karcher SPD des Sigma, distance affine-invariante d_SPD

Lecture des tableaux
  Moyenne +- écart-type sur les plis (écart-type de population, ddof = 0 ; avec 2 plis il vaut la
  demi-différence). Balanced acc. = moyenne des rappels par classe. Acc. poolée = accuracy sur toutes
  les prédictions hors-pli. Hasard = 1 / nombre de classes (classes ~équilibrées).
  Statut : observations numériques sur ces découpages seulement. Les écarts-types sur plis
  sous-estiment l'incertitude quand les échantillons d'un même groupe (parcelle, image, participant)
  sont corrélés et que le découpage n'est pas groupé (blé, HyperLeaf).
"""]

    # Wheat disease
    l, f, p = load_run("output/run_wheat_classification", "output/run_wheat_baselines")
    parts.append(section("BLÉ -- MALADIES (hyperspectral, compétition Kaggle ICPR 2026, tâche 1)", """
Données : patchs hyperspectraux 32 x 32 pixels de parcelles de blé (Kaggle "beyond-visible-spectrum-
  ai-for-agriculture-2026", dossier train/HS), 3 classes : Health (sain), Other, Rust (rouille), 200
  patchs par classe. Longueurs d'onde inconnues (aucune métadonnée). Le dossier val/ (sans étiquettes)
  n'est pas utilisé.
Prétraitements : 125 premières bandes, puis retrait des 8 premières et des 10 dernières (fenêtre de
  spdnet-datasets) -> p = 107 ; observations = pixels non nuls ; exclus : 23 patchs entièrement nuls et
  2 patchs avec moins de 2p pixels -> 575 patchs. Comptes bruts uint16, pas de calibration.
Gaussienne : moyenne et covariance empiriques en 1/n (log10 du conditionnement : médiane 7.2).
Découpage : 5 plis stratifiés (graine 0), non groupé (pas d'identifiant de parcelle).
Centres d_0 / delta_c / delta_perp plafonnés à 50 itérations (non convergés).
""", [run_block("Graine 0 : méthodes gaussiennes et baselines", l, f, p, ["Health", "Other", "Rust"], "stratifiés, graine 0")]))

    # Rice
    rice_blocks = []
    l, f, p = load_run("output/run_rice_p16", "output/run_rice_baselines_p16", "output/run_rice_dF_p16", fold_key="bundles")
    rice_blocks.append(run_block("Comptes bruts, p = 16 (bandes moyennées par 16), avec d_F", l, f, p, RICE,
                                 "groupés par lot de grains"))
    for p_, ref in ((32, "run_rice_p32"), (64, "run_rice_p64"), (128, "run_rice_classification")):
        l, f, p = load_run(f"output/{ref}", f"output/run_rice_baselines_p{p_}", fold_key="bundles")
        rice_blocks.append(run_block(f"Comptes bruts, p = {p_} (bandes moyennées par {256 // p_})", l, f, p, RICE,
                                     "groupés par lot de grains"))
    l, f, p = load_run("output/run_rice_calibrated", fold_key="bundles")
    rice_blocks.append(run_block("Réflectance calibrée, bandes 88-133 retirées, p = 105", l, f, p, RICE,
                                 "groupés par lot de grains"))
    parts.append(section("RIZ -- VARIÉTÉS (images hyperspectrales de grains, Zenodo 3241923, Fabiyi et al. 2020)", """
Données : 10 premières variétés de index.csv ; par variété 2 lots ("bundles") de 48 grains, chaque lot
  photographié dans un cube hyperspectral (256 bandes, 383-1006 nm, comptes 12 bits) -> 20 cubes,
  960 grains. Un grain = un échantillon.
Prétraitements : segmentation des grains (image moyenne, seuil d'Otsu, composantes 4-connexes de 100 px
  ou plus, boîtes de 80 px au plus : exactement 48 grains par cube) ; observations = pixels du grain
  (164-644, médiane 411) ; bandes moyennées par groupes consécutifs -> p ; grains avec moins de 2p
  pixels exclus (31 à p = 128, 5 dans le run calibré).
  Runs "bruts" : comptes bruts. Run "calibré" : réflectance (x - noir) / (blanc - noir) par bande,
  noir = black.raw du lot d'acquisition, blanc = mire spectralon du cube ; bandes 88-133 retirées
  (mire saturée), 210 bandes moyennées par 2 -> p = 105.
Gaussienne : moyenne et covariance empiriques en 1/n.
Centres : max 50 itérations à p = 128 et 64 (plusieurs centres d_0 non convergés ; à p = 64, 300
  itérations ne changent aucune prédiction), 300 à p = 32 et 16 (tous convergés à p = 16, |grad| <= 1e-6),
  cov. seule 300 (tous convergés). d_F à p = 16 : centres de Karcher (geometric_mean_mvn, max 300 it.).
Découpage : groupé par lot (pli 1 = teste le lot 1, entraîne sur le lot 2, et inversement) : train et test
  ne partagent jamais une image. 2 plis seulement : l'écart-type est la demi-différence entre plis.
Biais connu : KhangDan18 et NepThomBacHai ont chacune un cube acquis dans un autre lot d'acquisition
  (mire 20 % plus sombre) ; sur comptes bruts, presque toutes les méthodes les confondent (rappel ~0).
""", rice_blocks))

    # HyperLeaf
    hl = []
    l, f, p = load_run("output/run_hyperleaf_p51", "output/run_hyperleaf_p51_baselines")
    hl.append(run_block("Heerup / Rembrandt, p = 51, graine 0 : méthodes gaussiennes et baselines", l, f, p,
                        ["Heerup", "Rembrandt"], "stratifiés, graine 0"))
    l, f, p = load_run("output/run_hyperleaf_p51_seed1")
    hl.append(run_block("Heerup / Rembrandt, p = 51, graine 1", l, f, p, ["Heerup", "Rembrandt"], "stratifiés, graine 1"))
    for p_ in (34, 17):
        l, f, p = load_run(f"output/run_hyperleaf_p{p_}")
        hl.append(run_block(f"Heerup / Rembrandt, p = {p_} (bandes moyennées par {204 // p_}), graine 0", l, f, p,
                            ["Heerup", "Rembrandt"], "stratifiés, graine 0"))
    l, f, p = load_run("output/run_hyperleaf_p12", "output/run_hyperleaf_p12_baselines")
    hl.append(run_block("Heerup / Rembrandt, p = 12 (bandes moyennées par 17), graine 0 : méthodes gaussiennes et baselines",
                        l, f, p, ["Heerup", "Rembrandt"], "stratifiés, graine 0"))
    l, f, p = load_run("output/run_hyperleaf_rembrandt_sheriff_p51", "output/run_hyperleaf_rembrandt_sheriff_p51_baselines")
    hl.append(run_block("Rembrandt / Sheriff, p = 51, graine 0 : méthodes gaussiennes et baselines", l, f, p,
                        ["Rembrandt", "Sheriff"], "stratifiés, graine 0"))
    parts.append(section("HYPERLEAF2024 -- CULTIVARS DE BLÉ (feuilles hyperspectrales, Kaggle, Laprade et al. CVPRW 2024)", """
Données : une image hyperspectrale par feuille de blé (204 bandes, 48 x 352 pixels, uint16), feuilles
  étiquetées de train.csv. 4 cultivars : Heerup 410, Kvium 350, Rembrandt 430, Sheriff 400 feuilles.
  Tâche : distinguer deux cultivars (ou quatre, run incomplet ci-dessous).
Prétraitements : feuille = pixels non nuls (fond à 0 dans toutes les bandes) ; pixels saturés (65535
  dans au moins une bande) retirés (médiane 1 % de la feuille) ; 204 bandes moyennées par groupes de 4
  (p = 51), 6 (p = 34), 12 (p = 17) ou 17 (p = 12) ; feuilles avec moins de 2p pixels exclues (aucune à p <= 51).
  Comptes bruts, pas de calibration.
Gaussienne : moyenne et covariance empiriques en 1/n des pixels de la feuille (log10 du conditionnement
  : médiane 6.4 à p = 51).
Découpage : 5 plis stratifiés, non groupé (pas d'identifiant de parcelle ni de date : des feuilles d'une
  même parcelle peuvent être en train et en test). Centres : max 300 itérations (500 pour Rembrandt /
  Sheriff), tous stationnaires (|grad| <= 2.7e-6).
Attention : la Mahalanobis sur les moyennes atteint 0.99 sur Rembrandt / Sheriff ; un biais
  d'acquisition (cultivars imagés séparément) n'est pas exclu.
""", hl))

    # CI4R
    l, f, p = load_run("output/run_ci4r_p64", fold_key="participants")
    parts.append(section("CI4R-MULTI3 -- ACTIVITÉS HUMAINES (micro-Doppler radar 77 GHz, laboratoire Gurbuz)", """
Données : spectrogrammes micro-Doppler d'un radar FMCW 77 GHz (TI IWR1443), 11 activités (s'éloigner,
  se pencher, ramper, s'agenouiller, boiter, ramasser, pas chassés, marche en ciseaux, s'asseoir,
  marcher sur la pointe des pieds, s'approcher), 653 images. Seules des images PNG rendues sont
  distribuées (palette jet, sans axes ni échelle physique), 804 x 1475 pixels (Doppler x temps).
Prétraitements : palette jet inversée (entrée la plus proche de la table jet à 256 entrées, erreur
  <= 2/255) -> valeurs dans [0, 1] ; moitié centrale de l'axe Doppler gardée et moyennée en p = 64
  bandes ; une observation par colonne de temps (T = 1475, colonnes fortement corrélées) ; 7 copies
  exactes (MD5) retirées ; 1 enregistrement exclu (une bande constante) -> 645 enregistrements.
Gaussienne : moyenne et covariance empiriques en 1/T sur les colonnes de temps (log10 du
  conditionnement : médiane 5.4).
Découpage : un participant laissé de côté par pli (4 participants, déduits du nom de fichier, convention
  de spdnet-datasets non documentée par la source) : le seul découpage groupé par sujet ici, mais avec 4
  groupes seulement. Centres : tous convergés (|grad| <= 1e-6).
""", [run_block("p = 64, toutes méthodes", l, f, p, list(CI4R_CLASSES), "un participant de test par pli")]))

    # HAR
    har = np.load(HAR)
    activities = ["WALKING", "UPSTAIRS", "DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
    train_counts = np.bincount(np.loadtxt(HAR_DATA / "train" / "y_train.txt", dtype=int) - 1, minlength=6)
    preds = {m: har[f"dist2_{k}"].argmin(axis=1) for m, k in
             (("dF", "dF"), ("c", "delta_c"), ("perp", "delta_perp"), ("cov_only", "cov_only"), ("mean_only", "mean_only"))}
    parts.append(section("UCI HAR -- ACTIVITÉS HUMAINES (accéléromètre et gyroscope de smartphone ; run de fisher-rao)", """
Données : UCI HAR, fenêtres de 128 instants (2.56 s à 50 Hz), 6 activités, 30 sujets ; découpage officiel :
  21 sujets d'entraînement (7352 fenêtres), 9 sujets de test (2947 fenêtres).
Prétraitements : canaux total_acc x/y/z et body_gyro x/y/z (n = 6) ; aucun autre.
Gaussienne : moyenne et covariance empiriques non biaisées (1/(n-1)) des 128 instants d'une fenêtre.
Centres : moyenne de Karcher pour d_F (avec backtracking), moyennes de Fréchet pour delta_c / delta_perp ;
  pas de d_0 dans ce run. Run fait dans fisher-rao (commit 6c2f31c), scripts/run_har_classification.py.
Écart-type : sur les 9 sujets de test (le modèle est entraîné une seule fois, sur les 21 autres sujets).
""", [run_block("Découpage officiel, statistiques par sujet de test", har["test_labels"], har["test_subjects"], preds,
                activities, "sujets de test", train_counts=train_counts)]))

    # Incomplete runs
    rows = []
    for title, path, names in (
            ("HyperLeaf Heerup / Kvium, p = 51", "run_hyperleaf_heerup_kvium_p51_fold0", ["Heerup", "Kvium"]),
            ("HyperLeaf Heerup / Sheriff, p = 51", "run_hyperleaf_heerup_sheriff_p51_fold0", ["Heerup", "Sheriff"]),
            ("HyperLeaf Rembrandt / Kvium, p = 51", "run_hyperleaf_rembrandt_kvium_p51_fold0", ["Rembrandt", "Kvium"]),
            ("HyperLeaf Kvium / Sheriff, p = 51", "run_hyperleaf_kvium_sheriff_p51", ["Kvium", "Sheriff"]),
            ("HyperLeaf 4 cultivars, p = 51", "run_hyperleaf_4cultivars_p51_fold0", ["Heerup", "Kvium", "Rembrandt", "Sheriff"]),
            ("HyperLeaf Heerup / Rembrandt, p = 12, d_F", "run_hyperleaf_dF_p12", ["Heerup", "Rembrandt"])):
        r = json.loads((Path("output") / path / "results.json").read_text(encoding="utf-8"))
        fold = r["folds"][0]
        counts = r["data"]["class_counts"]
        accs = "  ".join(f"{NAMES[m]} {v['metrics']['accuracy']:.3f} (F1 {v['metrics']['macro_f1']:.3f})"
                         for m, v in fold["methods"].items())
        rows.append(f"  {title} : " + ", ".join(f"{n} {c}" for n, c in zip(names, counts))
                    + f" ; pli 0 seul, {fold['n_test']} en test\n    {accs}")
    parts.append(section("RUNS INCOMPLETS (un seul pli : pas d'écart-type possible)", """
Mêmes prétraitements que les sections correspondantes. Chiffres du pli 0 seulement, à ne pas comparer
directement aux moyennes sur 5 plis (pour Rembrandt / Sheriff, le pli 0 donnait 0.807 / 0.819 / 0.795
contre 0.716 / 0.748 / 0.701 en moyenne sur 5 plis).
""", ["\n".join(rows) + "\n",
      "  Non repris ici : blé, d_0 avec centres convergés + règle Gamma (pli 0 : 0.643 et 0.522) ; riz, témoin\n"
      "  brut à bandes 88-133 retirées (pli 0 seul) ; BreizhCrops : chargement et exploration faits, aucune\n"
      "  classification lancée.\n"]))

    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"written {OUT}")


if __name__ == "__main__":
    main()
