"""
Calibrage (ch. 8) : du score et des CHR à la PD réglementaire.

Niveau retenu : la CHR de chaque segment (unité homogène de risque, ch. 7). La PD calibrée de chaque CHR
la rattache ensuite à l'échelle maître commune (7.5), qui n'est plus qu'une grille de bornes de PD.

- 8.4 : taux de défaut par période et Long Run Average (LRA) ;
- 8.5 : méthodes de calibrage (fréquence observée, LRA, régression logistique, recalage de l'intercept,
  régression isotone, approche bayésienne / crédibilité) ;
- 8.6 : vérification (Brier et décomposition de Murphy, tests binomial et de Jeffreys, Hosmer-Lemeshow,
  diagramme de calibration) ;
- PD finale : LRA de chaque CHR rendu croissant avec la CHR, puis grade de l'échelle maître.
  Le Margin of Conservatism (8.7) n'est pas appliqué.

Toutes les fonctions prennent un DataFrame polars au format commun des notebooks 5 et 6 (une ligne par dossier
et par date) ; les noms de colonnes sont des paramètres.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import optimize, stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from utils.echelle_maitre import BORNES_ECHELLE, affecter_grade, echelle_maitre

EPS = 1e-6


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sigmoide(x) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


# ---------------------------------------------------------------------------
# 8.4 — Taux de défaut par période et Long Run Average
# ---------------------------------------------------------------------------

def taux_par_periode(df: pl.DataFrame, groupe: list[str], date_col: str = "datdelhis",
                     target: str = "ddefaut_ndb") -> pl.DataFrame:
    """Effectif, nombre de défauts et taux de défaut par groupe et par mois."""
    return (
        df.with_columns(pl.col(date_col).cast(pl.Date).dt.truncate("1mo").alias("periode"))
        .group_by([*groupe, "periode"])
        .agg(n=pl.len(), n_defaut=pl.col(target).sum())
        .with_columns(taux=pl.col("n_defaut") / pl.col("n"))
        .sort([*groupe, "periode"])
    )


def long_run_average(df: pl.DataFrame, groupe: list[str], date_col: str = "datdelhis",
                     target: str = "ddefaut_ndb") -> pl.DataFrame:
    """LRA de chaque groupe : moyenne simple des taux de défaut mensuels (chaque période pèse autant,
    quel que soit son effectif). Donne aussi la fréquence observée sur toute la période (`taux_global`)
    et la dispersion des taux mensuels."""
    mensuel = taux_par_periode(df, groupe, date_col, target)
    return (
        mensuel.group_by(groupe)
        .agg(
            n_periodes=pl.len(),
            n=pl.col("n").sum(),
            n_defaut=pl.col("n_defaut").sum(),
            lra=pl.col("taux").mean(),
            ecart_type_mensuel=pl.col("taux").std(),
            taux_min=pl.col("taux").min(),
            taux_max=pl.col("taux").max(),
        )
        .with_columns(taux_global=pl.col("n_defaut") / pl.col("n"))
        .sort(groupe)
    )


# ---------------------------------------------------------------------------
# 8.5 — Méthodes de calibrage
# ---------------------------------------------------------------------------

def ajuster_logit_score(pd_score, y):
    """Régression logistique de la cible sur le logit de la probabilité du modèle (recalibrage de Platt).
    Renvoie une fonction pd_score -> PD calibrée."""
    x = _logit(pd_score).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(x, np.asarray(y, dtype=int))
    return lambda p: lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


def recaler_intercept(pd, cible: float) -> tuple[np.ndarray, float]:
    """Correction de l'intercept (1.3) : décale le logit de toutes les PD d'une même constante pour que
    leur moyenne soit égale à `cible` (par exemple le LRA du segment). L'ordre des PD est conservé.
    Renvoie les PD recalées et le décalage appliqué."""
    z = _logit(pd)
    delta = optimize.brentq(lambda d: _sigmoide(z + d).mean() - cible, -20, 20)
    return _sigmoide(z + delta), float(delta)


def ajuster_isotone(score, y):
    """Régression isotone de la cible sur le score (PD croissante avec le score).
    Renvoie une fonction score -> PD calibrée."""
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=EPS, y_max=1 - EPS)
    iso.fit(np.asarray(score, dtype=float), np.asarray(y, dtype=float))
    return lambda s: iso.predict(np.asarray(s, dtype=float))


def pd_bayesienne(n_defaut, n, pd_prior, force: float) -> np.ndarray:
    """Estimateur bayésien (loi a priori bêta) ou de crédibilité : (d + k·PD_prior) / (n + k).
    `force` (k) est le nombre d'observations « équivalentes » donné à l'a priori : plus la classe est petite,
    plus sa PD est ramenée vers `pd_prior`."""
    n_defaut, n = np.asarray(n_defaut, dtype=float), np.asarray(n, dtype=float)
    return (n_defaut + force * np.asarray(pd_prior, dtype=float)) / (n + force)


def forcer_monotonie(pd, poids=None) -> np.ndarray:
    """Rend une suite de PD croissante dans l'ordre donné (CHR 1, 2, ...) par regroupement des classes
    voisines qui ne respectent pas l'ordre (pool adjacent violators), pondéré par `poids`."""
    pd = np.asarray(pd, dtype=float)
    iso = IsotonicRegression(increasing=True)
    return iso.fit_transform(np.arange(len(pd)), pd, sample_weight=poids)


def table_methodes(df: pl.DataFrame, segment_col: str = "segment", classe_col: str = "chr",
                   date_col: str = "datdelhis", target: str = "ddefaut_ndb",
                   pd_col: str = "pd_score", score_col: str = "pd_score",
                   force_bayes: float = 1000.0) -> tuple[pl.DataFrame, dict]:
    """PD de chaque classe (segment × CHR) selon les méthodes de 8.5, estimées sur `df` :
    - `freq_observee` : taux de défaut sur toute la période ;
    - `lra` : moyenne des taux mensuels ;
    - `logit` : régression logistique sur le logit de `pd_col`, moyenne par classe ;
    - `logit_recale_lra` : PD du modèle recalées (intercept) sur le LRA du segment, moyenne par classe ;
    - `isotone` : régression isotone sur `score_col`, moyenne par classe ;
    - `bayes_lra` : LRA de la classe ramené vers le LRA du segment (force `force_bayes`).
    Renvoie la table et les fonctions ajustées par segment (pour les appliquer à une autre base)."""
    groupe = [segment_col, classe_col]
    lra_cl = long_run_average(df, groupe, date_col, target)
    lra_seg = long_run_average(df, [segment_col], date_col, target).select(
        segment_col, pl.col("lra").alias("lra_segment"))

    morceaux, modeles = [], {}
    for seg in df[segment_col].unique().sort().to_list():
        d = df.filter(pl.col(segment_col) == seg)
        y = d[target].to_numpy()
        f_logit = ajuster_logit_score(d[pd_col].to_numpy(), y)
        f_iso = ajuster_isotone(d[score_col].to_numpy(), y)
        cible = float(lra_seg.filter(pl.col(segment_col) == seg)["lra_segment"][0])
        p_recale, delta = recaler_intercept(d[pd_col].to_numpy(), cible)
        modeles[seg] = {"logit": f_logit, "isotone": f_iso, "delta_intercept": delta, "lra_segment": cible}
        morceaux.append(d.select(groupe).with_columns(
            p_logit=pl.Series(f_logit(d[pd_col].to_numpy())),
            p_recale=pl.Series(p_recale),
            p_iso=pl.Series(f_iso(d[score_col].to_numpy())),
        ))
    indiv = pl.concat(morceaux).group_by(groupe).agg(
        logit=pl.col("p_logit").mean(),
        logit_recale_lra=pl.col("p_recale").mean(),
        isotone=pl.col("p_iso").mean(),
    )
    t = (
        lra_cl.join(lra_seg, on=segment_col, how="left")
        .join(indiv, on=groupe, how="left")
        .with_columns(freq_observee=pl.col("taux_global"))
        .sort(groupe)
    )
    t = t.with_columns(bayes_lra=pl.Series(pd_bayesienne(
        t["lra"].to_numpy() * t["n"].to_numpy(), t["n"].to_numpy(), t["lra_segment"].to_numpy(), force_bayes)))
    cols = [*groupe, "n_periodes", "n", "n_defaut", "freq_observee", "lra", "logit",
            "logit_recale_lra", "isotone", "bayes_lra", "lra_segment", "ecart_type_mensuel", "taux_min", "taux_max"]
    return t.select(cols), modeles


def appliquer_pd_classes(df: pl.DataFrame, table: pl.DataFrame, colonnes: list[str],
                         groupe: list[str] = ("segment", "chr")) -> pl.DataFrame:
    """Ajoute à chaque dossier la PD de sa classe pour chacune des `colonnes` de `table`."""
    groupe = list(groupe)
    return df.join(table.select([*groupe, *colonnes]), on=groupe, how="left")


# ---------------------------------------------------------------------------
# 8.6 — Vérifier le calibrage
# ---------------------------------------------------------------------------

def brier_murphy(y, p) -> dict:
    """Brier score et décomposition de Murphy : BS = fiabilité − résolution + incertitude.
    Les groupes de la décomposition sont les valeurs distinctes de PD (une par classe) : l'identité est alors
    exacte. Fiabilité faible = PD proches des taux observés ; résolution forte = classes bien séparées."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    n, o_bar = len(y), y.mean()
    valeurs, inv = np.unique(p, return_inverse=True)
    n_k = np.bincount(inv)
    o_k = np.bincount(inv, weights=y) / n_k
    fiab = float(np.sum(n_k * (valeurs - o_k) ** 2) / n)
    reso = float(np.sum(n_k * (o_k - o_bar) ** 2) / n)
    incert = float(o_bar * (1 - o_bar))
    return {"brier": float(np.mean((p - y) ** 2)), "fiabilite": fiab, "resolution": reso,
            "incertitude": incert, "n_groupes": int(len(valeurs))}


def evaluer_methodes(df: pl.DataFrame, colonnes: list[str], target: str = "ddefaut_ndb",
                     segment_col: str = "segment") -> pl.DataFrame:
    """Brier, décomposition de Murphy et écart de niveau (PD moyenne − taux observé) de chaque colonne de PD,
    par segment et sur le portefeuille."""
    lignes = []
    for seg in [*df[segment_col].unique().sort().to_list(), "Portefeuille"]:
        d = df if seg == "Portefeuille" else df.filter(pl.col(segment_col) == seg)
        y = d[target].to_numpy()
        for c in colonnes:
            p = d[c].to_numpy()
            lignes.append({"segment": seg, "methode": c, **brier_murphy(y, p),
                           "pd_moyenne": float(p.mean()), "taux_observe": float(y.mean()),
                           "ecart_niveau": float(p.mean() - y.mean())})
    return pl.DataFrame(lignes)


def _wilson(d, n, z: float = 1.96):
    d, n = np.asarray(d, dtype=float), np.maximum(np.asarray(n, dtype=float), 1)
    p = d / n
    c = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return c - h, c + h


def test_binomial(n_defaut, n, pd) -> np.ndarray:
    """p-value unilatérale H0 « la PD n'est pas sous-estimée » : P(D ≥ d) sous Binomiale(n, PD)."""
    return stats.binom.sf(np.asarray(n_defaut) - 1, np.asarray(n), np.asarray(pd, dtype=float))


def test_jeffreys(n_defaut, n, pd) -> np.ndarray:
    """Test de Jeffreys (BCE) : p-value = F_Beta(d + 1/2, n − d + 1/2)(PD).
    Petite p-value = taux observé nettement au-dessus de la PD (PD sous-estimée)."""
    d, n = np.asarray(n_defaut, dtype=float), np.asarray(n, dtype=float)
    return stats.beta.cdf(np.asarray(pd, dtype=float), d + 0.5, n - d + 0.5)


def table_backtest(df: pl.DataFrame, groupe: list[str], pd_col: str, target: str = "ddefaut_ndb",
                   seuils: tuple[float, float] = (0.05, 0.01)) -> pl.DataFrame:
    """Pour chaque groupe : effectif, défauts, taux observé et IC de Wilson, PD moyenne, tests binomial et de
    Jeffreys, et feu (vert : p ≥ 5 % ; orange : 1 % ≤ p < 5 % ; rouge : p < 1 %, sur Jeffreys)."""
    t = df.group_by(groupe).agg(
        n=pl.len(), n_defaut=pl.col(target).sum(), pd_moyenne=pl.col(pd_col).mean()
    ).sort(groupe)
    d, n, p = t["n_defaut"].to_numpy(), t["n"].to_numpy(), t["pd_moyenne"].to_numpy()
    bas, haut = _wilson(d, n)
    pj = test_jeffreys(d, n, p)
    feu = np.where(pj >= seuils[0], "vert", np.where(pj >= seuils[1], "orange", "rouge"))
    return t.with_columns(
        taux_observe=pl.Series(d / n), ic_bas=pl.Series(bas), ic_haut=pl.Series(haut),
        p_binomial=pl.Series(test_binomial(d, n, p)), p_jeffreys=pl.Series(pj), feu=pl.Series(feu),
    ).select([*groupe, "n", "n_defaut", "pd_moyenne", "taux_observe", "ic_bas", "ic_haut",
              "p_binomial", "p_jeffreys", "feu"])


def hosmer_lemeshow(table: pl.DataFrame, estime_sur_meme_base: bool = False) -> dict:
    """Test de Hosmer-Lemeshow sur une table de backtest (une ligne par classe) :
    χ² = Σ (d − n·PD)² / (n·PD·(1 − PD)). Degrés de liberté : nombre de classes (validation sur une autre base)
    ou nombre de classes − 2 (PD estimées sur la même base)."""
    d, n, p = (table[c].to_numpy().astype(float) for c in ("n_defaut", "n", "pd_moyenne"))
    p = np.clip(p, EPS, 1 - EPS)
    chi2 = float(np.sum((d - n * p) ** 2 / (n * p * (1 - p))))
    ddl = len(d) - 2 if estime_sur_meme_base else len(d)
    return {"chi2": chi2, "ddl": ddl, "p_value": float(stats.chi2.sf(chi2, max(ddl, 1)))}


def plot_calibration(table: pl.DataFrame, ax, titre: str = "", etiquette=None, echelle_log: bool = True):
    """Diagramme de calibration : taux observé (IC de Wilson) contre PD moyenne, une marque par classe."""
    x, y = table["pd_moyenne"].to_numpy(), table["taux_observe"].to_numpy()
    err = np.vstack([y - table["ic_bas"].to_numpy(), table["ic_haut"].to_numpy() - y])
    ax.errorbar(x, y, yerr=np.clip(err, 0, None), fmt="o", capsize=3)
    if etiquette is not None:
        for xi, yi, e in zip(x, y, table[etiquette].to_list()):
            ax.annotate(str(e), (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=8)
    lim = [min(x.min(), max(y.min(), EPS)) * 0.7, max(x.max(), y.max()) * 1.4]
    ax.plot(lim, lim, ls="--", color="grey", lw=1)
    if echelle_log:
        ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("PD calibrée"); ax.set_ylabel("Taux de défaut observé"); ax.set_title(titre)
    return ax


# ---------------------------------------------------------------------------
# PD finale et échelle maître
# ---------------------------------------------------------------------------

def monotonie_par_segment(table: pl.DataFrame, pd_col: str, nom: str, segment_col: str = "segment",
                          classe_col: str = "chr") -> pl.DataFrame:
    """Ajoute la colonne `nom` : `pd_col` rendue croissante avec la CHR dans chaque segment
    (`forcer_monotonie`, pondérée par l'effectif `n`)."""
    morceaux = []
    for s in table[segment_col].unique(maintain_order=True).to_list():
        d = table.filter(pl.col(segment_col) == s).sort(classe_col)
        morceaux.append(d.with_columns(pl.Series(nom, forcer_monotonie(d[pd_col].to_numpy(), d["n"].to_numpy()))))
    return pl.concat(morceaux)


def rattacher_echelle(table: pl.DataFrame, pd_col: str = "pd_finale",
                      bornes: list[float] = BORNES_ECHELLE) -> pl.DataFrame:
    """Grade de l'échelle maître commune (7.5) de chaque classe, à partir de sa PD calibrée."""
    em = echelle_maitre(bornes)
    return table.with_columns(
        grade_calibre=pl.Series(affecter_grade(table[pd_col].to_numpy(), bornes)).cast(pl.Int64)
    ).join(em.rename({"grade": "grade_calibre"}), on="grade_calibre", how="left")


def exporter_calibrage(table: pl.DataFrame, chemin: str | Path, parametres: dict) -> Path:
    """Exporte la table de calibrage (une ligne par segment × CHR) en JSON, avec les paramètres retenus."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps({"parametres": parametres, "classes": table.to_dicts()},
                                 indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return chemin
