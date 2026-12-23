"""
Grille de score : traduction des coefficients de la régression logistique en points (chapitre 6).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from utils.binning import appliquer_regle


def _coefficients(res, groupes: dict[str, list[int]], ordres: dict[str, list[str]]) -> pl.DataFrame:
    """Une ligne par variable et par classe : coefficient de la classe (0 pour la classe de référence)."""
    beta = np.asarray(res.params)[1:]
    lignes = []
    for v, idx in groupes.items():
        lignes.append({"variable": v, "classe": ordres[v][0], "coefficient": 0.0, "reference": True})
        for c, j in zip(ordres[v][1:], idx):
            lignes.append({"variable": v, "classe": c, "coefficient": float(beta[j]), "reference": False})
    return pl.DataFrame(lignes)


def parametres_pdo(score_ref: float = 600, odds_ref: float = 50, pdo: float = 20) -> tuple[float, float]:
    """Méthode PDO (6.2) : score = Offset + Factor × ln(cote), avec cote = P(sain) / P(défaut).
    Factor = PDO / ln 2 (la cote double tous les PDO points) ; Offset = score_ref − Factor × ln(odds_ref)
    (une cote de odds_ref contre 1 correspond au score score_ref)."""
    factor = pdo / np.log(2)
    return factor, score_ref - factor * np.log(odds_ref)


def grille_pdo(res, groupes: dict[str, list[int]], ordres: dict[str, list[str]], score_ref: float = 600,
               odds_ref: float = 50, pdo: float = 20, arrondi: bool = True) -> pl.DataFrame:
    """Grille de score par la méthode PDO. ln(cote) = −(β0 + Σ βj) : chaque classe reçoit
    −Factor × β (le risque fait perdre des points) plus une part égale de (Offset − Factor × β0)
    répartie entre les variables. Score élevé = risque faible."""
    factor, offset = parametres_pdo(score_ref, odds_ref, pdo)
    beta0, k = float(np.asarray(res.params)[0]), len(groupes)
    g = _coefficients(res, groupes, ordres).with_columns(
        points=-pl.col("coefficient") * factor + (offset - factor * beta0) / k)
    return g.with_columns(pl.col("points").round(0).cast(pl.Int64)) if arrondi else g


def grille_normalisee(res, groupes: dict[str, list[int]], ordres: dict[str, list[str]], total: float = 1000,
                      arrondi: bool = True) -> pl.DataFrame:
    """Grille par normalisation des coefficients (6.3) : dans chaque variable, la classe la plus risquée
    reçoit 0 point et la moins risquée (la référence) le maximum ; les maxima sont proportionnels à l'étendue
    des coefficients de la variable et somment à `total`. Score de 0 (pire profil) à `total` (meilleur)."""
    g = _coefficients(res, groupes, ordres)
    etendue = g.group_by("variable").agg(beta_max=pl.col("coefficient").max())
    somme = etendue["beta_max"].sum()
    g = g.join(etendue, on="variable").with_columns(
        points=(pl.col("beta_max") - pl.col("coefficient")) / somme * total).drop("beta_max")
    return g.with_columns(pl.col("points").round(0).cast(pl.Int64)) if arrondi else g


def contributions_grille(df: pl.DataFrame, res, groupes: dict[str, list[int]], ordres: dict[str, list[str]],
                         regles: dict[str, dict], total: float = 1000) -> pl.DataFrame:
    """Contributions des variables sur la grille normalisée 0–1000 (cours 6.3.3 et 6.4), évaluées sur `df` (train) :
    - CTR_pct = max_k SC(j, k) / (total / 100), poids maximal théorique dans l'échelle (somme = 100 %) ;
    - q = sigma_j / Σ_v sigma_v, part effective dans la dispersion du score pondérée par les effectifs observés
      (rigoureusement identique entre grille PDO et grille normalisée)."""
    g = grille_normalisee(res, groupes, ordres, total=total, arrondi=False)
    parts = pl.concat([
        appliquer_regle(df, v, regles[v])
        .group_by("classe")
        .agg(n=pl.len())
        .with_columns(variable=pl.lit(v), part=pl.col("n") / df.height)
        .select("variable", "classe", "n", "part")
        for v in groupes
    ])
    t = g.join(parts, on=["variable", "classe"], how="left").with_columns(
        pl.col("n").fill_null(0), pl.col("part").fill_null(0.0)
    )
    moy = (pl.col("part") * pl.col("points")).sum().over("variable") / pl.col("part").sum().over("variable")
    par_var = (
        t.with_columns(moyenne=moy)
        .group_by("variable", maintain_order=True)
        .agg(
            n_modalites=pl.len(),
            note_max=pl.col("points").max(),
            note_moyenne=pl.col("moyenne").first(),
            sigma=(((pl.col("points") - pl.col("moyenne")) ** 2 * pl.col("part")).sum() / pl.col("part").sum()).sqrt(),
        )
    )
    return par_var.with_columns(
        CTR_pct=pl.col("note_max") / (total / 100.0),
        q=pl.col("sigma") / pl.col("sigma").sum(),
    ).sort("q", descending=True)


def appliquer_grille(df: pl.DataFrame, grille: pl.DataFrame, regles: dict[str, dict]) -> pl.Series:
    """Score de chaque ligne : somme des points des classes de ses variables."""
    total = np.zeros(df.height)
    for v in grille["variable"].unique(maintain_order=True):
        pts = dict(zip(*grille.filter(pl.col("variable") == v).select("classe", "points").to_dict(as_series=False).values()))
        classe = appliquer_regle(df, v, regles[v])["classe"]
        total += classe.replace_strict(pts, return_dtype=pl.Float64).to_numpy()
    return pl.Series("score", total)


def score_vers_pd(score, score_ref: float = 600, odds_ref: float = 50, pdo: float = 20) -> np.ndarray:
    """PD correspondant à un score PDO : cote = exp((score − Offset) / Factor), PD = 1 / (1 + cote)."""
    factor, offset = parametres_pdo(score_ref, odds_ref, pdo)
    return 1 / (1 + np.exp((np.asarray(score, dtype=float) - offset) / factor))


def taux_par_tranche(score, y, n_tranches: int = 10) -> pl.DataFrame:
    """Taux de défaut par tranche de score (quantiles, tranche 1 = scores les plus faibles = plus risqués).
    Le taux doit décroître quand le score augmente ; `part_defauts_cumulee` montre la concentration des défauts."""
    d = pl.DataFrame({"score": np.asarray(score, dtype=float), "y": np.asarray(y)})
    d = d.with_columns(tranche=(pl.col("score").rank("ordinal") * n_tranches / d.height).ceil().cast(pl.Int64))
    t = (d.group_by("tranche").agg(score_min=pl.col("score").min(), score_max=pl.col("score").max(), n=pl.len(),
                                   n_defaut=pl.col("y").sum(), taux_defaut=pl.col("y").mean())
         .sort("tranche"))
    return t.with_columns(part_defauts_cumulee=pl.col("n_defaut").cum_sum() / pl.col("n_defaut").sum())


# ===========================================================================
# Grille à partir d'une table de coefficients (méthode du segment SM)
# ===========================================================================

def offset_factor(points0: float = 600, odds0: float = 50, pdo: float = 20) -> tuple[float, float]:
    """Factor = PDO / ln 2 ; Offset = Points0 − Factor × ln(odds0) (cours 6.2.3)."""
    factor = pdo / np.log(2)
    return points0 - factor * np.log(odds0), factor


def grille_pdo_coefs(coefs: pl.DataFrame, beta0: float, points0: float = 600, odds0: float = 50, pdo: float = 20,
               arrondi: bool = False) -> pl.DataFrame:
    """Points par modalité (cours 6.2.4) : (Offset − Factor·β0) / p − Factor·β_jk.
    `coefs` : colonnes variable, classe, beta (référence comprise, β = 0)."""
    offset, factor = offset_factor(points0, odds0, pdo)
    p = coefs["variable"].n_unique()
    pts = (offset - factor * beta0) / p - factor * pl.col("beta")
    return coefs.select("variable", "classe", "beta").with_columns(points=pts.round(0) if arrondi else pts)


def grille_normalisation(coefs: pl.DataFrame, total: float = 1000, arrondi: bool = False) -> pl.DataFrame:
    """Note de la modalité (cours 6.3.2) : SC(j,k) = total × (R_j − β_jk) / Σ_v R_v, avec R_j = max_k β_jk.
    La modalité la plus risquée de chaque variable vaut 0, la moins risquée R_j × total / Σ R."""
    c = coefs.select("variable", "classe", "beta").with_columns(R=pl.col("beta").max().over("variable"))
    somme_r = c.group_by("variable").agg(pl.col("R").first())["R"].sum()
    sc = total * (pl.col("R") - pl.col("beta")) / somme_r
    return c.with_columns(points=sc.round(0) if arrondi else sc).drop("R")


def contributions(grille: pl.DataFrame, parts: pl.DataFrame, total: float = 1000) -> pl.DataFrame:
    """CTR_j = max_k SC(j,k) / (total/100) et q_j = σ_j / Σ σ_v, σ_j écart-type pondéré des notes (cours 6.3.3).
    `parts` : colonnes variable, classe, part (part de la population dans la classe)."""
    g = grille.join(parts, on=["variable", "classe"], how="left").with_columns(pl.col("part").fill_null(0))
    moy = (pl.col("part") * pl.col("points")).sum().over("variable") / pl.col("part").sum().over("variable")
    par_var = (
        g.with_columns(moyenne=moy)
        .group_by("variable", maintain_order=True)
        .agg(note_max=pl.col("points").max(), moyenne=pl.col("moyenne").first(),
             sigma=(((pl.col("points") - pl.col("moyenne")) ** 2 * pl.col("part")).sum() / pl.col("part").sum()).sqrt())
    )
    return par_var.with_columns(CTR=pl.col("note_max") / (total / 100),
                                q=pl.col("sigma") / pl.col("sigma").sum()).sort("q", descending=True)


def parts_classes(df_classes: pl.DataFrame, variables: list[str]) -> pl.DataFrame:
    """Part de la population dans chaque classe de chaque variable."""
    return pl.concat([
        df_classes.group_by(pl.col(v).cast(pl.Int64).alias("classe")).agg(n=pl.len())
        .with_columns(variable=pl.lit(v), part=pl.col("n") / pl.col("n").sum()).select("variable", "classe", "part")
        for v in variables
    ])


def noter(df_classes: pl.DataFrame, grille: pl.DataFrame, nom: str = "score") -> pl.DataFrame:
    """Ajoute le score en points : somme des points des modalités de l'individu. Une classe absente de la grille
    (jamais observée en apprentissage) reçoit les points de la classe la plus risquée de la variable."""
    exprs = []
    for v in grille["variable"].unique(maintain_order=True).to_list():
        g = grille.filter(pl.col("variable") == v)
        pire = float(g.sort("classe")["points"][-1])
        exprs.append(pl.col(v).cast(pl.Int64)
                     .replace_strict(dict(zip(g["classe"].to_list(), g["points"].to_list())), default=pire,
                                     return_dtype=pl.Float64))
    return df_classes.with_columns(pl.sum_horizontal(exprs).alias(nom))


def scorer_nouvelle_base(df_brut: pl.DataFrame, decoupages: dict, fusions: dict, grille: pl.DataFrame,
                         variables_quali: list[str] | None = None, nom: str = "score") -> pl.DataFrame:
    """Applique à une nouvelle base (par exemple l'échantillon Out-of-Time) toute la chaîne apprise en
    apprentissage, sans rien réestimer : manquant des qualitatives → "missing", découpages du ch. 4,
    fusions du ch. 5, grille du ch. 6."""
    from utils.binning import appliquer_decoupages
    from utils.models import appliquer_fusions
    variables = grille["variable"].unique(maintain_order=True).to_list()
    d = df_brut
    if variables_quali:
        d = d.with_columns(pl.col(c).cast(pl.String).fill_null("missing") for c in variables_quali if c in d.columns)
    d = appliquer_decoupages(d, {v: decoupages[v] for v in variables})
    d = appliquer_fusions(d, {v: {int(a): int(b) for a, b in m.items()} for v, m in fusions.items() if v in variables})
    return noter(d, grille, nom)


def plot_grille(grille: pl.DataFrame, titre: str = "", n_cols: int = 3):
    """Points par classe pour chaque variable de la grille."""
    variables = grille["variable"].unique(maintain_order=True).to_list()
    n_rows = int(np.ceil(len(variables) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.3 * n_cols, 2.8 * n_rows), squeeze=False)
    for ax, v in zip(axes.flat, variables):
        g = grille.filter(pl.col("variable") == v).sort("classe")
        ax.bar(g["classe"].cast(pl.String).to_list(), g["points"].to_list(), color="#4C72B0")
        for x, y in zip(range(g.height), g["points"].to_list()):
            ax.text(x, y, f"{y:.0f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(v, fontsize=9)
        ax.set_xlabel("classe")
    for ax in list(axes.flat)[len(variables):]:
        ax.axis("off")
    fig.suptitle(titre)
    fig.tight_layout()
    return fig


def plot_distribution_score(score, y, titre: str = "", bins: int = 40):
    """Distribution du score en points chez les sains et chez les défauts (densités)."""
    score, y = np.asarray(score), np.asarray(y)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(score[y == 0], bins=bins, density=True, alpha=0.6, label="sains",edgecolor="none")
    ax.hist(score[y == 1], bins=bins, density=True, alpha=0.6, label="défauts",edgecolor="none")
    ax.set(xlabel="score (points)", ylabel="densité", title=titre)
    ax.legend()
    fig.tight_layout()
    return fig
