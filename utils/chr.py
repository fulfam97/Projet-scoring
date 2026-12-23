"""
Classes homogènes de risque (chapitre 7) : construction à partir du score d'un segment, contrôles
de stabilité, d'hétérogénéité entre classes et d'homogénéité interne. Fonctions indépendantes du segment :
elles s'appliquent telles quelles aux CHR de SA, SB et SM.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import polars as pl
from scipy import stats

from utils.binning import appliquer_regle, bornes_fines, bornes_quantiles, psi_mensuel, regrouper, stabilite_regle
from utils.models import performance


# ---------------------------------------------------------------------------
# Construction des classes (7.1)
# ---------------------------------------------------------------------------

def chr_par_regroupement(df: pl.DataFrame, score: str, target: str, date: str, n_fin: int = 30,
                         part_min: float = 0.05, defauts_min: int = 20, ecart_min: float = 0.3,
                         bornes_fines: list[float] | None = None) -> dict:
    """CHR par fusion progressive : découpage fin du score (quantiles, ou bornes fournies, par exemple celles
    de Jenks), puis fusion des classes voisines qui ne respectent pas les règles (effectif, défauts, monotonie,
    écart de risque ≥ ecart_min chaque mois). Renvoie une règle de découpage du score (format du binning)."""
    bornes = bornes_fines if bornes_fines is not None else bornes_quantiles(df, score, n_fin)
    fine = {"type": "num", "bornes": sorted(bornes), "missing": None}
    methode = "jenks + regroupement" if bornes_fines is not None else "quantiles + regroupement"
    return regrouper(df, score, target, fine, date, part_min, defauts_min, ecart_min, monotone=True) | {"methode": methode}


def _jenks(valeurs: np.ndarray, poids: np.ndarray, k: int) -> tuple[list[int], float]:
    """Partition optimale de Fisher-Jenks de valeurs triées pondérées en k groupes (programmation dynamique) :
    minimise la somme des variances intra-groupes. Renvoie les indices de début des groupes 2..k et la SSW."""
    m = len(valeurs)
    W, S1, S2 = (np.concatenate([[0], np.cumsum(x)]) for x in (poids, poids * valeurs, poids * valeurs ** 2))

    def ssw(i, j):                                  # groupe des valeurs i..j-1
        w = W[j] - W[i]
        return S2[j] - S2[i] - (S1[j] - S1[i]) ** 2 / w if w > 0 else 0.0

    cout = np.full((k + 1, m + 1), np.inf); cout[0, 0] = 0.0
    arg = np.zeros((k + 1, m + 1), dtype=int)
    for g in range(1, k + 1):
        for j in range(g, m + 1):
            meilleurs = [(cout[g - 1, i] + ssw(i, j), i) for i in range(g - 1, j)]
            cout[g, j], arg[g, j] = min(meilleurs)
    debuts, j = [], m
    for g in range(k, 0, -1):
        i = arg[g, j]; debuts.append(i); j = i
    return sorted(debuts)[1:], float(cout[k, m])


def chr_jenks(df: pl.DataFrame, score: str, pd_col: str, k: int) -> tuple[dict, float]:
    """CHR par l'algorithme de Jenks (natural breaks) appliqué à la PD prédite : les coupures minimisent la
    variance de la PD à l'intérieur des classes. Renvoie la règle de découpage du score et le GVF
    (goodness of variance fit = 1 − variance intra / variance totale, proche de 1 = classes homogènes)."""
    t = df.group_by(score).agg(pd=pl.col(pd_col).mean(), n=pl.len()).sort(score)
    v, w, s = t["pd"].to_numpy(), t["n"].to_numpy().astype(float), t[score].to_numpy()
    debuts, sswk = _jenks(v, w, k)
    sst = float((w * (v - np.average(v, weights=w)) ** 2).sum())
    bornes = [float((s[i - 1] + s[i]) / 2) for i in debuts]          # coupure entre deux valeurs de score observées
    return {"type": "num", "bornes": bornes, "missing": None, "methode": f"jenks k={k}"}, 1 - sswk / sst


# ---------------------------------------------------------------------------
# Description et contrôles (7.2 à 7.4, 7.6)
# ---------------------------------------------------------------------------

def _wilson(n_defaut, n, z: float = 1.96):
    p = n_defaut / n
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    demi = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return centre - demi, centre + demi


def table_chr(df: pl.DataFrame, score: str, target: str, regle: dict, pd_col: str | None = None) -> pl.DataFrame:
    """Une ligne par CHR, numérotées de 1 (score le plus élevé, la moins risquée) à K dans l'ordre du score :
    bornes de score, effectif, défauts, taux de défaut et intervalle de Wilson à 95 %, part de population,
    PD prédite moyenne si fournie. La numérotation suit la règle et non le taux observé, pour qu'une inversion
    sur un autre échantillon (test, OOT) reste visible."""
    d = appliquer_regle(df, score, regle).with_columns(df[target].alias("y"))
    if pd_col:
        d = d.with_columns(df[pd_col].alias("pd"))
    aggs = [pl.len().alias("n"), pl.col("y").sum().alias("n_defaut"), pl.col("y").mean().alias("taux_defaut")]
    if pd_col:
        aggs.append(pl.col("pd").mean().alias("pd_predite_moyenne"))
    t = d.group_by("classe", "ordre").agg(aggs).sort("ordre", descending=True)
    bas, haut = _wilson(t["n_defaut"].to_numpy(), t["n"].to_numpy())
    return t.with_columns(chr=pl.int_range(1, t.height + 1), part_population=pl.col("n") / pl.col("n").sum(),
                          ic_bas=pl.Series(bas), ic_haut=pl.Series(haut)).select(
        "chr", pl.col("classe").alias("intervalle_score"), "n", "part_population", "n_defaut", "taux_defaut",
        "ic_bas", "ic_haut", *(["pd_predite_moyenne"] if pd_col else []))


def heterogeneite_chr(table: pl.DataFrame) -> pl.DataFrame:
    """Séparation des CHR voisines (7.4). Avec de grands effectifs, une p-value seule est peu informative ;
    on rapporte donc aussi des mesures d'ampleur :
    - rapport des taux de défaut (règle des 30 %) ;
    - h de Cohen = 2 arcsin √p2 − 2 arcsin √p1 (taille d'effet pour des proportions). Attention : pour des taux
      de défaut de l'ordre du pour cent, h reste toujours faible (< 0,2) même quand le risque double ; les seuils
      usuels de Cohen (0,2 / 0,5 / 0,8) ne s'appliquent pas aux événements rares, d'où le rapport et le log odds ratio ;
    - log odds ratio entre classes voisines (taille d'effet adaptée aux événements rares) ;
    - recouvrement des intervalles de Wilson (oui = classes mal séparées) ;
    - test de différence de deux proportions (z, unilatéral)."""
    from scipy.stats import norm

    lignes = []
    for a, b in zip(table.iter_rows(named=True), list(table.iter_rows(named=True))[1:]):
        p1, p2 = a["taux_defaut"], b["taux_defaut"]
        pp = (a["n_defaut"] + b["n_defaut"]) / (a["n"] + b["n"])
        z = (p2 - p1) / np.sqrt(pp * (1 - pp) * (1 / a["n"] + 1 / b["n"]))
        lignes.append({"paire": f"{a['chr']} → {b['chr']}", "taux_1": p1, "taux_2": p2,
                       "rapport": p2 / p1 if p1 > 0 else np.inf,
                       "h_cohen": 2 * np.arcsin(np.sqrt(p2)) - 2 * np.arcsin(np.sqrt(p1)),
                       "log_odds_ratio": float(np.log(p2 / (1 - p2)) - np.log(p1 / (1 - p1))) if 0 < p1 < 1 and 0 < p2 < 1 else np.nan,
                       "ic_se_recouvrent": bool(a["ic_haut"] >= b["ic_bas"]), "p_value": float(norm.sf(z))})
    return pl.DataFrame(lignes)


def homogeneite_chr(df: pl.DataFrame, score: str, target: str, regle: dict, variable: str,
                    regle_variable: dict | None = None) -> pl.DataFrame:
    """Homogénéité interne (7.3) : dans chaque CHR, taux de défaut selon les modalités d'une variable extérieure
    (non utilisée par le modèle, ou le mois). Pour chaque classe : écart maximal entre modalités en h de Cohen
    et test du Chi² d'indépendance. Une classe homogène a un h faible (< 0,2) entre ses sous-groupes."""
    from scipy.stats import chi2_contingency

    classes = table_chr(df, score, target, regle).select("chr", "intervalle_score")
    sous = (appliquer_regle(df, variable, regle_variable)["classe"] if regle_variable
            else df[variable].cast(pl.String).fill_null("missing"))
    d = appliquer_regle(df, score, regle).with_columns(df[target].alias("y"), sous.alias("sous_groupe"))
    lignes = []
    for c, lib in classes.iter_rows():
        t = d.filter(pl.col("classe") == lib).group_by("sous_groupe").agg(n=pl.len(), nd=pl.col("y").sum()).filter(pl.col("n") >= 30)
        if t.height < 2:
            continue
        taux = (t["nd"] / t["n"]).to_numpy()
        tab = np.column_stack([t["nd"].to_numpy(), (t["n"] - t["nd"]).to_numpy()])
        p = chi2_contingency(tab)[1] if tab[:, 0].sum() > 0 else 1.0
        h = 2 * np.arcsin(np.sqrt(taux.max())) - 2 * np.arcsin(np.sqrt(taux.min()))
        lignes.append({"chr": c, "variable": variable, "n_sous_groupes": t.height, "taux_min": float(taux.min()),
                       "taux_max": float(taux.max()), "h_cohen_max": float(h), "p_chi2": float(p)})
    return pl.DataFrame(lignes)


def stabilite_chr(df: pl.DataFrame, score: str, target: str, date: str, regle: dict) -> tuple[pl.DataFrame, float]:
    """Stabilité dans le temps (7.2) : taux de défaut de chaque CHR par période et écart minimal avec la classe
    voisine (négatif = croisement de classes sur au moins une période) ; PSI maximal de la répartition des
    classes entre périodes (stabilité en volume)."""
    return stabilite_regle(df, score, target, date, regle), psi_mensuel(df, score, regle, date)


def perte_information(df: pl.DataFrame, score: str, target: str, regle: dict) -> dict:
    """Perte d'information de la mise en classes (7.6) : Gini, KS et AUC-PR du score continu contre ceux des CHR
    ordonnées par leur rang figé dans la règle (sans utiliser les taux observés de `df`)."""
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

    y = df[target].to_numpy()
    rang_chr = -appliquer_regle(df, score, regle)["ordre"].to_numpy().astype(float)
    s_neg = -df[score].to_numpy().astype(float)
    pi = float(y.mean())
    g_score = 2 * roc_auc_score(y, s_neg) - 1
    g_chr = 2 * roc_auc_score(y, rang_chr) - 1
    fpr_s, tpr_s, _ = roc_curve(y, s_neg)
    fpr_c, tpr_c, _ = roc_curve(y, rang_chr)
    pr_score = float(average_precision_score(y, s_neg))
    pr_chr = float(average_precision_score(y, rang_chr))
    prn_score = (pr_score - pi) / (1 - pi) if pi < 1 else float("nan")
    prn_chr = (pr_chr - pi) / (1 - pi) if pi < 1 else float("nan")
    return {
        "taux_defaut": pi,
        "gini_score": float(g_score), "gini_chr": float(g_chr), "perte_points": float(100 * (g_score - g_chr)),
        "ks_score": float(np.max(tpr_s - fpr_s)), "ks_chr": float(np.max(tpr_c - fpr_c)),
        "auc_pr_score": pr_score, "auc_pr_chr": pr_chr, "perte_auc_pr_pts": float(100 * (pr_score - pr_chr)),
        "auc_pr_norm_score": prn_score, "auc_pr_norm_chr": prn_chr,
    }


# ---------------------------------------------------------------------------
# Construction par découpage optimal (optbinning) et analyse des « faux bons »
# ---------------------------------------------------------------------------

def chr_optbinning(df: pl.DataFrame, score: str, target: str, part_min: float = 0.05, defauts_min: int = 20,
                   max_n_bins: int | None = None, max_n_prebins: int = 30) -> dict:
    """CHR par découpage optimal (optbinning, programmation par contraintes) : bornes du score qui maximisent
    l'IV sous contraintes de monotonie (risque décroissant avec le score), d'effectif et de défauts minimaux.
    Les coupures sont placées au milieu de deux valeurs de score observées (convention ]a ; b] du binning)."""
    from optbinning import OptimalBinning

    x, y = df[score].to_numpy().astype(float), df[target].to_numpy().astype(int)
    ob = OptimalBinning(name=score, dtype="numerical", solver="cp", monotonic_trend="descending",
                        min_bin_size=part_min, min_bin_n_event=defauts_min,
                        max_n_bins=max_n_bins, max_n_prebins=max_n_prebins)
    ob.fit(x, y)
    valeurs = np.unique(x)
    bornes = []
    for s in ob.splits:                               # optbinning : [s ; ...[ ; ici : ]... ; borne]
        i = np.searchsorted(valeurs, s, side="left")
        bornes.append(float((valeurs[i - 1] + valeurs[i]) / 2) if 0 < i < len(valeurs) else float(s))
    nom = "optbinning" + (f" max={max_n_bins}" if max_n_bins else "") + (f" défauts≥{defauts_min}" if defauts_min != 20 else "")
    return {"type": "num", "bornes": sorted(set(bornes)), "missing": None, "methode": nom}


def regles_chr_respectees(df: pl.DataFrame, score: str, target: str, date: str, regle: dict,
                          part_min: float = 0.05, defauts_min: int = 20, ecart_min: float = 0.3,
                          psi_max: float = 0.1, alpha: float = 0.05, n_boot: int = 5000,
                          seed: int = 0) -> bool:
    """Contrôle des règles de construction des CHR sur l'apprentissage (7.1–7.4) :
    - au moins 2 classes, chacune d'au moins part_min de la population et defauts_min défauts ;
    - taux global strictement croissant avec la CHR et écart relatif R_k = (τ_k − τ_{k-1}) / τ_{k-1} >= ecart_min ;
    - borne basse de l'IC à 95 % retenu de R_k >= ecart_min (méthode delta, ou bootstrap reproductible si
      min(d_{k-1}, d_k) < 30, comme dans `table_chr_ecarts`, cours 7.2.1 & 7.4) ;
    - absence d'inversion mensuelle de l'ordre des classes (ecart_min_suivante >= 0 chaque mois, 7.2.1) ;
    - stabilité mensuelle en volume (PSI < psi_max, 7.2.2)."""
    t = table_chr(df, score, target, regle).sort("chr")
    if t.height < 2:
        return False
    if not bool((t["part_population"] >= part_min).all() and (t["n_defaut"] >= defauts_min).all()):
        return False
    taux = t["taux_defaut"].to_numpy()
    if (taux[:-1] <= 0).any() or ((taux[1:] - taux[:-1]) / taux[:-1] < ecart_min).any():
        return False
    rows = t.select("n", "n_defaut").rows()
    for k, ((na, da), (nb, db)) in enumerate(zip(rows[:-1], rows[1:])):
        if min(da, db) < 30:
            ic_bas, _ = ecart_relatif_bootstrap(int(na), int(da), int(nb), int(db), alpha=alpha,
                                                n_boot=n_boot, seed=seed + k)
        else:
            _, ic_bas, _ = ecart_relatif_ic(int(na), int(da), int(nb), int(db), alpha=alpha)
        if not np.isfinite(ic_bas) or ic_bas < ecart_min:
            return False
    stab = stabilite_regle(df, score, target, date, regle)["ecart_min_suivante"].drop_nulls().drop_nans()
    psi = psi_mensuel(df, score, regle, date)
    return bool((stab.len() == 0 or stab.min() >= 0.0) and psi < psi_max)


def profil_faux_bons(df: pl.DataFrame, target: str, chr_col: str, classes_bonnes: list[int],
                     regles: dict[str, dict], dans_modele: list[str]) -> pl.DataFrame:
    """Défauts classés dans les CHR les moins risquées (« faux bons ») : pour chaque variable, IV calculée
    au sein de ces CHR (défauts contre sains) et taux de défaut de sa classe la plus risquée. Une variable
    hors modèle avec une IV élevée signale un risk driver que le score ne capte pas pour ces clients."""
    from utils.binning import table_regle

    bons = df.filter(pl.col(chr_col).is_in(classes_bonnes))
    lignes = []
    for v, r in regles.items():
        if v not in bons.columns:
            continue
        t = table_regle(bons, v, target, r)
        pire = t.sort("taux_defaut", descending=True).row(0, named=True)
        lignes.append({"variable": v, "dans_modele": v in dans_modele, "iv_dans_bonnes_chr": float(t["iv"].sum()),
                       "classe_la_plus_risquee": pire["classe"], "taux_defaut_classe": pire["taux_defaut"],
                       "part_population_classe": pire["part_population"], "n_defaut_classe": pire["n_defaut"]})
    return pl.DataFrame(lignes).sort("iv_dans_bonnes_chr", descending=True)


def discrimination_intra_chr(df: pl.DataFrame, target: str, chr_col: str,
                             scores: dict[str, np.ndarray]) -> pl.DataFrame:
    """Discrimination résiduelle à l'intérieur de chaque CHR (homogénéité interne, 7.3) :
    pour chaque classe et chaque score fourni (convention : valeur élevée = risque élevé,
    donc -score_pdo pour le score PDO, ou probabilité prédite pour logit / XGBoost),
    calcule effectif, défauts, taux de défaut, AUC-ROC, Gini, AUC-PR et AUC-PR normalisée.
    Une classe parfaitement homogène vis-à-vis du score présente une AUC proche de 0,50 (Gini ≈ 0)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_all = df[target].to_numpy().astype(int)
    c_all = df[chr_col].to_numpy()
    lignes = []
    for k in sorted(np.unique(c_all)):
        masque = c_all == k
        yk = y_all[masque]
        n, nd = int(yk.size), int(yk.sum())
        pi = float(yk.mean()) if n > 0 else float("nan")
        for nom, s in scores.items():
            sk = np.asarray(s, dtype=float)[masque]
            if 0 < nd < n:
                auc = float(roc_auc_score(yk, sk))
                ap = float(average_precision_score(yk, sk))
                apn = (ap - pi) / (1 - pi) if pi < 1 else float("nan")
                gini = 2 * auc - 1
            else:
                auc = gini = ap = apn = float("nan")
            lignes.append({
                "chr": int(k), "score": nom, "n": n, "n_defaut": nd, "taux_defaut": pi,
                "auc_roc": auc, "gini": gini, "auc_pr": ap, "auc_pr_norm": apn,
            })
    return pl.DataFrame(lignes).sort(["chr", "score"])


# ===========================================================================
# CHR par bornes de points (méthode du segment SM)
# ===========================================================================

# ---------------------------------------------------------------------------
# Affectation et statistiques par classe
# ---------------------------------------------------------------------------

def affecter_chr(points, bornes: list[float]) -> np.ndarray:
    """CHR à partir des bornes croissantes du score : points > bornes[-1] → CHR 1 ; points ≤ bornes[0] → CHR K.
    Classes de points ]b(j-1) ; b(j)], comme au chapitre 4."""
    p = np.asarray(points, dtype=float)
    return len(bornes) + 1 - np.searchsorted(np.asarray(bornes, dtype=float), p, side="left")


def ecart_relatif_ic(n_a: int, d_a: int, n_b: int, d_b: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """R = τ_b / τ_a − 1 (b plus risquée que a) et son IC par la méthode delta (cours 7.2.1) :
    Var(R) ≈ (τ_b/τ_a)² [ (1−τ_b)/(N_b τ_b) + (1−τ_a)/(N_a τ_a) ]. Renvoie (R, borne basse, borne haute)."""
    ta, tb = d_a / n_a, d_b / n_b
    if ta == 0 or tb == 0:
        return (float("inf") if ta == 0 and tb > 0 else float("nan")), float("nan"), float("nan")
    r = tb / ta - 1
    sigma = (tb / ta) * np.sqrt((1 - tb) / (n_b * tb) + (1 - ta) / (n_a * ta))
    z = stats.norm.ppf(1 - alpha / 2)
    return float(r), float(r - z * sigma), float(r + z * sigma)


def ecart_relatif_bootstrap(n_a: int, d_a: int, n_b: int, d_b: int, alpha: float = 0.05,
                            n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    """IC (1 - alpha) par bootstrap de R_k = τ_b / τ_a − 1 (rééchantillonnage des individus au sein de chaque CHR,
    recommandé par la remarque du cours 7.2.1 lorsque min(d_a, d_b) < 30 fragilise la méthode delta)."""
    if n_a <= 0 or n_b <= 0 or d_a == 0 or d_b == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    ta = rng.binomial(n_a, d_a / n_a, size=n_boot) / n_a
    tb = rng.binomial(n_b, d_b / n_b, size=n_boot) / n_b
    with np.errstate(divide="ignore", invalid="ignore"):
        r_boot = np.where(ta > 0, tb / ta - 1.0, np.where(tb > 0, np.inf, 0.0))
    q_bas, q_haut = np.quantile(r_boot, [alpha / 2, 1 - alpha / 2])
    return float(q_bas), float(q_haut)


def table_chr_ecarts(df: pl.DataFrame, chr_col: str, target: str, seuil: float = 0.30, alpha: float = 0.05,
                     points: str | None = None, n_boot: int = 5000, seed: int = 0) -> pl.DataFrame:
    """Effectif, part, défauts, taux de défaut par CHR, écart relatif R_k = τ_k / τ_{k-1} − 1 avec son IC par
    méthode delta et par bootstrap intra-CHR (cours 7.2.1 et 7.4 ; bootstrap retenu si < 30 défauts)."""
    agg = [pl.len().alias("n"), pl.col(target).sum().alias("n_defaut")]
    if points:
        agg += [pl.col(points).min().alias("points_min"), pl.col(points).max().alias("points_max")]
    t = (df.group_by(chr_col).agg(agg).sort(chr_col)
         .with_columns(part=pl.col("n") / pl.col("n").sum(), taux_defaut=pl.col("n_defaut") / pl.col("n")))
    r, bas, haut, b_bas, b_haut, meth_ic = [None], [None], [None], [None], [None], [None]
    rows = t.select("n", "n_defaut").rows()
    for k, ((na, da), (nb, db)) in enumerate(zip(rows[:-1], rows[1:])):
        x = ecart_relatif_ic(na, da, nb, db, alpha)
        xb = ecart_relatif_bootstrap(na, da, nb, db, alpha, n_boot=n_boot, seed=seed + k)
        r.append(x[0]); bas.append(x[1]); haut.append(x[2])
        b_bas.append(xb[0]); b_haut.append(xb[1])
        meth_ic.append("bootstrap (<30 déf.)" if min(da, db) < 30 else "delta")
    t = t.with_columns(
        R=pl.Series(r, dtype=pl.Float64),
        R_ic_bas=pl.Series(bas, dtype=pl.Float64),
        R_ic_haut=pl.Series(haut, dtype=pl.Float64),
        R_boot_bas=pl.Series(b_bas, dtype=pl.Float64),
        R_boot_haut=pl.Series(b_haut, dtype=pl.Float64),
        methode_ic=pl.Series(meth_ic, dtype=pl.String),
    )
    ic_retenu_bas = pl.when(pl.col("methode_ic") == "delta").then(pl.col("R_ic_bas")).otherwise(pl.col("R_boot_bas"))
    return t.with_columns(
        ecart_ok=pl.when(pl.col("R").is_null()).then(None).otherwise(pl.col("R") >= seuil),
        ecart_ic_ok=pl.when(pl.col("R").is_null()).then(None).otherwise(pl.col("R_ic_bas").fill_nan(-1) >= seuil),
        ecart_ic_retenu_ok=pl.when(pl.col("R").is_null()).then(None).otherwise(ic_retenu_bas.fill_nan(-1) >= seuil),
    ).rename({chr_col: "CHR"})


# ---------------------------------------------------------------------------
# 7.1 Construction : découpage fin puis fusion de classes adjacentes
# ---------------------------------------------------------------------------

def _stats_chaine(chaine: list[dict]) -> list[float]:
    return [g["d"] / g["n"] for g in chaine]


def construire_chr(points, y, n_fin: int = 20, seuil: float = 0.30, critere: str = "ponctuel",
                   min_defauts: int = 5, min_part: float = 0.02, alpha: float = 0.05,
                   max_classes: int | None = None, max_part: float | None = None,
                   periodes=None, n_boot: int = 5000, seed: int = 0) -> tuple[list[float], pl.DataFrame]:
    """Démarche du cours 7.1.3 sur l'apprentissage :
    1. découpage fin en n_fin quantiles du score (bornes sur les valeurs observées : aucun palier coupé) ;
    2. fusions successives de deux classes adjacentes, une à la fois, par ordre de priorité :
       a. classe trop petite (moins de min_part de l'effectif ou de min_defauts défauts) : elle rejoint sa voisine
          de taux de défaut le plus proche ;
       b. rupture de monotonie (une classe moins bien notée n'est pas plus risquée) ;
       c. écart relatif R_k < seuil (critere="ponctuel") ou borne basse de son IC < seuil (critere="ic") ;
       d. plus de max_classes classes.
       En b à d, la paire fusionnée est celle de plus faible écart relatif.
    periodes : période (mois) de chaque dossier ; l'écart de seuil est alors aussi exigé sur chaque période (pire mois,
    taux lissés (d + 0,5) / (n + 1), comme pour SA et SB), en plus du critère global (7.2).
    max_part : aucune fusion ne peut créer une CHR de plus de max_part de l'effectif (contrainte de concentration) ;
    les règles qui ne peuvent plus être satisfaites sans la violer restent non satisfaites (visibles dans table_chr_ecarts).
    Renvoie les bornes croissantes du score et le journal des fusions."""
    pts, y = np.asarray(points, dtype=float), np.asarray(y, dtype=int)
    per = None if periodes is None else np.asarray(periodes)
    mois = None if per is None else np.unique(per)
    fines = bornes_fines(pl.Series(pts), pl.Series(y), methode="quantiles", n_bins=n_fin, max_modalites=n_fin)
    # chaîne ordonnée de la classe la moins risquée (points élevés) à la plus risquée
    limites = [-np.inf] + list(fines) + [np.inf]
    chaine = []
    for lo, hi in zip(limites[:-1], limites[1:]):
        m = (pts > lo) & (pts <= hi)
        g = {"lo": lo, "hi": hi, "n": int(m.sum()), "d": int(y[m].sum())}
        if mois is not None:
            g["nm"] = np.array([(m & (per == p)).sum() for p in mois], dtype=float)
            g["dm"] = np.array([y[m & (per == p)].sum() for p in mois], dtype=float)
        chaine.append(g)
    chaine = [g for g in chaine if g["n"] > 0][::-1]
    n_tot = len(pts)
    journal = []

    def ecart(a, b, idx: int = 0):
        r_p, ic_bas, ic_haut = ecart_relatif_ic(a["n"], a["d"], b["n"], b["d"], alpha)
        if critere == "ic" and min(a["d"], b["d"]) < 30:
            b_bas, b_haut = ecart_relatif_bootstrap(a["n"], a["d"], b["n"], b["d"], alpha,
                                                    n_boot=n_boot, seed=seed + idx)
            return r_p, b_bas, b_haut
        return r_p, ic_bas, ic_haut

    def ecart_mois(a, b):
        """Pire écart relatif mensuel (b plus risquée que a), taux lissés ; +inf sans périodes."""
        if mois is None:
            return np.inf
        ta, tb = (a["dm"] + 0.5) / (a["nm"] + 1), (b["dm"] + 0.5) / (b["nm"] + 1)
        return float(np.min((tb - ta) / np.minimum(ta, tb)))

    def fusion_permise(k):
        return max_part is None or chaine[k]["n"] + chaine[k + 1]["n"] <= max_part * n_tot

    while len(chaine) > 1:
        tdr = _stats_chaine(chaine)
        petites = [i for i, g in enumerate(chaine) if (g["n"] < min_part * n_tot or g["d"] < min_defauts)
                   and any(0 <= k < len(chaine) - 1 and fusion_permise(k) for k in (i - 1, i))]
        paires = [k for k in range(len(chaine) - 1) if fusion_permise(k)]
        r = {k: ecart(chaine[k], chaine[k + 1], k) for k in paires}
        cle = {k: (r[k][0] if critere == "ponctuel" else r[k][1]) for k in paires}
        cle = {k: (-np.inf if np.isnan(v) else v) for k, v in cle.items()}
        em = {k: ecart_mois(chaine[k], chaine[k + 1]) for k in paires}
        if petites:
            i = min(petites, key=lambda k: chaine[k]["n"])
            voisins = [k for k in (i - 1, i + 1) if 0 <= k < len(chaine) and fusion_permise(min(i, k))]
            j = min(voisins, key=lambda k: abs(tdr[k] - tdr[i]))
            motif = "effectif ou nombre de défauts insuffisant"
        else:
            rompues = [k for k in paires if tdr[k + 1] <= tdr[k]]
            croisements = [k for k in paires if em[k] < 0.0]
            faibles = [k for k in paires if cle[k] < seuil]
            trop = paires if max_classes and len(chaine) > max_classes else []
            if rompues:
                cand, motif, crit = rompues, "rupture de monotonie", cle
            elif croisements:
                cand, motif, crit = croisements, "inversion mensuelle", em
            elif faibles:
                cand, motif, crit = faibles, f"écart relatif < {seuil:.0%}" + (" (borne basse de l'IC)" if critere == "ic" else ""), cle
            elif trop:
                cand, motif, crit = trop, f"plus de {max_classes} classes", cle
            else:
                break
            i = min(cand, key=lambda k: crit[k])
            j = i + 1
        i, j = min(i, j), max(i, j)
        a, b = chaine[i], chaine[j]
        journal.append({"n_classes_avant": len(chaine), "motif": motif,
                        "points_fusionnes": f"]{b['lo']:.0f} ; {a['hi']:.0f}]",
                        "taux_a": a["d"] / a["n"], "taux_b": b["d"] / b["n"]})
        fusion = {"lo": b["lo"], "hi": a["hi"], "n": a["n"] + b["n"], "d": a["d"] + b["d"]}
        if mois is not None:
            fusion |= {"nm": a["nm"] + b["nm"], "dm": a["dm"] + b["dm"]}
        chaine[i:j + 1] = [fusion]
    bornes = sorted(g["lo"] for g in chaine if np.isfinite(g["lo"]))
    schema = {"n_classes_avant": pl.Int64, "motif": pl.String, "points_fusionnes": pl.String,
              "taux_a": pl.Float64, "taux_b": pl.Float64}
    return bornes, pl.DataFrame(journal, schema=schema)


def bornes_chr_optbinning(points, y, monotonic_trend: str = "descending", min_bin_size: float = 0.02,
                   min_bin_n_event: int = 5, max_n_bins: int | None = None, max_n_prebins: int = 20,
                   solver: str = "cp", **params) -> list[float]:
    """Découpage du score par optbinning (OptimalBinning : pré-découpage par arbre puis optimisation sous contraintes
    de l'IV). Taux de défaut décroissant avec les points, mêmes contraintes d'effectif que construire_chr.
    optbinning coupe en x < s ; les bornes sont ramenées à la plus grande valeur observée sous s, pour la
    convention ]b(j-1) ; b(j)] d'affecter_chr (aucun palier coupé)."""
    from optbinning import OptimalBinning
    pts, y = np.asarray(points, dtype=float), np.asarray(y, dtype=int)
    ob = OptimalBinning(dtype="numerical", solver=solver, monotonic_trend=monotonic_trend,
                        min_bin_size=min_bin_size, min_bin_n_event=min_bin_n_event, max_n_bins=max_n_bins,
                        max_n_prebins=max_n_prebins, **params)
    ob.fit(pts, y)
    valeurs = np.unique(pts)
    bornes = []
    for s in ob.splits:
        sous = valeurs[valeurs < s]
        if len(sous):
            bornes.append(float(sous[-1]))
    return sorted(set(bornes))


def comparer_decoupages(df_app: pl.DataFrame, df_test: pl.DataFrame, decoupages: dict[str, list[float]], target: str,
                        points: str = "points", cohorte: str = "cohorte", seuil: float = 0.30,
                        alpha: float = 0.05) -> pl.DataFrame:
    """Synthèse comparative de plusieurs jeux de bornes : nombre de CHR, parts, défauts et taux par CHR, critères 7.2
    et 7.4 (écart ponctuel et IC en apprentissage, ordre sur le test et dans les cohortes, écart ≥ seuil dans chaque
    cohorte : `ecart_min_mois`, `ecart_30_mois`) et perte de Gini (7.6)."""
    from utils.binning import stabilite_decoupages
    rows = []
    for nom, b in decoupages.items():
        a = df_app.with_columns(CHR=pl.Series(affecter_chr(df_app[points], b)))
        t = df_test.with_columns(CHR=pl.Series(affecter_chr(df_test[points], b)))
        ta, tt = table_chr_ecarts(a, "CHR", target, seuil, alpha), table_chr_ecarts(t, "CHR", target, seuil, alpha)
        _, st = stabilite_decoupages(a, ["CHR"], target, cohorte, seuil_ecart=seuil, chaque_groupe=True)
        pa = perte_information_points(a[target], a[points], a["CHR"])
        pt = perte_information_points(t[target], t[points], t["CHR"])
        rows.append({
            "decoupage": nom, "n_chr": len(b) + 1, "bornes": " · ".join(f"{x:.0f}" for x in b),
            "parts_app": " · ".join(f"{x:.1%}" for x in ta["part"]),
            "defauts_app": " · ".join(f"{x:.0f}" for x in ta["n_defaut"]),
            "taux_app": " · ".join(f"{x:.2%}" for x in ta["taux_defaut"]),
            "ecart_30_app": bool(ta["ecart_ok"].drop_nulls().all()),
            "ic_30_app": bool(ta["ecart_ic_ok"].drop_nulls().all()),
            "ordre_test": bool((tt["taux_defaut"].diff().drop_nulls() > 0).all()) and tt.height == ta.height,
            "cohortes_ordonnees": float(st["part_groupes_ordonnes"][0]),
            "ecart_min_mois": st["ecart_min_groupes"][0], "ecart_30_mois": bool(st["stable_risque"][0]),
            "gini_chr_app": float(pa["gini"][1]), "gini_chr_test": float(pt["gini"][1]),
            "delta_gini_test": float(pt["delta_gini"][1]),
        })
    return pl.DataFrame(rows)


def libelles_chr(bornes: list[float]) -> dict[int, str]:
    """Libellé en points de chaque CHR (1 = la moins risquée)."""
    k = len(bornes) + 1
    lim = [-np.inf] + list(bornes) + [np.inf]
    out = {}
    for c in range(1, k + 1):
        lo, hi = lim[k - c], lim[k - c + 1]
        out[c] = (f"> {lo:.0f}" if not np.isfinite(hi) else f"≤ {hi:.0f}" if not np.isfinite(lo)
                  else f"]{lo:.0f} ; {hi:.0f}]")
    return out


# ---------------------------------------------------------------------------
# 7.3 Homogénéité intra-CHR selon une variable exogène
# ---------------------------------------------------------------------------

def welch_proportions(n_a: int, d_a: int, n_b: int, d_b: int) -> tuple[float, float, float]:
    """Test de Welch sur deux proportions (cours 7.3.2) : t, degrés de liberté de Welch-Satterthwaite, p-value."""
    ta, tb = d_a / n_a, d_b / n_b
    va, vb = ta * (1 - ta) / n_a, tb * (1 - tb) / n_b
    if va + vb == 0:
        return 0.0, float("nan"), 1.0
    t = (ta - tb) / np.sqrt(va + vb)
    ddl = (va + vb) ** 2 / ((va ** 2 / (n_a - 1) if n_a > 1 else 0) + (vb ** 2 / (n_b - 1) if n_b > 1 else 0))
    return float(t), float(ddl), float(2 * stats.t.sf(abs(t), ddl))


def h_cohen(ta: float, tb: float) -> float:
    """h de Cohen pour deux proportions (cours 7.3.3) : 2 arcsin √τa − 2 arcsin √τb."""
    return float(2 * np.arcsin(np.sqrt(ta)) - 2 * np.arcsin(np.sqrt(tb)))


def _lecture_h(h: float) -> str:
    h = abs(h)
    return "négligeable" if h < 0.2 else "faible" if h < 0.5 else "moyenne" if h < 0.8 else "forte"


def homogeneite_exogene(df: pl.DataFrame, chr_col: str, target: str, exogene: str, alpha: float = 0.05,
                        seuil_h: float = 0.2, min_effectif: int = 100) -> pl.DataFrame:
    """Pour chaque CHR et chaque modalité a de la variable exogène (comparée au reste de la CHR, noté b) :
    taux de défaut, test de Welch et h de Cohen. La CHR est jugée hétérogène seulement si l'écart est à la fois
    significatif (p < alpha) et non négligeable (|h| ≥ seuil_h), à cause de la forte puissance du test (7.3.2).
    Les sous-groupes de moins de min_effectif dossiers ne sont pas testés."""
    d = df.select(pl.col(chr_col).alias("CHR"), pl.col(exogene).cast(pl.String).fill_null("manquant").alias("m"),
                  pl.col(target).alias("y"))
    tot = d.group_by("CHR").agg(N=pl.len(), D=pl.col("y").sum())
    g = d.group_by("CHR", "m").agg(n_a=pl.len(), d_a=pl.col("y").sum()).join(tot, on="CHR")
    if g["m"].n_unique() == 2:   # variable binaire : une seule comparaison par CHR
        g = g.filter(pl.col("m") == sorted(g["m"].unique().to_list())[0])
    rows = []
    for r in g.sort("CHR", "m").iter_rows(named=True):
        n_b, d_b = r["N"] - r["n_a"], r["D"] - r["d_a"]
        base = {"variable": exogene, "CHR": r["CHR"], "modalite": r["m"], "n_a": r["n_a"], "n_b": n_b,
                "taux_a": r["d_a"] / r["n_a"], "taux_b": d_b / n_b if n_b else None}
        if r["n_a"] < min_effectif or n_b < min_effectif:
            rows.append({**base, "t": None, "pvalue": None, "h": None, "taille_effet": None, "conclusion": "effectif insuffisant"})
            continue
        t, _, p = welch_proportions(r["n_a"], r["d_a"], n_b, d_b)
        h = h_cohen(base["taux_a"], base["taux_b"])
        concl = "hétérogène" if (p < alpha and abs(h) >= seuil_h) else (
            "écart significatif mais négligeable" if p < alpha else "homogène")
        rows.append({**base, "t": t, "pvalue": p, "h": h, "taille_effet": _lecture_h(h), "conclusion": concl})
    schema = {"variable": pl.String, "CHR": pl.Int64, "modalite": pl.String, "n_a": pl.Int64, "n_b": pl.Int64,
              "taux_a": pl.Float64, "taux_b": pl.Float64, "t": pl.Float64, "pvalue": pl.Float64, "h": pl.Float64,
              "taille_effet": pl.String, "conclusion": pl.String}
    return pl.DataFrame(rows, schema=schema)


def binariser_mediane(df: pl.DataFrame, var: str, mediane: float) -> pl.Expr:
    """Variable exogène continue → deux groupes autour de la médiane de l'apprentissage."""
    return (pl.when(pl.col(var).is_null()).then(pl.lit("manquant"))
            .when(pl.col(var) <= mediane).then(pl.lit(f"≤ {mediane:g}"))
            .otherwise(pl.lit(f"> {mediane:g}")).alias(var))


# ---------------------------------------------------------------------------
# 7.6 Perte d'information
# ---------------------------------------------------------------------------

def auc_pr(y, score) -> float:
    """Aire sous la courbe précision-rappel (average precision) ; référence = taux de défaut."""
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(np.asarray(y), np.asarray(score, dtype=float)))


def perte_information_points(y, points, chr_, nom: str = "") -> pl.DataFrame:
    """Gini, AUC, KS et AUC PR du score en points contre ceux des CHR ; ΔGini = Gini score − Gini CHR (7.6)."""
    y = np.asarray(y)
    s, c = -np.asarray(points, dtype=float), np.asarray(chr_, dtype=float)   # score croissant avec le risque
    rows = []
    for lib, x in (("score en points", s), ("CHR", c)):
        p = performance(y, x, f"{lib} — {nom}" if nom else lib)
        rows.append({**p, "auc_pr": auc_pr(y, x), "taux_defaut": float(y.mean())})
    t = pl.DataFrame(rows)
    return t.with_columns(delta_gini=pl.col("gini").first() - pl.col("gini"))


# ---------------------------------------------------------------------------
# Graphiques
# ---------------------------------------------------------------------------

def plot_chr(tables: dict[str, pl.DataFrame], titre: str = ""):
    """Part de population (barres) et taux de défaut (lignes) par CHR, pour un ou plusieurs échantillons."""
    fig, ax = plt.subplots(figsize=(8, 4))
    noms = list(tables)
    largeur = 0.8 / len(noms)
    ax2 = ax.twinx()
    couleurs = ["#4c72b0", "#dd8452", "#55a868"]
    for i, nom in enumerate(noms):
        t = tables[nom].sort("CHR")
        x = t["CHR"].to_numpy()
        ax.bar(x + (i - (len(noms) - 1) / 2) * largeur, t["part"].to_list(), width=largeur, alpha=0.35,
               color=couleurs[i % 3])
        ax2.plot(x, t["taux_defaut"].to_list(), marker="o", color=couleurs[i % 3], label=nom, linewidth=2)
    ax.set_xlabel("CHR (1 = la moins risquée)")
    ax.set_ylabel("Part de population (barres)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax2.set_ylabel("Taux de défaut (lignes)")
    ax2.set_yscale("log")
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=2))
    ax2.legend(fontsize=8)
    ax.set_xticks(t["CHR"].to_list())
    ax.set_title(titre, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_bornes_score(points, y, bornes: list[float], titre: str = ""):
    """Distribution du score en points (sains et défauts) et position des bornes des CHR (7.1.2 : paliers)."""
    pts, y = np.asarray(points, dtype=float), np.asarray(y)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    valeurs, n = np.unique(pts, return_counts=True)
    ax.vlines(valeurs, 0, n, color="#9aa9c3", linewidth=1, label="effectif par valeur de score (paliers)")
    ax.set_yscale("log")
    for b in bornes:
        ax.axvline(b + 0.5, color="#d62728", linestyle="--", linewidth=1)
    ax2 = ax.twinx()
    vd, nd = np.unique(pts[y == 1], return_counts=True)
    ax2.scatter(vd, nd, color="#d62728", s=8, label="défauts")
    ax2.set_ylabel("Défauts", color="#d62728")
    ax.set_xlabel("Score en points (grille PDO)")
    ax.set_ylabel("Effectif (échelle log)")
    ax.legend(loc="upper left", fontsize=7)
    ax.set_title(titre, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return fig
