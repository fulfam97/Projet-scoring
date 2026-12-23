from __future__ import annotations
import json

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import polars as pl
from scipy import stats

SEUILS_SIDDIQI = [(0.02, "inutile"), (0.1, "faible"), (0.3, "moyen"), (0.5, "fort"), (float("inf"), "suspect")]


def _est_discrete(df: pl.DataFrame, var: str, max_modalites: int) -> bool:
    t = df.schema[var]
    return isinstance(t, (pl.String, pl.Categorical, pl.Enum, pl.Boolean)) or df[var].n_unique() <= max_modalites


def _classes(df: pl.DataFrame, var: str, n_bins: int, max_modalites: int) -> pl.DataFrame:
    """Colonnes 'classe' (libellé) et 'ordre' (tri) ; le missing est une classe à part entière, placée en dernier."""
    if _est_discrete(df, var, max_modalites):
        return df.select(
            pl.col(var).cast(pl.String).fill_null("missing").alias("classe"),
            pl.col(var).rank("dense").cast(pl.Float64).alias("ordre"),
        )
    q = pl.col(var).qcut(n_bins, allow_duplicates=True, include_breaks=True)
    return df.select(q.alias("q")).select(
        pl.col("q").struct.field("category").cast(pl.String).fill_null("missing").alias("classe"),
        pl.col("q").struct.field("breakpoint").alias("ordre"),
    )

def woe_encode(df: pl.DataFrame, variables: list[str], target: str, n_bins: int = 10,
               max_modalites: int = 10) -> pl.DataFrame:
    """Remplace chaque variable par la WOE de sa classe (découpage fin, missing = classe à part)."""
    cols = []
    for v in variables:
        table = woe_iv_table(df, v, target, n_bins, max_modalites).select("classe", "woe")
        classes = _classes(df, v, n_bins, max_modalites).select("classe")
        cols.append(classes.join(table, on="classe", how="left", maintain_order="left")["woe"].alias(v))
    return pl.DataFrame(cols)


def woe_iv_table(df: pl.DataFrame, var: str, target: str, n_bins: int = 10, max_modalites: int = 10) -> pl.DataFrame:
    """Table WOE/IV d'une variable : WOE = ln(%bons / %mauvais), lissage 0,5 pour les classes pures."""
    d = _classes(df, var, n_bins, max_modalites).with_columns(df[target].alias("y"))
    n_bad, n_good = d["y"].sum(), d.height - d["y"].sum()
    return (
        d.group_by("classe")
        .agg(ordre=pl.col("ordre").min(), n=pl.len(), n_defaut=pl.col("y").sum())
        .with_columns(n_sain=pl.col("n") - pl.col("n_defaut"))
        .with_columns(
            taux_defaut=pl.col("n_defaut") / pl.col("n"),
            part_population=pl.col("n") / d.height,
            dist_bad=(pl.col("n_defaut") + 0.5) / (n_bad + 0.5),
            dist_good=(pl.col("n_sain") + 0.5) / (n_good + 0.5),
        )
        .with_columns(woe=(pl.col("dist_good") / pl.col("dist_bad")).log())
        .with_columns(iv=(pl.col("dist_good") - pl.col("dist_bad")) * pl.col("woe"))
        .sort("ordre", nulls_last=True)
        .select("classe", "n", "n_defaut", "taux_defaut", "part_population", "woe", "iv")
    )

def _siddiqi(iv: float) -> str:
    return next(label for seuil, label in SEUILS_SIDDIQI if iv < seuil)


def iv_ranking(df, variables, target, n_bins=10, max_modalites=10):
    """IV de chaque variable avec l'interprétation Siddiqi, triée décroissante."""
    rows = []
    for v in variables:
        t = woe_iv_table(df, v, target, n_bins, max_modalites)
        rows.append({"variable": v, "iv": t["iv"].sum(), "pouvoir": _siddiqi(t["iv"].sum()),
                     "n_classes": t.height, "min_n_classe": t["n"].min()})
    return pl.DataFrame(rows).sort("iv", descending=True)



def iv_by_segment(df: pl.DataFrame, variables: list[str], target: str, segment: str, n_bins: int = 10,
                  max_modalites: int = 10) -> pl.DataFrame:
    """IV et rang de chaque variable dans chaque segment : des classements différents justifient la segmentation."""
    parts = []
    for s in sorted(df[segment].unique().to_list()):
        r = iv_ranking(df.filter(pl.col(segment) == s), variables, target, n_bins, max_modalites)
        parts.append(r.with_row_index("rang", offset=1).select(
            "variable", pl.col("iv").alias(f"iv_{s}"), pl.col("rang").alias(f"rang_{s}")))
    out = parts[0]
    for p in parts[1:]:
        out = out.join(p, on="variable")
    return out.sort(out.columns[1], descending=True)


# --- Règles de découpage : application et table WOE/IV -----------------------

def _fmt(x: float, chiffres: int = 4) -> str:
    return ("-inf" if x < 0 else "+inf") if np.isinf(x) else f"{x:.{chiffres}g}"


def _libelles(bornes: list[float]) -> list[str]:
    """Libellés ]a ; b] des classes : 4 chiffres significatifs, davantage si deux libellés se confondraient
    ou si le libellé s'écarte de la borne réelle (ex. 2,9998 affiché 3, alors que 3 tombe dans la classe suivante)."""
    bords = [-np.inf, *bornes, np.inf]
    for chiffres in range(4, 18):
        fidele = all(abs(float(_fmt(b, chiffres)) - b) <= 1e-6 * max(1.0, abs(b)) for b in bornes if np.isfinite(b))
        libelles = [f"]{_fmt(a, chiffres)} ; {_fmt(b, chiffres)}]" for a, b in zip(bords[:-1], bords[1:])]
        if fidele and len(set(libelles)) == len(libelles):
            return libelles
    return libelles


def appliquer_regle(df: pl.DataFrame, var: str, regle: dict) -> pl.DataFrame:
    """Colonnes 'classe' (libellé) et 'ordre' ; une modalité inconnue de la règle est traitée comme missing."""
    if regle["type"] == "num":
        x = df[var].cast(pl.Float64).to_numpy()
        idx = np.searchsorted(np.asarray(regle["bornes"], dtype=float), x, side="left").astype(float)
        idx[np.isnan(x)] = np.nan
        libelles = _libelles(regle["bornes"])
        classe = pl.Series(idx).fill_nan(None).cast(pl.Int64).replace_strict(
            dict(enumerate(libelles)), default=None, return_dtype=pl.String)
        ordre_lib = libelles
    else:
        classe = df[var].cast(pl.String).replace_strict(regle["groupes"], default=None, return_dtype=pl.String)
        ordre_lib = regle["ordre"]
    classe = classe.fill_null(regle.get("missing") or "missing")
    rang = {c: i for i, c in enumerate(ordre_lib)}
    return pl.DataFrame({"classe": classe}).with_columns(
        ordre=pl.col("classe").replace_strict(rang, default=len(rang), return_dtype=pl.Int64))


def _table_woe(classes: pl.DataFrame, y: pl.Series) -> pl.DataFrame:
    """Table WOE/IV à partir des colonnes classe/ordre (mêmes formules que woe_iv_table)."""
    d = classes.with_columns(y.alias("y"))
    n_bad, n_good = d["y"].sum(), d.height - d["y"].sum()
    return (
        d.group_by("classe")
        .agg(ordre=pl.col("ordre").min(), n=pl.len(), n_defaut=pl.col("y").sum())
        .with_columns(n_sain=pl.col("n") - pl.col("n_defaut"))
        .with_columns(
            taux_defaut=pl.col("n_defaut") / pl.col("n"),
            part_population=pl.col("n") / d.height,
            dist_bad=(pl.col("n_defaut") + 0.5) / (n_bad + 0.5),
            dist_good=(pl.col("n_sain") + 0.5) / (n_good + 0.5),
        )
        .with_columns(woe=(pl.col("dist_good") / pl.col("dist_bad")).log())
        .with_columns(iv=(pl.col("dist_good") - pl.col("dist_bad")) * pl.col("woe"))
        .sort("ordre")
        .select("classe", "n", "n_defaut", "taux_defaut", "part_population", "woe", "iv")
    )


def table_regle(df: pl.DataFrame, var: str, target: str, regle: dict) -> pl.DataFrame:
    """Table WOE/IV d'une variable découpée selon sa règle ; pour une qualitative, liste des modalités par groupe."""
    t = _table_woe(appliquer_regle(df, var, regle), df[target])
    if regle["type"] == "quali":
        compo = {}
        for m, g in regle["groupes"].items():
            compo.setdefault(g, []).append(m)
        t = t.with_columns(modalites=pl.col("classe").replace_strict(
            {g: ", ".join(sorted(ms)) for g, ms in compo.items()}, default=None, return_dtype=pl.String))
    return t


# --- Découpage fin (4.2) : quantiles, arbre univarié, modalités brutes --------

def bornes_quantiles(df: pl.DataFrame, var: str, n_bins: int = 20) -> list[float]:
    """Bornes aux quantiles (doublons supprimés : une variable à peu de valeurs a moins de classes)."""
    x = df[var].drop_nulls().cast(pl.Float64)
    bornes = sorted({float(x.quantile(k / n_bins, "lower")) for k in range(1, n_bins)})
    return [b for b in bornes if b < x.max()]


def bornes_arbre(df: pl.DataFrame, var: str, target: str, max_classes: int = 8, part_min: float = 0.05) -> list[float]:
    """Bornes d'un arbre de décision univarié (missing exclu, traité comme classe à part)."""
    from sklearn.tree import DecisionTreeClassifier

    d = df.select(var, target).drop_nulls()
    arbre = DecisionTreeClassifier(max_leaf_nodes=max_classes, min_samples_leaf=max(1, int(part_min * df.height)),
                                   random_state=0)
    arbre.fit(d[var].cast(pl.Float64).to_numpy().reshape(-1, 1), d[target].to_numpy())
    t = arbre.tree_
    return sorted(float(s) for s, g in zip(t.threshold, t.children_left) if g != -1)


def regle_fine(df: pl.DataFrame, var: str, max_modalites: int = 10, n_bins: int = 20) -> dict:
    """Découpage fin de départ : modalités brutes (qualitative ou peu de valeurs), sinon quantiles."""
    if df.schema[var].is_numeric():
        if df[var].n_unique() <= max_modalites:
            valeurs = sorted(df[var].drop_nulls().unique().cast(pl.Float64).to_list())
            return {"type": "num", "bornes": valeurs[:-1], "missing": None}
        return {"type": "num", "bornes": bornes_quantiles(df, var, n_bins), "missing": None}
    modalites = df[var].drop_nulls().cast(pl.String).unique().sort().to_list()
    return {"type": "quali", "groupes": {m: m for m in modalites}, "ordre": modalites, "missing": None}


# --- Du découpage fin au découpage final (4.4 à 4.7) --------------------------

def _fusion(n: np.ndarray, nd: np.ndarray, part_min: float, defauts_min: int, ecart_min: float,
            monotone: bool) -> list[list[int]]:
    """Fusionne des classes adjacentes jusqu'à respecter :
    1. effectif minimal (part_min) et défauts minimaux (defauts_min) ;
    2. monotonie globale (si imposée) ;
    3. absence d'inversion mensuelle de l'ordre de risque (4.6 : ordre conservé à chaque période) ;
    4. écart relatif global de taux de défaut d'au moins ecart_min (30 % sur le taux moyen, 4.6).
    n, nd : effectifs et défauts (classes x périodes). Renvoie les groupes (indices des classes fines)."""
    groupes = [[i] for i in range(len(n))]
    total = n.sum()
    while len(groupes) > 1:
        ng = np.array([n[g].sum(axis=0) for g in groupes])            # classes x périodes
        dg = np.array([nd[g].sum(axis=0) for g in groupes])
        n_tot, d_tot = ng.sum(axis=1), dg.sum(axis=1)
        taux_lisse = (d_tot + 0.5) / (n_tot + 1)
        taux = d_tot / np.maximum(n_tot, 1) if (d_tot > 0).all() else taux_lisse
        taux_p = (dg + 0.5) / (ng + 1)

        if monotone:
            sens = 1 if np.polyfit(np.arange(len(taux)), taux, 1, w=np.sqrt(n_tot))[0] >= 0 else -1
        else:
            sens = np.where(np.diff(taux) >= 0, 1, -1)                # sens propre à chaque paire
        ecarts_glob = _ecarts(taux, sens)
        ecarts_mois = _ecarts(taux_p, sens).min(axis=1)
        petits = np.flatnonzero((n_tot < part_min * total) | (d_tot < defauts_min))
        if petits.size:
            k = petits[np.argmin(n_tot[petits])]
            j = min((v for v in (k - 1, k + 1) if 0 <= v < len(groupes)), key=lambda v: abs(taux[v] - taux[k]))
            i = min(k, j)
        elif ecarts_glob.min() < 0.0:
            i = int(np.argmin(ecarts_glob))
        elif ecarts_mois.min() < 0.0:
            i = int(np.argmin(ecarts_mois))
        elif ecarts_glob.min() < ecart_min:
            i = int(np.argmin(ecarts_glob))
        else:
            break
        groupes[i:i + 2] = [groupes[i] + groupes[i + 1]]
    return groupes


def regrouper(df: pl.DataFrame, var: str, target: str, regle: dict, date: str | None = None, part_min: float = 0.05,
              defauts_min: int = 20, ecart_min: float = 0.3, monotone: bool = True) -> dict:
    """Règle finale à partir d'une règle fine. Numérique : fusion de classes adjacentes (monotonie imposée
    sauf monotone=False, ex. relation en U justifiée métier). Qualitative : modalités triées par taux de
    défaut puis fusionnées. Missing : classe à part s'il respecte part_min/defauts_min, sinon rattaché
    à la classe de taux le plus proche. Avec date : l'écart de 30 % est exigé sur chaque période (4.6)."""
    t = table_regle(df, var, target, regle)
    miss = t.filter(pl.col("classe") == "missing")
    t = t.filter(pl.col("classe") != "missing")
    if regle["type"] == "quali":
        t = t.sort("taux_defaut")
    if date is None:
        n, nd = t["n"].to_numpy()[:, None], t["n_defaut"].to_numpy()[:, None]
    else:
        p = (appliquer_regle(df, var, regle).with_columns(df[target].alias("y"), df[date].alias("periode"))
             .group_by("classe", "periode").agg(n=pl.len(), nd=pl.col("y").sum()))
        grille = t.select("classe").join(p.select("periode").unique().sort("periode"), how="cross")
        p = grille.join(p, on=["classe", "periode"], how="left", maintain_order="left").fill_null(0)
        k = t.height
        n, nd = p["n"].to_numpy().reshape(k, -1), p["nd"].to_numpy().reshape(k, -1)
    groupes = _fusion(n, nd, part_min, defauts_min, ecart_min, monotone or regle["type"] == "quali")
    if regle["type"] == "num":
        fins = regle["bornes"]
        nouvelle = {"type": "num", "bornes": [fins[g[-1]] for g in groupes[:-1]], "missing": None}
    else:
        classes = t["classe"].to_list()
        groupe_de = {c: f"G{k + 1}" for k, g in enumerate(groupes) for c in (classes[i] for i in g)}
        nouvelle = {"type": "quali", "groupes": {m: groupe_de[c] for m, c in regle["groupes"].items() if c in groupe_de},
                    "ordre": [f"G{k + 1}" for k in range(len(groupes))], "missing": None}
    if miss.height and (miss["part_population"][0] < part_min or miss["n_defaut"][0] < defauts_min):
        finale = table_regle(df, var, target, nouvelle).filter(pl.col("classe") != "missing")
        proche = (finale["taux_defaut"] - miss["taux_defaut"][0]).abs().arg_min()
        nouvelle["missing"] = finale["classe"][proche]
    return nouvelle


def est_monotone(table: pl.DataFrame) -> bool:
    """Taux de défaut monotone sur les classes ordonnées (hors missing)."""
    taux = table.filter(pl.col("classe") != "missing")["taux_defaut"].to_numpy()
    d = np.diff(taux)
    return bool((d >= 0).all() or (d <= 0).all())


def stabilite_regle(df: pl.DataFrame, var: str, target: str, date: str, regle: dict) -> pl.DataFrame:
    """Taux de défaut par classe et par période (4.6). Pour chaque classe : écart relatif minimal avec la
    classe suivante sur l'ensemble des périodes (négatif = inversion sur au moins une période). Les écarts sont
    calculés sur des taux lissés (d + 0,5) / (n + 1), comme lors de la construction des classes (_fusion) ;
    les taux affichés restent les taux observés."""
    d = appliquer_regle(df, var, regle).with_columns(df[target].alias("y"), df[date].alias("periode"))
    long = d.group_by("classe", "ordre", "periode").agg(taux=pl.col("y").mean(), nd=pl.col("y").sum(), n=pl.len())
    large = long.pivot(on="periode", index=["classe", "ordre"], values="taux", sort_columns=True).sort("ordre")
    lisse = (long.with_columns(t=(pl.col("nd") + 0.5) / (pl.col("n") + 1))
             .pivot(on="periode", index=["classe", "ordre"], values="t", sort_columns=True).sort("ordre"))
    periodes = [c for c in large.columns if c not in ("classe", "ordre")]
    hors_miss = large.filter(pl.col("classe") != "missing")
    taux_global = table_regle(df, var, target, regle).filter(pl.col("classe") != "missing")["taux_defaut"].to_numpy()

    m = lisse.filter(pl.col("classe") != "missing").select(periodes).to_numpy().astype(float)
    ecart = np.full(hors_miss.height, np.nan)
    if hors_miss.height > 1:
        ecart[:-1] = np.nanmin(_ecarts(m, np.where(np.diff(taux_global) >= 0, 1, -1)), axis=1)
    return large.join(hors_miss.select("classe").with_columns(ecart_min_suivante=pl.Series(ecart)),
                      on="classe", how="left").rename({p: f"taux_{p}" for p in periodes}).drop("ordre")


def meme_ordre(ref: pl.DataFrame, autre: pl.DataFrame) -> bool:
    """Les classes adjacentes (hors missing) gardent le même sens de risque d'une table à l'autre (ex. train / test)."""
    sens = [np.sign(np.diff(t.filter(pl.col("classe") != "missing")["taux_defaut"].to_numpy()))
            for t in (ref, autre)]
    return sens[0].shape == sens[1].shape and bool((sens[0] == sens[1]).all())


def bornes_xgb(df: pl.DataFrame, var: str, target: str, sens: int | None = None, part_min: float = 0.05,
               n_arbres: int = 50, seed: int = 0) -> list[float]:
    """Bornes d'un XGBoost univarié (défaut ~ var) : points où sa prédiction en escalier change de valeur.
    sens : +1 / -1 = monotonie imposée, 0 = libre, None = signe de la corrélation de Spearman.
    Missing exclu, traité comme classe à part."""
    import xgboost as xgb
    from scipy.stats import spearmanr

    d = df.select(var, target).drop_nulls()
    x, y = d[var].cast(pl.Float64).to_numpy(), d[target].to_numpy()
    if sens is None:
        sens = int(np.sign(spearmanr(x, y).statistic))
    modele = xgb.XGBClassifier(n_estimators=n_arbres, max_depth=1, learning_rate=0.3, max_bin=64,
                               min_child_weight=part_min * len(y) * y.mean(), monotone_constraints=(sens,),
                               random_state=seed)
    modele.fit(x.reshape(-1, 1), y)
    valeurs = np.unique(x)
    pred = modele.predict_proba(valeurs.reshape(-1, 1))[:, 1]
    return valeurs[np.flatnonzero(np.abs(np.diff(pred)) > 1e-9)].tolist()   # classes ]b_i ; b_i+1]


# --- Comparaison des méthodes de découpage fin et choix (4.7) -----------------

METHODES = ("quantiles", "arbre", "xgb")


def bornes_optbinning(df: pl.DataFrame, var: str, target: str, part_min: float = 0.05, defauts_min: int = 20,
                      monotone: bool = True, max_n_prebins: int = 20) -> list[float]:
    """Découpage optimal (optbinning, programmation par contraintes) : bornes qui maximisent l'IV sous contraintes
    d'effectif et de défauts minimaux par classe, et de monotonie (sens choisi automatiquement) si monotone.
    Coupures placées au milieu de deux valeurs observées (convention ]a ; b])."""
    from optbinning import OptimalBinning

    x, y = df[var].cast(pl.Float64).to_numpy(), df[target].to_numpy().astype(int)
    ob = OptimalBinning(name=var, dtype="numerical", solver="cp", max_n_prebins=max_n_prebins,
                        monotonic_trend="auto_asc_desc" if monotone else "auto",
                        min_bin_size=part_min, min_bin_n_event=defauts_min)
    ob.fit(x, y)
    valeurs = np.unique(x[~np.isnan(x)])
    bornes = []
    for s in ob.splits:
        i = np.searchsorted(valeurs, s, side="left")
        bornes.append(float((valeurs[i - 1] + valeurs[i]) / 2) if 0 < i < len(valeurs) else float(s))
    return sorted(set(bornes))


def regle_par_methode(df: pl.DataFrame, var: str, target: str, methode: str, date: str | None = None,
                      n_bins: int = 20, part_min: float = 0.05, defauts_min: int = 20, ecart_min: float = 0.3,
                      monotone: bool = True) -> dict:
    """Découpage fin selon la méthode ('quantiles', 'arbre', 'xgb', 'optbinning', 'modalites') puis regroupement selon
    les règles du cours. 'modalites' : qualitative ou numérique à peu de valeurs (une classe par valeur)."""
    if methode == "modalites":
        fine = regle_fine(df, var, max_modalites=10 ** 9)
    else:
        bornes = {
            "quantiles": lambda: bornes_quantiles(df, var, n_bins),
            "arbre": lambda: bornes_arbre(df, var, target, max_classes=n_bins, part_min=part_min / 2),
            "xgb": lambda: bornes_xgb(df, var, target, sens=None if monotone else 0, part_min=part_min / 2),
            "optbinning": lambda: bornes_optbinning(df, var, target, part_min, defauts_min, monotone),
        }[methode]()
        fine = {"type": "num", "bornes": bornes, "missing": None}
    return regrouper(df, var, target, fine, date, part_min, defauts_min, ecart_min, monotone) | {"methode": methode}


def gini_univarie(df: pl.DataFrame, var: str, target: str, regle: dict, ref: pl.DataFrame | None = None) -> float:
    """Gini (= Somers' D) de la variable découpée : 2 AUC - 1 avec la WOE comme score (WOE calculées sur ref)."""
    from sklearn.metrics import roc_auc_score

    woe = woe_encode_regles(df, {var: regle}, target, ref)[var].fill_null(0).to_numpy()
    y = df[target].to_numpy()
    return float(2 * roc_auc_score(y, -woe) - 1) if 0 < y.sum() < len(y) else float("nan")


def psi_mensuel(df: pl.DataFrame, var: str, regle: dict, date: str) -> float:
    """Stabilité en volume (4.6) : PSI maximal, sur les périodes, entre la répartition des classes de la période
    et la répartition globale. Repères usuels : < 0,1 stable ; 0,1 à 0,25 à surveiller ; > 0,25 instable."""
    d = appliquer_regle(df, var, regle).with_columns(df[date].alias("periode"))
    glob = d.group_by("classe").agg(p_glob=pl.len() / d.height)
    per = d.group_by("periode", "classe").len().with_columns(p=pl.col("len") / pl.col("len").sum().over("periode"))
    grille = per.select("periode").unique().join(glob, how="cross")
    t = grille.join(per.select("periode", "classe", "p"), on=["periode", "classe"], how="left").fill_null(0)
    eps = 1e-6
    psi = t.group_by("periode").agg(
        psi=((pl.col("p") - pl.col("p_glob")) * ((pl.col("p") + eps) / (pl.col("p_glob") + eps)).log()).sum())
    return float(psi["psi"].max())


def evaluer_regle(train: pl.DataFrame, test: pl.DataFrame, var: str, target: str, date: str, regle: dict,
                  ecart_min: float = 0.3, psi_max: float = 0.1) -> dict:
    """Indicateurs d'une règle : IV et Gini (train / test), nombre de classes, monotonie, ordre conservé sur
    le test (audit passif uniquement, 1.5.1), stabilité en risque (écart global >= ecart_min et aucune inversion
    mensuelle : ecart_min_mois >= 0, 4.6) et stabilité en volume (PSI < psi_max, 4.6)."""
    t_train, t_test = table_regle(train, var, target, regle), table_regle(test, var, target, regle)
    taux_tr = t_train.filter(pl.col("classe") != "missing")["taux_defaut"].to_numpy()
    if len(taux_tr) > 1:
        lo = np.minimum(taux_tr[1:], taux_tr[:-1])
        ecarts_paires = np.where(
            lo > 0,
            np.abs(np.diff(taux_tr)) / np.maximum(lo, 1e-15),
            np.where(np.diff(taux_tr) == 0, 0.0, np.inf),
        )
        ecart_glob_min = float(ecarts_paires.min())
    else:
        ecart_glob_min = None
    ecart = stabilite_regle(train, var, target, date, regle)["ecart_min_suivante"].drop_nulls().drop_nans()
    psi = psi_mensuel(train, var, regle, date)
    stable_glob = ecart_glob_min is None or ecart_glob_min >= ecart_min
    stable_mois = bool(ecart.ge(0.0).all())
    return {
        "variable": var, "methode": regle.get("methode"), "n_classes": t_train.height,
        "iv_train": t_train["iv"].sum(), "iv_test": t_test["iv"].sum(),
        "gini_train": gini_univarie(train, var, target, regle),
        "gini_test": gini_univarie(test, var, target, regle, ref=train),
        "monotone": est_monotone(t_train), "ordre_conserve_test": meme_ordre(t_train, t_test),
        "ecart_global_min": ecart_glob_min,
        "ecart_min_mois": ecart.min() if ecart.len() else None, "psi_max_mois": psi,
        "stable": stable_glob and stable_mois and psi < psi_max,
    }


def comparer_methodes(train: pl.DataFrame, test: pl.DataFrame, var: str, target: str, date: str,
                      max_modalites: int = 10, monotone: bool = True, psi_max: float = 0.1,
                      **params) -> tuple[dict[str, dict], pl.DataFrame]:
    """Une règle finale par méthode de découpage fin, construite sur le train, évaluée sur train et test
    (evaluer_regle)."""
    discrete = not train.schema[var].is_numeric() or train[var].n_unique() <= max_modalites
    regles, lignes = {}, []
    for m in ("modalites",) if discrete else METHODES:
        r = regle_par_methode(train, var, target, m, date, monotone=monotone, **params) | {"methode": m}
        regles[m] = r
        lignes.append(evaluer_regle(train, test, var, target, date, r, params.get("ecart_min", 0.3), psi_max))
    return regles, pl.DataFrame(lignes)


def choisir_methode(comparaison: pl.DataFrame, tolerance: float = 0.05) -> str:
    """Méthode retenue pour une variable (sur l'apprentissage uniquement, 1.5.1) : parmi les règles stables
    d'au moins 2 classes (à défaut toutes), celles dont l'IV train est à moins de `tolerance` (relatif) de la
    meilleure, puis la plus parcimonieuse (moins de classes), puis la meilleure IV train."""
    ok = comparaison.filter(pl.col("stable") & (pl.col("n_classes") >= 2))
    c = ok if ok.height else comparaison
    proches = c.filter(pl.col("iv_train") >= (1 - tolerance) * c["iv_train"].max())
    return proches.sort(["n_classes", "iv_train"], descending=[False, True])["methode"][0]


def binning_auto(train: pl.DataFrame, test: pl.DataFrame, variables: list[str], target: str, date: str,
                 non_monotones: tuple[str, ...] = (), tolerance: float = 0.05, max_modalites: int = 10,
                 params_variables: dict[str, dict] | None = None, psi_max: float = 0.1,
                 **params) -> tuple[dict[str, dict], pl.DataFrame, pl.DataFrame]:
    """Pour chaque variable : les 3 méthodes de découpage fin + regroupement sur train, puis choix (choisir_methode)
    sur train uniquement.
    params : n_bins, part_min, defauts_min, ecart_min (transmis à regle_par_methode) ;
    params_variables : surcharges par variable (ex. part_min plus bas pour une modalité rare à risque fort, 4.5) ;
    psi_max : seuil de stabilité en volume (PSI mensuel).
    Renvoie les règles retenues, la synthèse (une ligne par variable) et la comparaison complète."""
    regles, comparaisons, retenues = {}, [], []
    for v in variables:
        p = params | (params_variables or {}).get(v, {})
        r, comp = comparer_methodes(train, test, v, target, date, max_modalites, v not in non_monotones, psi_max, **p)
        m = choisir_methode(comp, tolerance)
        regles[v] = r[m]
        comparaisons.append(comp.with_columns(retenue=pl.col("methode") == m))
        retenues.append(comp.filter(pl.col("methode") == m))
    synthese = pl.concat(retenues).with_columns(
        pouvoir=pl.col("iv_train").map_elements(_siddiqi, return_dtype=pl.String)).sort("iv_train", descending=True)
    return regles, synthese, pl.concat(comparaisons)

def _arrondi(x: float, chiffres: int) -> float:
    if x == 0 or not np.isfinite(x):
        return x
    return float(round(x, chiffres - 1 - int(np.floor(np.log10(abs(x))))))


def arrondir_bornes(regle: dict, chiffres: int = 2) -> dict:
    """Bornes numériques arrondies à `chiffres` chiffres significatifs, pour un découpage lisible (4.7) ;
    le rattachement du missing à une classe est reporté sur la classe arrondie correspondante."""
    if regle["type"] != "num" or not regle["bornes"]:
        return regle
    anciennes = regle["bornes"]
    bornes = sorted({_arrondi(b, chiffres) for b in anciennes})
    nouvelle = regle | {"bornes": bornes}
    if regle.get("missing"):
        i = _libelles(anciennes).index(regle["missing"])
        haut = anciennes[i] if i < len(anciennes) else np.inf
        j = int(np.searchsorted(np.asarray(bornes, dtype=float), _arrondi(haut, chiffres), side="left"))
        nouvelle["missing"] = _libelles(bornes)[j]
    return nouvelle


def arrondir_regles(train: pl.DataFrame, test: pl.DataFrame, regles: dict[str, dict], target: str, date: str,
                    chiffres: int = 2, tolerance: float = 0.05, ecart_min: float = 0.3,
                    psi_max: float = 0.1, part_min: float = 0.0, defauts_min: int = 0,
                    params_variables: dict[str, dict] | None = None) -> tuple[dict[str, dict], pl.DataFrame, pl.DataFrame]:
    """Arrondit les bornes de chaque règle et ne garde l'arrondi que s'il ne dégrade pas le découpage sur train
    (1.5.1, 4.7) : toujours stable, monotonie et contraintes de volume/défauts préservées, IV train à moins de
    `tolerance` (relatif) de l'IV train d'origine.
    Renvoie les règles finales, leur synthèse et le bilan de l'arrondi variable par variable."""
    finales, lignes, bilan = {}, [], []
    for v, r in regles.items():
        avant = evaluer_regle(train, test, v, target, date, r, ecart_min, psi_max)
        ra = arrondir_bornes(r, chiffres)
        if ra == r:
            apres, vol_ok = avant, True
        else:
            apres = evaluer_regle(train, test, v, target, date, ra, ecart_min, psi_max)
            p_min = (params_variables or {}).get(v, {}).get("part_min", part_min)
            t_ap = table_regle(train, v, target, ra)
            vol_ok = bool((t_ap["part_population"] >= p_min).all() and (t_ap["n_defaut"] >= defauts_min).all())
        garde = (ra != r and vol_ok and apres["n_classes"] >= 2 and apres["stable"]
                 and (not avant["monotone"] or apres["monotone"])
                 and apres["iv_train"] >= (1 - tolerance) * avant["iv_train"])
        finales[v] = ra if garde else r
        lignes.append(apres if garde else avant)
        bilan.append({"variable": v, "bornes_origine": str(r.get("bornes")), "bornes_arrondies": str(ra.get("bornes")),
                      "iv_train_origine": avant["iv_train"], "iv_train_arrondi": apres["iv_train"],
                      "iv_test_origine": avant["iv_test"], "iv_test_arrondi": apres["iv_test"],
                      "stable_arrondi": apres["stable"] and vol_ok, "arrondi_retenu": garde})
    synthese = pl.DataFrame(lignes).with_columns(
        pouvoir=pl.col("iv_train").map_elements(_siddiqi, return_dtype=pl.String)).sort("iv_train", descending=True)
    return finales, synthese, pl.DataFrame(bilan)


LIBELLES_METHODES = {"quantiles": "Quantiles", "arbre": "Arbre", "xgb": "XGBoost",
                     "modalites": "Modalités brutes"}


def presenter_synthese(synthese: pl.DataFrame, selection: pl.DataFrame | None = None,
                       iv_suspect: float = 0.5) -> pl.DataFrame:
    """Synthèse du binning en clair : une ligne par variable, colonnes renommées, verdict fondé uniquement sur train
    (ordre conservé sur le test affiché à titre d'audit passif, 1.5.1).
    Avec la sortie de selection_non_redondante, le verdict intègre le contrôle des redondances."""
    if selection is not None:
        synthese = synthese.join(selection.select("variable", "redondante_avec"), on="variable", how="left")
    else:
        synthese = synthese.with_columns(redondante_avec=pl.lit(None, dtype=pl.String))
    valide = "retenue" if selection is not None else "découpage valide"
    revoir = "écartée" if selection is not None else "à revoir"
    verdict = (
        pl.when(pl.col("n_classes") == 1).then(pl.lit("écartée : une seule classe"))
        .when(~pl.col("stable")).then(pl.lit(f"{revoir} : instable dans le temps"))
        .when(pl.col("redondante_avec").is_not_null())
        .then(pl.lit("écartée : redondante avec ") + pl.col("redondante_avec"))
        .when(pl.col("iv_train") > iv_suspect).then(pl.lit(f"{valide} : IV élevée, vérifier la fuite"))
        .otherwise(pl.lit(valide))
    )
    return synthese.sort("iv_train", descending=True).select(
        pl.col("variable").alias("Variable"),
        pl.col("methode").replace_strict(LIBELLES_METHODES, default=pl.col("methode")).alias("Méthode"),
        pl.col("n_classes").alias("Classes"),
        pl.col("iv_train").round(2).alias("IV train"),
        pl.col("iv_test").round(2).alias("IV test"),
        pl.col("gini_test").round(2).alias("Gini test"),
        pl.col("pouvoir").alias("Pouvoir (Siddiqi)"),
        pl.col("ecart_global_min").round(3).alias("Écart global min"),
        pl.col("ecart_min_mois").round(3).alias("Écart mois min"),
        pl.col("psi_max_mois").round(3).alias("PSI max / mois"),
        pl.col("stable").replace_strict({True: "oui", False: "non"}, return_dtype=pl.String).alias("Stable / mois"),
        pl.col("ordre_conserve_test").replace_strict({True: "oui", False: "non"}, return_dtype=pl.String)
        .alias("Ordre conservé test"),
        verdict.alias("Verdict"),
    )


def tables_woe(df: pl.DataFrame, regles: dict[str, dict], target: str) -> pl.DataFrame:
    """Tables WOE/IV de toutes les variables empilées (export Excel / dossier de validation)."""
    return pl.concat([table_regle(df, v, target, r).select(pl.lit(v).alias("variable"), pl.all())
                      for v, r in regles.items()], how="diagonal_relaxed")


def graphique_regle(df: pl.DataFrame, var: str, target: str, date: str, regle: dict, ax=None):
    """Taux de défaut par classe, une courbe par période, et volume par classe en barres (4.6)."""
    import matplotlib.pyplot as plt

    d = appliquer_regle(df, var, regle).with_columns(df[target].alias("y"), df[date].alias("periode"))
    classes = d.select("classe", "ordre").unique().sort("ordre")["classe"].to_list()
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    vol = d.group_by("classe").len()
    part = [vol.filter(pl.col("classe") == c)["len"][0] / d.height for c in classes]
    ax2 = ax.twinx()
    ax2.bar(range(len(classes)), part, color="lightgrey", alpha=0.6)
    ax2.set_ylabel("part de la population")
    for p in sorted(d["periode"].unique().to_list()):
        t = d.filter(pl.col("periode") == p).group_by("classe").agg(pl.col("y").mean())
        taux = [t.filter(pl.col("classe") == c)["y"].first() for c in classes]
        ax.plot(range(len(classes)), taux, marker="o", label=str(p))
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_ylabel("taux de défaut"); ax.set_title(f"{var} ({regle.get('methode', '')})"); ax.legend(fontsize=8)
    return ax

def classes_regles(df: pl.DataFrame, regles: dict[str, dict]) -> pl.DataFrame:
    """Une colonne par variable : libellé de sa classe selon la règle retenue."""
    return pl.DataFrame([appliquer_regle(df, v, r)["classe"].alias(v) for v, r in regles.items()])


def _v_cramer(a: pl.Series, b: pl.Series) -> float:
    """V de Cramér entre deux variables qualitatives (3.2)."""
    from scipy.stats import chi2_contingency

    t = pl.DataFrame({"a": a, "b": b}).group_by("a", "b").len().pivot(on="b", index="a", values="len").fill_null(0)
    m = t.drop("a").to_numpy()
    if min(m.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(m, correction=False)[0]
    return float(np.sqrt(chi2 / (m.sum() * (min(m.shape) - 1))))


def redondances_classes(df: pl.DataFrame, regles: dict[str, dict], seuil: float = 0.7) -> pl.DataFrame:
    """Paires de variables découpées dont le V de Cramér dépasse le seuil, triées par V décroissant."""
    c = classes_regles(df, regles)
    variables = [v for v in c.columns if c[v].n_unique() > 1]
    lignes = [{"var1": a, "var2": b, "v_cramer": _v_cramer(c[a], c[b])}
              for i, a in enumerate(variables) for b in variables[i + 1:]]
    return pl.DataFrame(lignes, schema={"var1": pl.String, "var2": pl.String, "v_cramer": pl.Float64}).filter(
        pl.col("v_cramer") >= seuil).sort("v_cramer", descending=True)


def selection_non_redondante(synthese: pl.DataFrame, paires: pl.DataFrame, iv_min: float = 0.02,
                             critere: str = "iv_train") -> pl.DataFrame:
    """Statut de chaque variable après binning (sur train uniquement, 1.5.1). Seules peuvent être retenues les
    variables au découpage valide (au moins 2 classes et stable sur train) et discriminantes (critere >= iv_min).
    Parcours par `critere` décroissant (IV train) ; écartée si V de Cramér >= seuil avec une variable déjà retenue.
    `ordre_conserve_test` est conservé uniquement à titre d'audit passif."""
    voisins = {}
    for a, b in zip(paires["var1"], paires["var2"]):
        voisins.setdefault(a, set()).add(b)
        voisins.setdefault(b, set()).add(a)
    valide = (pl.col("n_classes") >= 2) & pl.col("stable")
    retenues, redondante = [], {}
    for v in synthese.filter(valide & (pl.col(critere) >= iv_min)).sort(critere, descending=True)["variable"]:
        representante = next((k for k in retenues if k in voisins.get(v, ())), None)
        if representante is None:
            retenues.append(v)
        else:
            redondante[v] = representante
    return synthese.select(
        "variable", "methode", "n_classes", "iv_train", "iv_test", "gini_test", "stable", "ordre_conserve_test"
    ).with_columns(
        redondante_avec=pl.col("variable").replace_strict(redondante, default=None, return_dtype=pl.String)
    ).with_columns(
        statut=pl.when(pl.col("n_classes") < 2).then(pl.lit("écartée : une seule classe"))
        .when(~pl.col("stable")).then(pl.lit("écartée : instable dans le temps"))
        .when(pl.col(critere) < iv_min).then(pl.lit("écartée : non discriminante après binning"))
        .when(pl.col("redondante_avec").is_not_null()).then(pl.lit("écartée : redondante"))
        .otherwise(pl.lit("retenue"))
    ).sort(critere, descending=True)


def woe_encode_regles(df: pl.DataFrame, regles: dict[str, dict], target: str, ref: pl.DataFrame | None = None) -> pl.DataFrame:
    """Remplace chaque variable par la WOE de sa classe ; WOE calculées sur ref (le train) si fourni."""
    ref = df if ref is None else ref
    cols = []
    for v, r in regles.items():
        woe = table_regle(ref, v, target, r).select("classe", "woe")
        cols.append(appliquer_regle(df, v, r).join(woe, on="classe", how="left", maintain_order="left")["woe"].alias(v))
    return pl.DataFrame(cols)


def sauver_regles(regles: dict[str, dict], chemin) -> None:
    from pathlib import Path

    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    Path(chemin).write_text(json.dumps(regles, indent=2, ensure_ascii=False))


def charger_regles(chemin) -> dict[str, dict]:
    from pathlib import Path

    return json.loads(Path(chemin).read_text())

def _ecarts(taux: np.ndarray, sens) -> np.ndarray:
    """Écart relatif de risque entre classes adjacentes (lignes), signé : négatif = inversion du sens attendu.
    sens : +1 / -1 pour toutes les paires, ou un sens par paire (relation non monotone)."""
    sens = np.reshape(sens, (-1,) + (1,) * (taux.ndim - 1))
    return sens * (taux[1:] - taux[:-1]) / np.minimum(taux[1:], taux[:-1])

def comparer_woe_groupes(df: pl.DataFrame, variables: list[str], target: str, groupe: str,
                         n_bins: int = 10, max_modalites: int = 10, min_n: int = 500) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Mêmes classes pour tous (découpage fin sur l'ensemble), WOE calculée séparément dans chaque groupe.
    Une variable est bien alignée si ses WOE sont proches d'un groupe à l'autre.
    Renvoie (detail par classe et groupe, synthèse par variable : écart max de WOE sur les classes d'au moins min_n dossiers)."""
    details = []
    for v in variables:
        d = _classes(df, v, n_bins, max_modalites).with_columns(df[target].alias("y"), df[groupe].cast(pl.String).alias("groupe"))
        t = (
            d.group_by("groupe", "classe")
            .agg(ordre=pl.col("ordre").min(), n=pl.len(), n_defaut=pl.col("y").sum())
            .with_columns(n_sain=pl.col("n") - pl.col("n_defaut"))
            .with_columns(
                dist_bad=(pl.col("n_defaut") + 0.5) / (pl.col("n_defaut").sum().over("groupe") + 0.5),
                dist_good=(pl.col("n_sain") + 0.5) / (pl.col("n_sain").sum().over("groupe") + 0.5),
            )
            .with_columns(woe=(pl.col("dist_good") / pl.col("dist_bad")).log(),
                          taux_defaut=pl.col("n_defaut") / pl.col("n"))
            .select(pl.lit(v).alias("variable"), "groupe", "classe", "ordre", "n", "n_defaut", "taux_defaut", "woe")
        )
        details.append(t)
    detail = pl.concat(details).sort("variable", "ordre", "groupe", nulls_last=True)

    synthese = (
        detail.filter(pl.col("n") >= min_n)
        .group_by("variable", "classe")
        .agg(n_groupes=pl.len(), ecart_woe=pl.col("woe").max() - pl.col("woe").min())
        .filter(pl.col("n_groupes") > 1)
        .group_by("variable")
        .agg(ecart_woe_max=pl.col("ecart_woe").max(), ecart_woe_moyen=pl.col("ecart_woe").mean(),
             n_classes_comparees=pl.len())
        .sort("ecart_woe_max", descending=True)
    )
    return detail, synthese


# ===========================================================================
# Découpage par fusion des classes adjacentes (méthode du segment SM)
# ===========================================================================

# ---------------------------------------------------------------------------
# Chapitre 4 : du découpage fin au découpage final
# ---------------------------------------------------------------------------

def bornes_fines(x: pl.Series, y: pl.Series, methode: str = "quantiles", n_bins: int = 20,
                 max_modalites: int = 15, min_part: float = 0.02) -> list[float]:
    """Bornes intérieures du découpage fin d'une variable numérique : classes ]b(k-1) ; b(k)], manquants exclus.
    Variable à au plus max_modalites valeurs distinctes : une classe par valeur. Sinon quantiles (n_bins classes)
    ou arbre univarié (n_bins feuilles au plus, chacune d'au moins min_part des dossiers renseignés)."""
    d = pl.DataFrame({"x": x.cast(pl.Float64), "y": y}).drop_nulls("x")
    valeurs = d["x"].unique().sort().to_numpy()
    if len(valeurs) <= max_modalites:
        return valeurs[:-1].tolist()
    if methode == "quantiles":
        # bornes prises parmi les valeurs observées : aucune classe fine n'est vide
        q = np.unique(np.quantile(d["x"].to_numpy(), np.linspace(0, 1, n_bins + 1)[1:-1], method="higher"))
        return q[q < valeurs[-1]].tolist()
    if methode == "arbre":
        from sklearn.tree import DecisionTreeClassifier
        arbre = DecisionTreeClassifier(max_leaf_nodes=n_bins, min_samples_leaf=min_part, random_state=0)
        arbre.fit(d["x"].to_numpy().reshape(-1, 1), d["y"].to_numpy())
        t = arbre.tree_
        return sorted(t.threshold[t.feature >= 0].tolist())
    raise ValueError(f"méthode inconnue : {methode}")


def _tdr(g: dict) -> float:
    return g["n_defaut"] / g["n"]


def _ecart_relatif(a: dict, b: dict) -> float:
    """Écart relatif de taux de défaut |ta - tb| / min(ta, tb) (règle des 30 %, cours 4.6)."""
    ta, tb = _tdr(a), _tdr(b)
    if min(ta, tb) == 0:
        return 0.0 if ta == tb else float("inf")
    return abs(ta - tb) / min(ta, tb)


def _chi2(a: dict, b: dict) -> tuple[float, float]:
    """Chi² d'indépendance du tableau 2 x 2 (classe x cible) de deux classes."""
    tab = np.array([[a["n_defaut"], a["n"] - a["n_defaut"]], [b["n_defaut"], b["n"] - b["n_defaut"]]])
    if (tab.sum(axis=0) == 0).any():
        return 0.0, 1.0
    chi2, p = stats.chi2_contingency(tab, correction=False)[:2]
    return float(chi2), float(p)


def _ecart_min_mois(a: dict, b: dict, sens: int = 0) -> float:
    """Pire écart relatif de risque entre deux classes sur les mois (règle des 30 % exigée chaque mois, 4.6),
    comme pour `_fusion` : taux lissés (d + 0,5) / (n + 1), écart signé (négatif = inversion du sens attendu,
    b plus risquée que a si sens = 1 ; sens = 0 : sens global de la paire). +inf sans effectifs mensuels."""
    if "mois" not in a or "mois" not in b:
        return float("inf")
    ta = (a["mois"][:, 1] + 0.5) / (a["mois"][:, 0] + 1)
    tb = (b["mois"][:, 1] + 0.5) / (b["mois"][:, 0] + 1)
    s = sens if sens else (1 if _tdr(b) >= _tdr(a) else -1)
    return float(np.min(s * (tb - ta) / np.minimum(ta, tb)))


def _unir(a: dict, b: dict) -> dict:
    g = {"atomes": a["atomes"] + b["atomes"], "n": a["n"] + b["n"], "n_defaut": a["n_defaut"] + b["n_defaut"]}
    if "mois" in a and "mois" in b:
        g["mois"] = a["mois"] + b["mois"]
    return g


def _fusionner_chaine(chaine: list[dict], ordonnee: bool, sens: int, n_min: int, min_defauts: int,
                      seuil_ecart: float, alpha: float | None, max_classes: int | None) -> list[dict]:
    """Fusion progressive de classes adjacentes (cours 4.7), une fusion à la fois, par ordre de priorité :
    1. effectif insuffisant : la plus petite classe rejoint son voisin de taux de défaut le plus proche ;
    2. rupture de monotonie (si sens != 0) ;
    3. écart relatif de risque < seuil_ecart (global, et sur chaque mois si les classes portent leurs effectifs
       mensuels « mois »), ou différence non significative au Chi² (ChiMerge) ;
    4. nombre de classes > max_classes.
    En 2 à 4, la paire fusionnée est celle de plus faible Chi² (la moins distincte).
    Variable non ordonnée (qualitative) : les classes sont triées par taux de défaut après chaque fusion."""
    chaine = list(chaine)
    while len(chaine) > 1:
        if not ordonnee:
            chaine.sort(key=_tdr)
        petites = [i for i, g in enumerate(chaine) if g["n"] < n_min or g["n_defaut"] < min_defauts]
        if petites:
            i = min(petites, key=lambda k: chaine[k]["n"])
            j = min((k for k in (i - 1, i + 1) if 0 <= k < len(chaine)),
                    key=lambda k: abs(_tdr(chaine[k]) - _tdr(chaine[i])))
        else:
            paires = list(range(len(chaine) - 1))
            chi2 = {k: _chi2(chaine[k], chaine[k + 1]) for k in paires}
            rompues = [k for k in paires if sens and sens * (_tdr(chaine[k + 1]) - _tdr(chaine[k])) <= 0]
            faibles = [k for k in paires if _ecart_relatif(chaine[k], chaine[k + 1]) < seuil_ecart
                       or _ecart_min_mois(chaine[k], chaine[k + 1], sens if ordonnee else 1) < 0.0
                       or (alpha is not None and chi2[k][1] > alpha)]
            trop = paires if max_classes and len(chaine) > max_classes else []
            candidates = rompues or faibles or trop
            if not candidates:
                break
            i = min(candidates, key=lambda k: chi2[k][0])
            j = i + 1
        i, j = min(i, j), max(i, j)
        chaine[i:j + 1] = [_unir(chaine[i], chaine[j])]
    return chaine


def decouper_variable(df: pl.DataFrame, var: str, target: str, methode: str = "quantiles", n_bins: int = 20,
                      max_modalites: int = 15, min_part: float = 0.05, min_defauts: int = 50,
                      seuil_ecart: float = 0.30, alpha: float | None = 0.05, max_classes: int | None = None,
                      sens: int | None = None, date: str | None = None) -> dict:
    """Découpage final d'une variable, du découpage fin à la fusion progressive (cours 4.7).
    Numérique : fusion d'intervalles adjacents, sens de la monotonie imposé = signe du Spearman avec la cible
    (±1 pour le forcer). Avec sens=0 (relation non monotone justifiée métier, cours 4.4), les intervalles
    adjacents de même risque sont d'abord fusionnés, puis les classes consécutives en risque (deux queues d'un U
    peuvent alors former une seule classe).
    Qualitative : modalités ordonnées par taux de défaut puis regroupées (monotone par construction).
    Le missing est une classe à part ; il n'est fusionné, avec la classe de taux le plus proche, que s'il est
    trop petit ou s'il ne s'en distingue pas (écart < seuil_ecart ou Chi² non significatif) — cours 4.5.
    Classes numérotées de 1 (moins risquée) à N (plus risquée), missing compris (cours 4.6).
    Une valeur non vue en apprentissage (manquant absent, modalité nouvelle) va dans la classe la plus risquée.
    Avec date : l'écart de seuil_ecart est exigé sur chaque période (mois), comme pour SA et SB (4.6)."""
    numerique = df.schema[var].is_numeric()
    n_min = int(np.ceil(min_part * df.height))

    if numerique:
        bornes = bornes_fines(df[var], df[target], methode, n_bins, max_modalites)
        atome = pl.col(var).cut(bornes, labels=[str(k) for k in range(len(bornes) + 1)]).cast(pl.String)
        if sens is None:
            d = df.select(var, target).drop_nulls()
            ok = d.height > 2 and d[var].n_unique() > 1 and d[target].n_unique() > 1
            sens = int(np.sign(stats.spearmanr(d[var].to_numpy(), d[target].to_numpy())[0])) if ok else 0
    else:
        atome = pl.col(var).cast(pl.String)
        sens = 1
    stats_atomes = (
        df.select(atome.fill_null("missing").alias("atome"), pl.col(target).alias("y"))
        .group_by("atome").agg(n=pl.len(), n_defaut=pl.col("y").sum())
    )
    groupes = {r["atome"]: {"atomes": [r["atome"]], "n": r["n"], "n_defaut": r["n_defaut"]}
               for r in stats_atomes.iter_rows(named=True)}
    if date is not None:
        periodes = df[date].unique().sort().to_list()
        rang = {p: i for i, p in enumerate(periodes)}
        for g in groupes.values():
            g["mois"] = np.zeros((len(periodes), 2))
        par_mois = (df.select(atome.fill_null("missing").alias("atome"), pl.col(target).alias("y"),
                              pl.col(date).alias("periode"))
                    .group_by("atome", "periode").agg(n=pl.len(), n_defaut=pl.col("y").sum()))
        for r in par_mois.iter_rows(named=True):
            groupes[r["atome"]]["mois"][rang[r["periode"]]] = (r["n"], r["n_defaut"])
    manquant = groupes.pop("missing", None)
    chaine = (sorted(groupes.values(), key=lambda g: int(g["atomes"][0])) if numerique
              else sorted(groupes.values(), key=_tdr))
    n_classes_fin = len(chaine) + (manquant is not None)
    regles = dict(n_min=n_min, min_defauts=min_defauts, seuil_ecart=seuil_ecart, alpha=alpha)

    chaine = _fusionner_chaine(chaine, ordonnee=numerique, sens=sens,
                               max_classes=None if numerique and sens == 0 else max_classes, **regles)
    if numerique and sens == 0:
        chaine = _fusionner_chaine(chaine, ordonnee=False, sens=1, max_classes=max_classes, **regles)
    missing_isole = manquant is not None
    if manquant is not None and chaine:
        k = min(range(len(chaine)), key=lambda i: abs(_tdr(chaine[i]) - _tdr(manquant)))
        trop_petit = manquant["n"] < n_min or manquant["n_defaut"] < min_defauts
        proche = (_ecart_relatif(manquant, chaine[k]) < seuil_ecart
                  or _ecart_min_mois(*sorted((chaine[k], manquant), key=_tdr), 1) < 0.0
                  or (alpha is not None and _chi2(manquant, chaine[k])[1] > alpha))
        if trop_petit or proche:
            chaine[k] = _unir(chaine[k], manquant)
            missing_isole = False
    finales = sorted(chaine + ([manquant] if missing_isole else []), key=_tdr)

    classe = {a: c for c, g in enumerate(finales, start=1) for a in g["atomes"]}
    plus_risquee = len(finales)
    decoupage = {"variable": var, "nature": "numerique" if numerique else "qualitative", "sens": sens,
                 "n_classes_fin": n_classes_fin, "missing_isole": missing_isole,
                 "classe_missing": classe.pop("missing", plus_risquee)}
    if numerique:
        # Intervalles fins consécutifs de même classe réunis ; un intervalle vide prend la classe du précédent
        par_atome, courant = [], None
        for k in range(len(bornes) + 1):
            courant = classe.get(str(k), courant)
            par_atome.append(courant)
        premier = next((c for c in par_atome if c is not None), decoupage["classe_missing"])
        par_atome = [premier if c is None else c for c in par_atome]
        ruptures = [k for k in range(1, len(par_atome)) if par_atome[k] != par_atome[k - 1]]
        decoupage["bornes"] = [bornes[k - 1] for k in ruptures]
        decoupage["classes"] = [par_atome[0]] + [par_atome[k] for k in ruptures]
    else:
        decoupage["modalites"] = classe | {"missing": decoupage["classe_missing"]}
        decoupage["classe_inconnue"] = plus_risquee
    return decoupage


def appliquer_decoupages(df: pl.DataFrame, decoupages: dict[str, dict]) -> pl.DataFrame:
    """Remplace chaque variable découpée par son numéro de classe (1 = moins risquée). Les bornes extrêmes
    étant -inf et +inf, toute valeur, observée ou non en apprentissage, reçoit une classe."""
    exprs = []
    for v, d in decoupages.items():
        if d["nature"] == "numerique":
            intervalle = pl.col(v).cut(d["bornes"], labels=[str(k) for k in range(len(d["bornes"]) + 1)])
            e = (intervalle.cast(pl.String)
                 .replace_strict({str(k): c for k, c in enumerate(d["classes"])}, return_dtype=pl.Int32)
                 .fill_null(d["classe_missing"]))
        else:
            e = (pl.col(v).cast(pl.String).fill_null("missing")
                 .replace_strict(d["modalites"], default=d["classe_inconnue"], return_dtype=pl.Int32))
        exprs.append(e.alias(v))
    return df.with_columns(exprs)


def libelles_classes(decoupage: dict, max_car: int = 60) -> dict[int, str]:
    """Libellé métier de chaque classe : intervalle(s) pour une numérique, liste des modalités sinon."""
    morceaux: dict[int, list[str]] = {}
    if decoupage["nature"] == "numerique":
        b = [-np.inf, *decoupage["bornes"], np.inf]
        for k, c in enumerate(decoupage["classes"]):
            bas, haut = ("-inf" if b[k] == -np.inf else f"{b[k]:.4g}"), ("+inf" if b[k + 1] == np.inf else f"{b[k + 1]:.4g}")
            morceaux.setdefault(c, []).append(f"]{bas} ; {haut}]")
        morceaux.setdefault(decoupage["classe_missing"], []).append("manquant")
    else:
        for m, c in sorted(decoupage["modalites"].items()):
            morceaux.setdefault(c, []).append(m)
    out = {}
    for c, m in morceaux.items():
        texte = " ou ".join(m) if decoupage["nature"] == "numerique" else ", ".join(m)
        out[c] = texte if len(texte) <= max_car else texte[:max_car - 1] + "…"
    return out


def table_decoupage(df_classes: pl.DataFrame, decoupage: dict, target: str) -> pl.DataFrame:
    """Table WOE/IV du découpage final (cours 4.3) : une ligne par classe, avec son libellé et l'écart relatif
    de taux de défaut avec la classe précédente (règle des 30 %, cours 4.6)."""
    v = decoupage["variable"]
    lib = libelles_classes(decoupage)
    return (
        woe_iv_table(df_classes, v, target, max_modalites=10 ** 6)
        .with_columns(classe=pl.col("classe").cast(pl.Int32))
        .with_columns(libelle=pl.col("classe").replace_strict(lib, default="", return_dtype=pl.String),
                      ecart_relatif=pl.col("taux_defaut") / pl.col("taux_defaut").shift(1) - 1)
        .select(pl.lit(v).alias("variable"), "classe", "libelle", "n", "n_defaut", "taux_defaut",
                "part_population", "woe", "iv", "ecart_relatif")
    )


def discretiser(df: pl.DataFrame, variables: list[str], target: str, sens: dict[str, int] | None = None,
                **regles) -> tuple[dict[str, dict], pl.DataFrame, pl.DataFrame]:
    """Découpage final de chaque variable (paramètres de decouper_variable dans `regles` ; `sens` force le sens
    de monotonie de certaines variables, 0 = relation non monotone acceptée).
    Renvoie (découpages, tables WOE/IV par classe, bilan par variable : nombre de classes et IV avant / après
    regroupement)."""
    sens = sens or {}
    max_modalites = regles.get("max_modalites", 15)
    decoupages = {v: decouper_variable(df, v, target, sens=sens.get(v), **regles) for v in variables}
    df_cl = appliquer_decoupages(df, decoupages)
    tables = pl.concat([table_decoupage(df_cl, decoupages[v], target) for v in variables])
    iv_fin = {v: woe_iv_table(df, v, target, regles.get("n_bins", 20), max_modalites)["iv"].sum() for v in variables}
    bilan = (
        tables.group_by("variable", maintain_order=True)
        .agg(n_classes=pl.len(), iv=pl.col("iv").sum(), part_min=pl.col("part_population").min(),
             defauts_min=pl.col("n_defaut").min(), ecart_relatif_min=pl.col("ecart_relatif").min())
        .with_columns(
            nature=pl.col("variable").replace_strict({v: d["nature"] for v, d in decoupages.items()}),
            sens=pl.col("variable").replace_strict({v: d["sens"] for v, d in decoupages.items()}),
            n_classes_fin=pl.col("variable").replace_strict({v: d["n_classes_fin"] for v, d in decoupages.items()}),
            iv_fin=pl.col("variable").replace_strict(iv_fin, return_dtype=pl.Float64),
            missing_isole=pl.col("variable").replace_strict({v: d["missing_isole"] for v, d in decoupages.items()}),
        )
        .with_columns(perte_iv=pl.when(pl.col("iv_fin") > 0).then(1 - pl.col("iv") / pl.col("iv_fin")))
        .select("variable", "nature", "sens", "n_classes_fin", "n_classes", "iv_fin", "iv", "perte_iv",
                "part_min", "defauts_min", "ecart_relatif_min", "missing_isole")
        .sort("iv", descending=True)
    )
    return decoupages, tables, bilan


def stabilite_decoupages(df_classes: pl.DataFrame, variables: list[str], target: str, groupe: str,
                         seuil_ecart: float = 0.30, seuil_psi: float = 0.10,
                         chaque_groupe: bool = False) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Stabilité du découpage dans le temps (cours 4.6), `groupe` étant la cohorte (ou l'échantillon) :
    - en risque : écart relatif de taux de défaut entre classes consécutives, moyenné sur les groupes, au moins
      égal à seuil_ecart pour chaque paire ; part des groupes où l'ordre des classes est intégralement respecté ;
    - en volume : PSI de la répartition des classes de chaque groupe par rapport à l'ensemble (formalisé en 9.3),
      au plus seuil_psi.
    chaque_groupe=True : l'écart doit atteindre seuil_ecart dans chaque groupe (pire groupe, `ecart_min_groupes`),
    et non plus en moyenne ; une paire sans défaut dans les deux classes un mois donné est ignorée (0 / 0).
    Renvoie (détail par variable, groupe et classe ; synthèse par variable)."""
    details = []
    for v in variables:
        details.append(
            df_classes.group_by(pl.col(groupe).cast(pl.String).alias("groupe"), pl.col(v).alias("classe"))
            .agg(n=pl.len(), n_defaut=pl.col(target).sum())
            .with_columns(part=pl.col("n") / pl.col("n").sum().over("groupe"),
                          taux_defaut=pl.col("n_defaut") / pl.col("n"))
            .with_columns(part_ref=pl.col("n").sum().over("classe") / pl.col("n").sum())
            .sort("groupe", "classe")
            .with_columns(ecart_relatif=(pl.col("taux_defaut") / pl.col("taux_defaut").shift(1) - 1).over("groupe"))
            .select(pl.lit(v).alias("variable"), "groupe", "classe", "n", "n_defaut", "part", "part_ref",
                    "taux_defaut", "ecart_relatif")
        )
    detail = pl.concat(details)
    eps = 1e-6
    par_groupe = (
        detail.group_by("variable", "groupe")
        .agg(psi=((pl.col("part") - pl.col("part_ref")) * ((pl.col("part") + eps) / (pl.col("part_ref") + eps)).log()).sum(),
             ordre_respecte=(pl.col("ecart_relatif").drop_nulls() > 0).all())
    )
    synthese = (
        detail.filter(pl.col("ecart_relatif").is_not_null())
        .group_by("variable", "classe").agg(ecart_moyen=pl.col("ecart_relatif").mean())
        .group_by("variable").agg(ecart_moyen_min=pl.col("ecart_moyen").min())
        .join(detail.filter(pl.col("ecart_relatif").is_not_null())
              .group_by("variable").agg(ecart_min_groupes=pl.col("ecart_relatif").fill_nan(None).min()),
              on="variable", how="left")
        .join(par_groupe.group_by("variable").agg(part_groupes_ordonnes=pl.col("ordre_respecte").mean(),
                                                   psi_max=pl.col("psi").max()), on="variable", how="right")
        .with_columns(stable_risque=pl.col("ecart_min_groupes" if chaque_groupe else "ecart_moyen_min")
                      .fill_null(float("inf")) >= seuil_ecart,
                      stable_volume=pl.col("psi_max") <= seuil_psi,
                      regle_ecart=pl.lit("chaque groupe" if chaque_groupe else "moyenne"))
        .select("variable", "ecart_moyen_min", "ecart_min_groupes", "part_groupes_ordonnes", "psi_max",
                "stable_risque", "stable_volume", "regle_ecart")
        .sort("variable")
    )
    return detail, synthese


def plot_decoupages(tables: pl.DataFrame, variables: list[str], n_cols: int = 3,
                    figsize_par_plot: tuple[float, float] = (4.8, 3.4)) -> plt.Figure:
    """Pour chaque variable : part de population par classe (barres) et taux de défaut (ligne, axe de droite).
    Un découpage valide montre une ligne strictement croissante de la classe 1 à la classe N."""
    n_cols = max(1, min(n_cols, len(variables)))
    n_rows = int(np.ceil(len(variables) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(figsize_par_plot[0] * n_cols, figsize_par_plot[1] * n_rows),
                             squeeze=False)
    for ax, v in zip(axes.flat, variables):
        t = tables.filter(pl.col("variable") == v).sort("classe")
        x = np.arange(t.height)
        ax.bar(x, t["part_population"].to_list(), color="#c7d4e8")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
        ax.tick_params(axis="y", labelsize=7)
        ax2 = ax.twinx()
        ax2.plot(x, t["taux_defaut"].to_list(), color="#d62728", marker="o", linewidth=2, markersize=5)
        ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
        ax2.tick_params(axis="y", labelsize=7, colors="#d62728")
        ax2.set_ylim(bottom=0)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c} : {l[:16]}" for c, l in zip(t["classe"], t["libelle"])], fontsize=6,
                           rotation=30, ha="right")
        ax.set_title(f"{v}  (IV = {t['iv'].sum():.2f})", fontsize=9, fontweight="bold")
    for ax in axes.flat[len(variables):]:
        ax.set_visible(False)
    fig.supylabel("Part de population (barres) — taux de défaut (ligne)", fontsize=9)
    fig.tight_layout()
    return fig


def plot_stabilite(detail: pl.DataFrame, variables: list[str], n_cols: int = 3,
                   figsize_par_plot: tuple[float, float] = (4.6, 3.2)) -> plt.Figure:
    """Taux de défaut de chaque classe par groupe (cohorte) : des courbes qui se croisent signalent une
    inversion de l'ordre des classes, donc un découpage instable en risque."""
    n_cols = max(1, min(n_cols, len(variables)))
    n_rows = int(np.ceil(len(variables) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(figsize_par_plot[0] * n_cols, figsize_par_plot[1] * n_rows),
                             squeeze=False)
    cmap = plt.get_cmap("coolwarm")   # bleu = classe la moins risquée, rouge = la plus risquée
    for ax, v in zip(axes.flat, variables):
        d = detail.filter(pl.col("variable") == v)
        groupes = sorted(d["groupe"].unique().to_list())
        n_cl = d["classe"].max()
        for c in range(1, n_cl + 1):
            dc = d.filter(pl.col("classe") == c)
            tdr = dict(zip(dc["groupe"], dc["taux_defaut"]))
            ax.plot(range(len(groupes)), [tdr.get(g) for g in groupes], marker="o", markersize=3,
                    color=cmap((c - 1) / max(1, n_cl - 1)), label=str(c))
        ax.set_xticks(range(len(groupes)))
        ax.set_xticklabels(groupes, fontsize=6, rotation=45, ha="right")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(v, fontsize=9, fontweight="bold")
        ax.legend(title="classe", fontsize=6, title_fontsize=6, ncol=2)
    for ax in axes.flat[len(variables):]:
        ax.set_visible(False)
    fig.supylabel("Taux de défaut", fontsize=9)
    fig.tight_layout()
    return fig
