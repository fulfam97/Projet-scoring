"""
Modélisation : métriques d'ordonnancement, modèle concurrent (XGBoost), importance SHAP.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy import stats

from utils.binning import woe_encode_regles


# ---------------------------------------------------------------------------
# Métriques d'ordonnancement (5.3)
# ---------------------------------------------------------------------------

def metriques(y, score, nom: str = "") -> dict:
    """AUC-ROC, AUC-PR (brute et normalisée par le taux de défaut), Gini (= 2 AUC - 1) et KS."""
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

    y, score = np.asarray(y, dtype=int), np.asarray(score, dtype=float)
    fpr, tpr, _ = roc_curve(y, score)
    pi = float(y.mean())
    auc = float(roc_auc_score(y, score))
    auc_pr = float(average_precision_score(y, score))
    auc_pr_norm = (auc_pr - pi) / (1 - pi) if pi < 1 else float("nan")
    return {"echantillon": nom, "n": int(y.size), "n_defaut": int(y.sum()), "taux_defaut": pi,
            "auc": auc, "auc_pr": auc_pr, "auc_pr_norm": auc_pr_norm, "gini": 2 * auc - 1, "ks": float(np.max(tpr - fpr))}


# ---------------------------------------------------------------------------
# Modèle concurrent : XGBoost (5.2)
# ---------------------------------------------------------------------------

def matrice_xgb(df: pl.DataFrame, variables: list[str], regles: dict[str, dict], target: str,
                encodage: str = "brut", ref: pl.DataFrame | None = None) -> np.ndarray:
    """Matrice explicative pour XGBoost.
    encodage='brut' : valeurs d'origine (le manquant reste manquant, géré nativement par XGBoost) ;
    les variables qualitatives, sans ordre naturel, sont remplacées par la WOE de leur classe.
    encodage='woe' : chaque variable remplacée par la WOE de sa classe finale (même information que la régression).
    Les WOE sont calculées sur ref (le train)."""
    if encodage == "woe":
        return woe_encode_regles(df, {v: regles[v] for v in variables}, target, ref).to_numpy().astype(float)
    quali = [v for v in variables if not df.schema[v].is_numeric()]
    woe = woe_encode_regles(df, {v: regles[v] for v in quali}, target, ref) if quali else None
    cols = [woe[v] if v in quali else df[v].cast(pl.Float64) for v in variables]
    return pl.DataFrame(cols).to_numpy().astype(float)


def entrainer_xgb(X_train: np.ndarray, y_train, X_valid: np.ndarray, y_valid, seed: int = 0, **params):
    """XGBoost avec arrêt anticipé sur un échantillon de validation tiré du train (le test n'intervient pas).
    Arbres peu profonds et sous-échantillonnage pour limiter le surapprentissage (peu de défauts)."""
    import xgboost as xgb

    reglages = dict(n_estimators=2000, learning_rate=0.03, max_depth=3, min_child_weight=5, subsample=0.8,
                    colsample_bytree=0.8, reg_lambda=1.0, eval_metric="auc", early_stopping_rounds=100,
                    random_state=seed, n_jobs=-1) | params
    modele = xgb.XGBClassifier(**reglages)
    modele.fit(X_train, np.asarray(y_train), eval_set=[(X_valid, np.asarray(y_valid))], verbose=False)
    return modele


def importance_shap(modele, X: np.ndarray, variables: list[str]) -> pl.DataFrame:
    """Importance SHAP (10.1) : contribution absolue moyenne de chaque variable au score de XGBoost,
    et sa part dans le total. Calcul natif de XGBoost (pred_contribs), sans librairie shap."""
    import xgboost as xgb

    contrib = modele.get_booster().predict(xgb.DMatrix(X), pred_contribs=True,
                                           iteration_range=(0, modele.best_iteration + 1))
    moy = np.abs(contrib[:, :-1]).mean(axis=0)          # dernière colonne = constante
    return pl.DataFrame({"variable": variables, "shap_moyen": moy}).with_columns(
        part_shap=pl.col("shap_moyen") / pl.col("shap_moyen").sum()).sort("shap_moyen", descending=True)


def confronter_iv_shap(synthese: pl.DataFrame, shap: pl.DataFrame) -> pl.DataFrame:
    """Rang IV (test) contre rang SHAP : un rang SHAP bien plus faible que le rang IV signale une variable
    dont l'information est déjà portée par d'autres ; l'inverse, une information complémentaire."""
    return (
        synthese.select("variable", "iv_test").join(shap.select("variable", "part_shap"), on="variable")
        .with_columns(rang_iv=pl.col("iv_test").rank("ordinal", descending=True),
                      rang_shap=pl.col("part_shap").rank("ordinal", descending=True))
        .with_columns(ecart_rang=pl.col("rang_iv").cast(pl.Int64) - pl.col("rang_shap").cast(pl.Int64))
        .sort("rang_shap")
    )


# ---------------------------------------------------------------------------
# Régression logistique sur indicatrices (5.1)
# ---------------------------------------------------------------------------

def ordre_risque(df: pl.DataFrame, var: str, regle: dict, target: str) -> list[str]:
    """Classes de la variable triées par taux de défaut croissant (sur df, le train) : la première,
    la moins risquée, sert de référence."""
    from utils.binning import appliquer_regle

    d = appliquer_regle(df, var, regle).with_columns(df[target].alias("y"))
    return d.group_by("classe").agg(pl.col("y").mean()).sort(["y", "classe"])["classe"].to_list()

def rattacher_missing_absent(regles: dict[str, dict], df: pl.DataFrame, target: str) -> tuple[dict[str, dict], list[str]]:
    """Variables sans valeur manquante dans l'apprentissage (`df`) : aucune classe « missing » n'a pu y être
    estimée. Par prudence, un manquant rencontré plus tard (test, OOT, production) est rattaché à la classe
    la plus risquée de la variable. Renvoie les règles complétées et la liste des variables concernées."""
    nouvelles, concernees = dict(regles), []
    for v, r in regles.items():
        if r.get("missing") is None and v in df.columns and df[v].null_count() == 0:
            pire = ordre_risque(df, v, r, target)[-1]
            nouvelles[v] = r | {"missing": pire}
            concernees.append(v)
    return nouvelles, concernees


def matrice_indicatrices(df: pl.DataFrame, variables: list[str], regles: dict[str, dict],
                         ordres: dict[str, list[str]]) -> tuple[np.ndarray, list[str], dict[str, list[int]]]:
    """Une indicatrice par classe, sauf la classe de référence (la moins risquée sur le train).
    Renvoie la matrice, le nom des colonnes et, pour chaque variable, l'indice de ses colonnes
    (dans l'ordre de risque croissant)."""
    from utils.binning import appliquer_regle

    cols, noms, groupes = [], [], {}
    for v in variables:
        classe = appliquer_regle(df, v, regles[v])["classe"]
        groupes[v] = []
        for c in ordres[v][1:]:
            groupes[v].append(len(noms))
            noms.append(f"{v} = {c}")
            cols.append((classe == c).cast(pl.Float64).to_numpy())
    X = np.column_stack(cols) if cols else np.empty((df.height, 0))
    return X, noms, groupes


def ajuster_logit(X: np.ndarray, y, groupes_clients=None):
    """Régression logistique par maximum de vraisemblance (statsmodels), sans régularisation.
    groupes_clients : identifiant client -> erreurs standard robustes par grappes (clients observés plusieurs mois)."""
    import statsmodels.api as sm

    Xc = sm.add_constant(X, has_constant="add")
    kw = {} if groupes_clients is None else {
        "cov_type": "cluster", "cov_kwds": {"groups": np.unique(np.asarray(groupes_clients), return_inverse=True)[1]}}
    return sm.Logit(np.asarray(y, dtype=float), Xc).fit(disp=0, maxiter=200, **kw)


def predire(res, X: np.ndarray) -> np.ndarray:
    import statsmodels.api as sm

    return np.asarray(res.predict(sm.add_constant(X, has_constant="add")))


def coefficients_coherents(res, groupes: dict[str, list[int]], tolerance: float = 0.0) -> dict[str, bool]:
    """Monotonie des coefficients (5.1) : la référence étant la classe la moins risquée et les classes étant
    rangées par risque croissant, les coefficients d'une variable doivent être positifs et croissants."""
    beta = np.asarray(res.params)[1:]
    out = {}
    for v, idx in groupes.items():
        b = beta[idx]
        out[v] = bool(len(b) == 0 or (b[0] > -tolerance and np.all(np.diff(b) >= -tolerance)))
    return out


def test_lr_variable(res_complet, X: np.ndarray, y, groupes: dict[str, list[int]], var: str) -> tuple[float, int, float]:
    """Test du rapport de vraisemblance : modèle complet contre modèle sans les indicatrices de la variable."""
    from scipy.stats import chi2

    idx = groupes[var]
    res_reduit = ajuster_logit(np.delete(X, idx, axis=1), y)
    lr = 2 * (res_complet.llf - res_reduit.llf)
    return float(lr), len(idx), float(chi2.sf(lr, len(idx)))


def plis_clients(df: pl.DataFrame, id_col: str, target: str, k: int = 5, seed: int = 1) -> np.ndarray:
    """Numéro de pli (0 à k-1) de chaque ligne : un client entier dans un seul pli, plis stratifiés sur la cible."""
    from sklearn.model_selection import StratifiedGroupKFold

    y, g = df[target].to_numpy(), df[id_col].to_numpy()
    plis = np.empty(len(y), dtype=int)
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for i, (_, idx) in enumerate(cv.split(np.zeros(len(y)), y, g)):
        plis[idx] = i
    return plis


def gini_hors_pli(X: np.ndarray, y, plis: np.ndarray) -> float:
    """Gini des prédictions hors pli : chaque pli est prédit par un logit estimé sur les autres plis.
    Calculé sur tous les défauts de l'apprentissage, il est bien moins bruité qu'un Gini de validation."""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    p = np.empty(len(y))
    for k in np.unique(plis):
        m = plis == k
        p[m] = predire(ajuster_logit(X[~m], y[~m]), X[m])
    return float(2 * roc_auc_score(y, p) - 1)


def stepwise_liaison(fit: pl.DataFrame, valid: pl.DataFrame, variables_triees: list[str], regles: dict[str, dict],
                     target: str, alpha: float = 0.05, gain_gini_min: float = 0.002,
                     tolerance_coef: float = 0.0, plis: np.ndarray | None = None) -> tuple[list[str], pl.DataFrame]:
    """Sélection pas à pas par ordre de liaison (5.5). Les variables sont essayées par IV décroissante ;
    une variable entre dans le modèle si :
    1. elle est significative (rapport de vraisemblance, seuil alpha) ;
    2. elle améliore le Gini de validation d'au moins gain_gini_min ;
    3. ses coefficients et ceux des variables déjà retenues restent cohérents (positifs, croissants avec le risque).
    Estimation sur `fit`, Gini mesuré sur `valid` : le test reste réservé à la mesure finale.
    plis : si fourni, `fit` est tout l'apprentissage, `valid` est ignoré et le Gini est celui des prédictions
    hors pli (validation croisée par client, gini_hors_pli).
    Renvoie les variables retenues et le journal des décisions."""
    from sklearn.metrics import roc_auc_score

    ordres = {v: ordre_risque(fit, v, regles[v], target) for v in variables_triees}
    y_fit = fit[target].to_numpy()
    y_val = None if plis is not None else valid[target].to_numpy()
    retenues, journal, gini_courant = [], [], 0.0
    for v in variables_triees:
        essai = retenues + [v]
        X_fit, _, groupes = matrice_indicatrices(fit, essai, regles, ordres)
        ligne = {"variable": v, "n_classes": len(ordres[v])}
        if not groupes[v]:
            journal.append(ligne | {"decision": "écartée", "motif": "une seule classe"}); continue
        try:
            res = ajuster_logit(X_fit, y_fit)
        except Exception as e:                       # matrice singulière, non-convergence
            journal.append(ligne | {"decision": "écartée", "motif": f"estimation impossible ({type(e).__name__})"}); continue
        lr, ddl, p = test_lr_variable(res, X_fit, y_fit, groupes, v)
        if plis is not None:
            gini = gini_hors_pli(X_fit, y_fit, plis)
        else:
            X_val, _, _ = matrice_indicatrices(valid, essai, regles, ordres)
            gini = 2 * roc_auc_score(y_val, predire(res, X_val)) - 1
        coh = coefficients_coherents(res, groupes, tolerance_coef)
        ligne |= {"p_lr": p, "gini_valid": gini, "gain_gini": gini - gini_courant}
        if p >= alpha:
            motif = f"non significative (p = {p:.3f})"
        elif gini - gini_courant < gain_gini_min:
            motif = f"gain de Gini insuffisant ({gini - gini_courant:+.4f})"
        elif not all(coh.values()):
            motif = "coefficients incohérents : " + ", ".join(k for k, ok in coh.items() if not ok)
        else:
            motif = None
        if motif:
            journal.append(ligne | {"decision": "écartée", "motif": motif})
        else:
            retenues, gini_courant = essai, gini
            journal.append(ligne | {"decision": "retenue", "motif": ""})
    return retenues, pl.DataFrame(journal)


def reexaminer_ecartees(fit: pl.DataFrame, valid: pl.DataFrame, retenues: list[str], candidates: list[str],
                        regles: dict[str, dict], target: str, alpha: float = 0.05, gain_gini_min: float = 0.002,
                        tolerance_coef: float = 0.0, plis: np.ndarray | None = None) -> tuple[list[str], pl.DataFrame]:
    """Second passage du stepwise (5.5). Le premier passage juge chaque variable une seule fois, face au modèle
    du moment : une variable écartée tôt peut devenir utile une fois les autres présentes. Ici, à chaque tour,
    chaque variable écartée est réessayée face au modèle complet ; parmi celles qui passent les mêmes critères
    (significative, gain de Gini de validation >= gain_gini_min, coefficients cohérents), la meilleure entre.
    Arrêt quand plus aucune ne passe. plis : validation croisée par client, comme dans stepwise_liaison.
    Renvoie les variables retenues et le journal de chaque tour."""
    from sklearn.metrics import roc_auc_score

    ordres = {v: ordre_risque(fit, v, regles[v], target) for v in retenues + candidates}
    y_fit = fit[target].to_numpy()
    y_val = None if plis is not None else valid[target].to_numpy()

    def evaluer(variables):
        X_fit, _, groupes = matrice_indicatrices(fit, variables, regles, ordres)
        res = ajuster_logit(X_fit, y_fit)
        if plis is not None:
            return res, X_fit, groupes, gini_hors_pli(X_fit, y_fit, plis)
        X_val, _, _ = matrice_indicatrices(valid, variables, regles, ordres)
        return res, X_fit, groupes, 2 * roc_auc_score(y_val, predire(res, X_val)) - 1

    gini0 = evaluer(retenues)[3]
    restantes = [v for v in candidates if len(ordres[v]) > 1]
    journal, tour = [], 0
    while restantes:
        tour += 1
        essais = []
        for v in restantes:
            try:
                res, X, groupes, gini = evaluer(retenues + [v])
            except Exception:                        # matrice singulière, non-convergence
                continue
            p = test_lr_variable(res, X, y_fit, groupes, v)[2]
            coherent = all(coefficients_coherents(res, groupes, tolerance_coef).values())
            essais.append({"tour": tour, "variable": v, "p_lr": p, "gini_valid": gini, "gain_gini": gini - gini0,
                           "coherent": coherent,
                           "eligible": p < alpha and gini - gini0 >= gain_gini_min and coherent})
        eligibles = [e for e in essais if e["eligible"]]
        meilleure = max(eligibles, key=lambda e: e["gain_gini"])["variable"] if eligibles else None
        journal += [e | {"decision": "ajoutée" if e["variable"] == meilleure else ""} for e in essais]
        if meilleure is None:
            break
        retenues = retenues + [meilleure]
        restantes.remove(meilleure)
        gini0 = next(e["gini_valid"] for e in essais if e["variable"] == meilleure)
    return retenues, pl.DataFrame(journal)


# ---------------------------------------------------------------------------
# Diagnostics du modèle retenu (5.1, 5.4)
# ---------------------------------------------------------------------------

def tests_par_variable(res, X: np.ndarray, y, groupes: dict[str, list[int]]) -> pl.DataFrame:
    """Par variable : rapport de vraisemblance (retrait de toutes ses indicatrices) et Wald conjoint
    (avec la covariance de `res`, robuste par grappes si le modèle l'est)."""
    lignes = []
    for v, idx in groupes.items():
        lr, ddl, p_lr = test_lr_variable(res, X, y, groupes, v)
        R = np.zeros((len(idx), X.shape[1] + 1))
        for k, j in enumerate(idx):
            R[k, j + 1] = 1.0
        w = res.wald_test(R, scalar=True)
        lignes.append({"variable": v, "ddl": ddl, "lr": lr, "p_lr": p_lr,
                       "wald": float(w.statistic), "p_wald": float(w.pvalue)})
    return pl.DataFrame(lignes).sort("lr", descending=True)


def odds_ratios(res, noms: list[str]) -> pl.DataFrame:
    """Coefficients par modalité, p-value (Wald), odds ratio et IC à 95 % (5.1)."""
    ic = np.asarray(res.conf_int())
    return pl.DataFrame({
        "terme": ["constante"] + noms, "coefficient": np.asarray(res.params), "p_value": np.asarray(res.pvalues),
        "odds_ratio": np.exp(np.asarray(res.params)), "or_ic95_bas": np.exp(ic[:, 0]), "or_ic95_haut": np.exp(ic[:, 1]),
    })


def vif_indicatrices(X: np.ndarray, noms: list[str]) -> pl.DataFrame:
    """VIF de chaque indicatrice (5.4) : VIF > 5 préoccupant, > 10 sévère."""
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    Xc = sm.add_constant(X, has_constant="add")
    return pl.DataFrame({"indicatrice": noms,
                         "vif": [float(variance_inflation_factor(Xc, j + 1)) for j in range(X.shape[1])]}
                        ).sort("vif", descending=True)

def retirer_bornes(regle: dict, a_retirer: list[float]) -> dict:
    """Fusionne des classes adjacentes d'une règle numérique en retirant les bornes qui les séparent
    (regroupement d'une modalité non significative avec sa voisine, 5.1). Le rattachement du missing
    à une classe est reporté sur la classe fusionnée."""
    from utils.binning import _libelles

    anciennes = regle["bornes"]
    bornes = [b for b in anciennes if not any(np.isclose(b, a) for a in a_retirer)]
    assert len(bornes) == len(anciennes) - len(a_retirer), "borne à retirer introuvable"
    methode = regle.get("methode") or "inconnue"
    nouvelle = regle | {"bornes": bornes,
                        "methode": methode if methode.endswith("+ regroupement") else f"{methode} + regroupement"}
    if regle.get("missing"):
        i = _libelles(anciennes).index(regle["missing"])
        haut = anciennes[i] if i < len(anciennes) else np.inf
        nouvelle["missing"] = _libelles(bornes)[int(np.searchsorted(np.asarray(bornes, dtype=float), haut, side="left"))]
    return nouvelle


# ---------------------------------------------------------------------------
# Optimisation des hyperparamètres de XGBoost (5.2)
# ---------------------------------------------------------------------------

GRILLE_XGB = {
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "min_child_weight": [1, 5, 10, 20, 50],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.7, 0.9, 1.0],
    "reg_lambda": [0.1, 1.0, 5.0, 10.0],
    "gamma": [0.0, 0.5, 1.0],
}


def optimiser_xgb(X: np.ndarray, y, groupes, n_essais: int = 30, n_plis: int = 5, grille: dict | None = None,
                  seed: int = 0) -> tuple[dict, pl.DataFrame]:
    """Recherche aléatoire des hyperparamètres de XGBoost par validation croisée **par client**
    (StratifiedGroupKFold : un client n'est jamais à la fois en estimation et en validation, plis stratifiés
    sur le défaut). Chaque combinaison est jugée sur le Gini moyen des plis de validation, avec arrêt anticipé
    dans chaque pli. À appeler sur l'apprentissage seulement : le test n'intervient pas.
    Renvoie la meilleure combinaison et le tableau de toutes les combinaisons essayées."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    grille = grille or GRILLE_XGB
    y, groupes = np.asarray(y), np.asarray(groupes)
    rng = np.random.default_rng(seed)
    plis = list(StratifiedGroupKFold(n_splits=n_plis, shuffle=True, random_state=seed).split(X, y, groupes))
    vus, lignes = set(), []
    while len(lignes) < n_essais:
        params = {k: v[rng.integers(len(v))] for k, v in grille.items()}
        cle = tuple(sorted(params.items()))
        if cle in vus:
            continue
        vus.add(cle)
        ginis, arbres = [], []
        for i_est, i_val in plis:
            m = entrainer_xgb(X[i_est], y[i_est], X[i_val], y[i_val], seed=seed, **params)
            ginis.append(2 * roc_auc_score(y[i_val], m.predict_proba(X[i_val])[:, 1]) - 1)
            arbres.append(m.best_iteration + 1)
        lignes.append(params | {"gini_cv": float(np.mean(ginis)), "gini_cv_ecart_type": float(np.std(ginis)),
                                "n_arbres_moyen": float(np.mean(arbres))})
    resultats = pl.DataFrame(lignes).sort("gini_cv", descending=True)
    meilleurs = {k: resultats[k][0] for k in grille}
    return meilleurs, resultats


# ---------------------------------------------------------------------------
# Comparaison des modèles : incertitude et courbes ROC (5.3)
# ---------------------------------------------------------------------------

def gini_bootstrap(y, scores: dict[str, np.ndarray], groupes, reference: str | None = None, n_tirages: int = 1000,
                   niveau: float = 0.95, seed: int = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Intervalles de confiance du Gini et de l'AUC-PR par bootstrap **par client** (on tire les clients avec remise,
    toutes les lignes d'un client tiré sont reprises). Renvoie :
    - le Gini et l'AUC-PR de chaque modèle avec leurs intervalles de confiance ;
    - les écarts de chaque modèle avec le modèle de référence et leurs intervalles : si l'intervalle
      ne contient pas 0, la différence est significative.
    Implémentation par pondération : chaque ligne reçoit le nombre de fois où son client a été tiré."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y)
    pi = float(y.mean())
    _, idx_client = np.unique(np.asarray(groupes), return_inverse=True)
    n_clients = idx_client.max() + 1
    rng = np.random.default_rng(seed)
    noms = list(scores)
    tirages_g = np.empty((n_tirages, len(noms)))
    tirages_pr = np.empty((n_tirages, len(noms)))
    tirages_prn = np.empty((n_tirages, len(noms)))
    for b in range(n_tirages):
        poids = np.bincount(rng.integers(0, n_clients, n_clients), minlength=n_clients)[idx_client]
        pi_b = float(np.average(y, weights=poids))
        for j, nom in enumerate(noms):
            tirages_g[b, j] = 2 * roc_auc_score(y, scores[nom], sample_weight=poids) - 1
            pr_b = average_precision_score(y, scores[nom], sample_weight=poids)
            tirages_pr[b, j] = pr_b
            tirages_prn[b, j] = (pr_b - pi_b) / (1 - pi_b) if pi_b < 1 else np.nan
    a = (1 - niveau) / 2
    auc_prs = [float(average_precision_score(y, scores[n])) for n in noms]
    gini = pl.DataFrame({
        "modele": noms,
        "taux_defaut": [pi] * len(noms),
        "gini": [2 * roc_auc_score(y, scores[n]) - 1 for n in noms],
        "ic_bas": np.quantile(tirages_g, a, axis=0), "ic_haut": np.quantile(tirages_g, 1 - a, axis=0),
        "auc_pr": auc_prs,
        "auc_pr_ic_bas": np.quantile(tirages_pr, a, axis=0), "auc_pr_ic_haut": np.quantile(tirages_pr, 1 - a, axis=0),
        "auc_pr_norm": [(pr - pi) / (1 - pi) if pi < 1 else float("nan") for pr in auc_prs],
        "auc_pr_norm_ic_bas": np.quantile(tirages_prn, a, axis=0), "auc_pr_norm_ic_haut": np.quantile(tirages_prn, 1 - a, axis=0),
    })
    reference = reference or noms[-1]
    r = noms.index(reference)
    ecarts = pl.DataFrame([
        {
            "modele": n, "reference": reference,
            "ecart_gini": float(gini["gini"][j] - gini["gini"][r]),
            "ic_bas": float(np.quantile(tirages_g[:, j] - tirages_g[:, r], a)),
            "ic_haut": float(np.quantile(tirages_g[:, j] - tirages_g[:, r], 1 - a)),
            "ecart_auc_pr": float(gini["auc_pr"][j] - gini["auc_pr"][r]),
            "auc_pr_ic_bas": float(np.quantile(tirages_pr[:, j] - tirages_pr[:, r], a)),
            "auc_pr_ic_haut": float(np.quantile(tirages_pr[:, j] - tirages_pr[:, r], 1 - a)),
        }
        for j, n in enumerate(noms) if j != r
    ]).with_columns(
        significatif=(pl.col("ic_bas") > 0) | (pl.col("ic_haut") < 0),
        significatif_auc_pr=(pl.col("auc_pr_ic_bas") > 0) | (pl.col("auc_pr_ic_haut") < 0),
    )
    return gini, ecarts


def courbes_roc(y, scores: dict[str, np.ndarray], titre: str = "Courbes ROC — échantillon de test", ax=None):
    """Courbes ROC superposées (taux de défauts détectés en fonction du taux de sains écartés), avec le Gini
    de chaque modèle en légende."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    for nom, s in scores.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, label=f"{nom} (Gini = {2 * roc_auc_score(y, s) - 1:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="hasard")
    ax.set(xlabel="taux de faux positifs (sains classés risqués)", ylabel="taux de vrais positifs (défauts détectés)",
           title=titre)
    ax.legend(loc="lower right", fontsize=8)
    return ax


def courbes_pr(y, scores: dict[str, np.ndarray], titre: str = "Courbes Précision-Rappel", ax=None):
    """Courbes Précision-Rappel superposées, avec l'AUC-PR en légende et le taux de défaut en référence."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score, precision_recall_curve

    y = np.asarray(y, dtype=int)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    base = float(y.mean())
    for nom, s in scores.items():
        prec, rec, _ = precision_recall_curve(y, s)
        ap = float(average_precision_score(y, s))
        ap_norm = (ap - base) / (1 - base) if base < 1 else float("nan")
        ax.plot(rec, prec, label=f"{nom} (AUC-PR = {ap:.3f} | norm. = {ap_norm:.3f})")
    ax.axhline(base, linestyle="--", color="grey", label=f"hasard / taux défaut ({base:.2%})")
    ax.set(xlabel="rappel (part des défauts captés)", ylabel="précision (taux de défaut parmi les alertés)",
           title=titre)
    ax.legend(loc="upper right", fontsize=8)
    return ax


# ---------------------------------------------------------------------------
# Interactions : détection par XGBoost (SHAP), intégration en variables croisées
# ---------------------------------------------------------------------------

def interactions_shap(modele, X: np.ndarray, variables: list[str], n_max: int = 10_000, seed: int = 0) -> pl.DataFrame:
    """Interactions de XGBoost (SHAP interaction values, 10.1) : pour chaque paire de variables, contribution
    absolue moyenne de leur effet conjoint, au-delà de leurs effets séparés. Calcul natif XGBoost sur un
    sous-échantillon de n_max lignes (coût en n x p²)."""
    import xgboost as xgb

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n_max, len(X)), replace=False)
    inter = modele.get_booster().predict(xgb.DMatrix(X[idx]), pred_interactions=True,
                                         iteration_range=(0, modele.best_iteration + 1))[:, :-1, :-1]
    m = np.abs(inter).mean(axis=0)
    principal = np.diag(m)
    i, j = np.triu_indices(len(variables), k=1)
    return pl.DataFrame({
        "var_a": [variables[k] for k in i], "var_b": [variables[k] for k in j],
        "interaction": 2 * m[i, j],                                   # phi_ab + phi_ba
        "rapport_effet_principal": 2 * m[i, j] / np.minimum(principal[i], principal[j]),
    }).sort("interaction", descending=True)


def nom_croisement(a: str, b: str) -> str:
    return f"{a}_x_{b}"


def croiser(df: pl.DataFrame, a: str, b: str, regles: dict[str, dict]) -> pl.DataFrame:
    """Ajoute la variable croisée a x b : couple (classe de a, classe de b) des découpages finaux."""
    from utils.binning import appliquer_regle

    ca, cb = appliquer_regle(df, a, regles[a])["classe"], appliquer_regle(df, b, regles[b])["classe"]
    return df.with_columns((ca + " | " + cb).alias(nom_croisement(a, b)))


def ajouter_croisements(df: pl.DataFrame, croisements: list[tuple[str, str]], regles: dict[str, dict]) -> pl.DataFrame:
    for a, b in croisements:
        df = croiser(df, a, b, regles)
    return df


def _fusion_ratio(n, d, e, part_min: float, defauts_min: int, ecart_min: float) -> list[list[int]]:
    """Cellules triées par ratio défauts observés / attendus ; fusion de cellules adjacentes jusqu'à respecter
    effectif minimal, défauts minimaux et écart relatif de ratio minimal entre groupes voisins."""
    groupes, total = [[i] for i in range(len(n))], n.sum()
    while len(groupes) > 1:
        ng, dg, eg = (np.array([x[g].sum() for g in groupes]) for x in (n, d, e))
        ratio = (dg + 0.5) / (eg + 0.5)
        petits = np.flatnonzero((ng < part_min * total) | (dg < defauts_min))
        if petits.size:
            k = petits[np.argmin(ng[petits])]
            j = min((v for v in (k - 1, k + 1) if 0 <= v < len(groupes)), key=lambda v: abs(ratio[v] - ratio[k]))
            i = min(k, j)
        else:
            ecarts = ratio[1:] / ratio[:-1] - 1
            if ecarts.min() >= ecart_min:
                break
            i = int(np.argmin(ecarts))
        groupes[i:i + 2] = [groupes[i] + groupes[i + 1]]
    return groupes


def regle_croisement(fit: pl.DataFrame, a: str, b: str, regles: dict[str, dict], target: str, pd_base: np.ndarray,
                     part_min: float = 0.05, defauts_min: int = 20, ecart_min: float = 0.3) -> dict:
    """Découpage de la variable croisée a x b sur fit. Chaque cellule est comparée au modèle sans interaction :
    ratio = défauts observés / défauts attendus (somme de pd_base). Cellules triées par ratio puis fusionnées
    (taille, défauts, écart de 30 %, 4.5-4.6) : le croisement ne capte que le risque que les effets séparés
    de a et b n'expliquent pas. Cellule absente de fit : rattachée par prudence au groupe le plus risqué."""
    nom = nom_croisement(a, b)
    cel = (croiser(fit, a, b, regles).select(nom, target).with_columns(e=pl.Series(pd_base))
           .group_by(nom).agg(n=pl.len(), d=pl.col(target).sum(), e=pl.col("e").sum())
           .with_columns(ratio=(pl.col("d") + 0.5) / (pl.col("e") + 0.5)).sort("ratio"))
    groupes = _fusion_ratio(*(cel[c].to_numpy().astype(float) for c in ("n", "d", "e")), part_min, defauts_min, ecart_min)
    cellules = cel[nom].to_list()
    ordre = [f"G{k + 1}" for k in range(len(groupes))]
    return {"type": "quali", "groupes": {cellules[i]: f"G{k + 1}" for k, g in enumerate(groupes) for i in g},
            "ordre": ordre, "missing": ordre[-1]}


def _ajuster_valid(fit, valid, variables, regles, target, ordres):
    from sklearn.metrics import roc_auc_score

    X_fit, _, groupes = matrice_indicatrices(fit, variables, regles, ordres)
    X_val, _, _ = matrice_indicatrices(valid, variables, regles, ordres)
    res = ajuster_logit(X_fit, fit[target].to_numpy())
    return res, predire(res, X_fit), 2 * roc_auc_score(valid[target].to_numpy(), predire(res, X_val)) - 1, groupes


def tester_croisements(fit: pl.DataFrame, valid: pl.DataFrame, variables: list[str], paires: list[tuple[str, str]],
                       regles: dict[str, dict], target: str, alpha: float = 0.05, gain_gini_min: float = 0.002,
                       **params) -> tuple[list[str], dict[str, dict], dict[str, list[str]], list[tuple[str, str]], pl.DataFrame]:
    """Ajoute au modèle, paire par paire (interaction SHAP décroissante), la variable croisée a x b, en gardant
    a et b. Retenue si significative (rapport de vraisemblance), gain de Gini de validation >= gain_gini_min et
    coefficients cohérents. Chaque croisement est construit par rapport au modèle courant.
    Classes du croisement ordonnées par ratio observé / attendu (référence = ratio le plus bas).
    Renvoie variables, règles complétées, ordres, croisements retenus et journal."""
    from scipy.stats import chi2

    regles = dict(regles)
    ordres = {v: ordre_risque(fit, v, regles[v], target) for v in variables}
    res0, pd0, gini0, _ = _ajuster_valid(fit, valid, variables, regles, target, ordres)
    retenus, journal = [], []
    for a, b in paires:
        nom, ligne = nom_croisement(a, b), {"var_a": a, "var_b": b}
        regle = regle_croisement(fit, a, b, regles, target, pd0, **params)
        ligne["n_classes"] = len(regle["ordre"])
        if len(regle["ordre"]) < 2:
            journal.append(ligne | {"decision": "écartée", "motif": "aucun écart au modèle sans interaction"}); continue
        r, o = regles | {nom: regle}, ordres | {nom: regle["ordre"]}
        f, v = croiser(fit, a, b, regles), croiser(valid, a, b, regles)
        try:
            res, pd1, gini, groupes = _ajuster_valid(f, v, variables + [nom], r, target, o)
        except np.linalg.LinAlgError:
            journal.append(ligne | {"decision": "écartée", "motif": "non estimable : colinéaire avec a et b"}); continue
        p = float(chi2.sf(2 * (res.llf - res0.llf), len(regle["ordre"]) - 1))
        coh = coefficients_coherents(res, groupes)
        ligne |= {"p_lr": p, "gini_valid": gini, "gain_gini": gini - gini0}
        if p >= alpha:
            motif = f"non significatif (p = {p:.3f})"
        elif gini - gini0 < gain_gini_min:
            motif = f"gain de Gini insuffisant ({gini - gini0:+.4f})"
        elif not all(coh.values()):
            motif = "coefficients incohérents : " + ", ".join(k for k, ok in coh.items() if not ok)
        else:
            motif = None
        if motif:
            journal.append(ligne | {"decision": "écartée", "motif": motif}); continue
        journal.append(ligne | {"decision": "retenue", "motif": ""})
        variables, regles, ordres = variables + [nom], r, o
        res0, pd0, gini0, fit, valid = res, pd1, gini, f, v
        retenus.append((a, b))
    return variables, regles, ordres, retenus, pl.DataFrame(journal)


# ---------------------------------------------------------------------------
# Importance par permutation (10.1)
# ---------------------------------------------------------------------------

def importance_permutation(df: pl.DataFrame, variables: list[str], target: str, predire_df,
                           n_repet: int = 10, seed: int = 0) -> pl.DataFrame:
    """Importance par permutation (10.1) : perte de Gini quand les valeurs d'une variable sont mélangées
    (le lien avec la cible est rompu, la distribution conservée). predire_df : fonction df -> score.
    Moyenne et écart-type sur n_repet permutations. S'applique à tout modèle, en points de Gini."""
    from sklearn.metrics import roc_auc_score

    y = df[target].to_numpy()
    gini = lambda s: 2 * roc_auc_score(y, s) - 1
    g0, lignes = gini(predire_df(df)), []
    for v in variables:
        pertes = [g0 - gini(predire_df(df.with_columns(pl.col(v).shuffle(seed=seed + r)))) for r in range(n_repet)]
        lignes.append({"variable": v, "perte_gini": float(np.mean(pertes)), "ecart_type": float(np.std(pertes))})
    return pl.DataFrame(lignes).with_columns(gini_complet=pl.lit(g0)).sort("perte_gini", descending=True)


def _fusion_paire(regle: dict, a: str, b: str) -> dict | None:
    """Fusionne les classes a et b d'une règle (5.1). Manquant : rattaché à l'autre classe. Numérique : seulement
    si les deux classes sont contiguës (None sinon). Qualitative : b rejoint le groupe de a."""
    from utils.binning import _libelles

    if "missing" in (a, b):
        return regle | {"missing": b if a == "missing" else a}
    if regle["type"] == "quali":
        return regle | {"groupes": {m: (a if g == b else g) for m, g in regle["groupes"].items()},
                        "ordre": [g for g in regle["ordre"] if g != b]}
    libelles = _libelles(regle["bornes"])
    i, j = sorted((libelles.index(a), libelles.index(b)))
    if j - i != 1:
        return None
    return retirer_bornes(regle, [regle["bornes"][i]])


def regrouper_non_significatives(df: pl.DataFrame, variables: list[str], regles: dict[str, dict], target: str,
                                 alpha: float = 0.05, max_iter: int = 30, id_col: str | None = None,
                                 coherence: bool = True) -> tuple[dict[str, dict], pl.DataFrame]:
    """Test par modalité (5.1) appliqué automatiquement : tant qu'une indicatrice n'est pas significative
    (p > alpha), la modalité la moins significative est fusionnée avec sa voisine moins risquée (la référence
    pour la première). Le modèle est réestimé après chaque fusion.
    id_col : identifiant client -> p-values issues d'erreurs standard clusterisées par client, comme dans
    logit_final (sinon une modalité gardée ici peut ne plus être significative dans le modèle final).
    coherence : une fois toutes les modalités significatives, fusionne aussi les classes dont les coefficients
    ne croissent pas avec le risque (5.1), comme stepwise_guide. Renvoie les règles et le journal."""
    regles, journal, bloquees, incoherentes = dict(regles), [], set(), set()
    grappes = None if id_col is None else df[id_col]
    for _ in range(max_iter):
        ordres = {v: ordre_risque(df, v, regles[v], target) for v in variables}
        X, _, groupes = matrice_indicatrices(df, variables, regles, ordres)
        res = ajuster_logit(X, df[target], groupes_clients=grappes)
        p = np.asarray(res.pvalues)[1:]
        cand = sorted(((p[j], v, k) for v, idx in groupes.items() for k, j in enumerate(idx)
                       if p[j] > alpha and (v, ordres[v][k + 1]) not in bloquees), reverse=True)
        if cand:
            pv, v, k = cand[0]
            a, b = ordres[v][k], ordres[v][k + 1]
            nouvelle = _fusion_paire(regles[v], a, b)
            journal.append({"variable": v, "modalite": b, "fusionnee_avec": a, "p_value": float(pv),
                            "motif": "non significative", "fusion": nouvelle is not None})
            if nouvelle is None:
                bloquees.add((v, b))
            else:
                regles[v] = nouvelle
            continue
        if not coherence:
            break
        coh = coefficients_coherents(res, groupes)
        v = next((v for v, ok in coh.items() if not ok and v not in incoherentes), None)
        if v is None:
            break
        coefs = np.asarray(res.params)[1:][groupes[v]]
        c = np.concatenate([[0.0], coefs])
        k = next(i for i in range(len(c) - 1) if c[i + 1] < c[i])
        nouvelle = _fusionner_incoherence(regles[v], ordres[v], coefs)
        journal.append({"variable": v, "modalite": ordres[v][k + 1], "fusionnee_avec": ordres[v][k], "p_value": None,
                        "motif": "coefficients non monotones", "fusion": nouvelle is not None})
        if nouvelle is None:
            incoherentes.add(v)
        else:
            regles[v] = nouvelle
    schema = {"variable": pl.String, "modalite": pl.String, "fusionnee_avec": pl.String, "p_value": pl.Float64,
              "motif": pl.String, "fusion": pl.Boolean}
    return regles, pl.DataFrame(journal, schema=schema)


# ---------------------------------------------------------------------------
# Sélection guidée par le modèle concurrent, avec regroupement automatique (5.1, 5.5)
# ---------------------------------------------------------------------------

def _fusionner_incoherence(regle: dict, ordre: list[str], coefs: np.ndarray) -> dict | None:
    """Une étape de regroupement (5.1) : première paire de classes, dans l'ordre de risque, dont le coefficient
    décroît ; les deux classes sont fusionnées. None si impossible (classes non contiguës d'une numérique)."""
    from utils.binning import _libelles

    c = np.concatenate([[0.0], coefs])                # la référence vaut 0
    k = next((i for i in range(len(c) - 1) if c[i + 1] < c[i]), None)
    if k is None:
        return None
    a, b = ordre[k], ordre[k + 1]
    if "missing" in (a, b):                           # manquant rattaché à la classe voisine
        return regle | {"missing": b if a == "missing" else a}
    if regle["type"] == "quali":
        return regle | {"groupes": {m: (a if g == b else g) for m, g in regle["groupes"].items()},
                        "ordre": [g for g in regle["ordre"] if g != b]}
    libelles = _libelles(regle["bornes"])
    i, j = sorted((libelles.index(a), libelles.index(b)))
    if j - i != 1:
        return None
    return retirer_bornes(regle, [regle["bornes"][i]])


def stepwise_guide(fit: pl.DataFrame, valid: pl.DataFrame, retenues: list[str], candidates: list[str],
                   regles: dict[str, dict], target: str, alpha: float = 0.05, gain_gini_min: float = 0.001,
                   max_fusions: int = 5, plis: np.ndarray | None = None) -> tuple[list[str], dict[str, dict], pl.DataFrame]:
    """Sélection guidée (5.5) : candidates essayées dans l'ordre donné (ex. importance par permutation de
    XGBoost). Coefficients incohérents → les classes inversées sont fusionnées (5.1) et la variable réessayée,
    jusqu'à max_fusions fois. Retenue si significative, cohérente et gain de Gini de validation >= seuil.
    plis : validation croisée par client, comme dans stepwise_liaison.
    Renvoie les variables, les règles (avec regroupements) et le journal."""
    from sklearn.metrics import roc_auc_score

    regles = dict(regles)
    y_fit = fit[target].to_numpy()
    y_val = None if plis is not None else valid[target].to_numpy()

    def evaluer(variables, r):
        ordres = {v: ordre_risque(fit, v, r[v], target) for v in variables}
        X_fit, _, groupes = matrice_indicatrices(fit, variables, r, ordres)
        res = ajuster_logit(X_fit, y_fit)
        if plis is not None:
            return res, X_fit, groupes, ordres, gini_hors_pli(X_fit, y_fit, plis)
        X_val, _, _ = matrice_indicatrices(valid, variables, r, ordres)
        return res, X_fit, groupes, ordres, 2 * roc_auc_score(y_val, predire(res, X_val)) - 1

    gini0 = evaluer(retenues, regles)[4]
    journal = []
    for v in candidates:
        regle, n_fusions, motif = regles[v], 0, None
        while True:
            res, X, groupes, ordres, gini = evaluer(retenues + [v], regles | {v: regle})
            if not groupes[v]:
                motif = "une seule classe"
                break
            coh = coefficients_coherents(res, groupes)
            if all(coh.values()):
                break
            if not coh[v] and n_fusions < max_fusions:
                nouvelle = _fusionner_incoherence(regle, ordres[v], np.asarray(res.params)[1:][groupes[v]])
                if nouvelle is not None:
                    regle, n_fusions = nouvelle, n_fusions + 1
                    continue
            motif = "coefficients incohérents : " + ", ".join(k for k, ok in coh.items() if not ok)
            break
        ligne = {"variable": v, "n_fusions": n_fusions, "n_classes": len(ordres[v])}
        if motif is None:
            p = test_lr_variable(res, X, y_fit, groupes, v)[2]
            ligne |= {"p_lr": p, "gini_valid": gini, "gain_gini": gini - gini0}
            if p >= alpha:
                motif = f"non significative (p = {p:.3f})"
            elif gini - gini0 < gain_gini_min:
                motif = f"gain de Gini insuffisant ({gini - gini0:+.4f})"
        if motif:
            journal.append(ligne | {"decision": "écartée", "motif": motif})
            continue
        journal.append(ligne | {"decision": "retenue", "motif": ""})
        retenues, regles, gini0 = retenues + [v], regles | {v: regle}, gini
    return retenues, regles, pl.DataFrame(journal)


def logit_final(train: pl.DataFrame, test: pl.DataFrame, variables: list[str], regles: dict[str, dict],
                target: str, id_col: str) -> dict:
    """Réestimation d'une variante de régression sur tout l'apprentissage (erreurs robustes par client) :
    manquants absents du train rattachés à la classe la plus risquée, référence = classe la moins risquée.
    Renvoie le modèle, les matrices, les groupes, les ordres et les règles utilisées."""
    r, _ = rattacher_missing_absent({v: regles[v] for v in variables}, train, target)
    ordres = {v: ordre_risque(train, v, r[v], target) for v in variables}
    X_train, noms, groupes = matrice_indicatrices(train, variables, r, ordres)
    X_test, _, _ = matrice_indicatrices(test, variables, r, ordres)
    res = ajuster_logit(X_train, train[target], groupes_clients=train[id_col])
    return {"res": res, "X_train": X_train, "X_test": X_test, "noms": noms, "groupes": groupes,
            "ordres": ordres, "regles": r, "coherent": all(coefficients_coherents(res, groupes).values())}


# ---------------------------------------------------------------------------
# Sous-segmentation : une grille par sous-population (1.4)
# ---------------------------------------------------------------------------

def _modele_sous_population(fit: pl.DataFrame, valid: pl.DataFrame, candidates: list[str], regles: dict[str, dict],
                            target: str, gain_gini_min: float) -> tuple[list[str], dict[str, dict]]:
    """Sélection guidée (avec regroupement des classes incohérentes) puis test par modalité, sur une sous-population."""
    candidates = [v for v in candidates if fit[v].drop_nulls().n_unique() > 1]
    variables, r, _ = stepwise_guide(fit, valid, [], candidates, regles, target, gain_gini_min=gain_gini_min)
    if variables:
        r, _ = regrouper_non_significatives(fit, variables, r, target)
    return variables, r


def predire_sous_population(df_fit: pl.DataFrame, df_pred: pl.DataFrame, variables: list[str], regles: dict[str, dict],
                             target: str) -> tuple[np.ndarray, object, int]:
    """Logit estimé sur df_fit, prédit sur df_pred ; renvoie aussi le modèle et le nombre de paramètres."""
    r, _ = rattacher_missing_absent({v: regles[v] for v in variables}, df_fit, target)
    ordres = {v: ordre_risque(df_fit, v, r[v], target) for v in variables}
    X_fit, _, _ = matrice_indicatrices(df_fit, variables, r, ordres)
    X_pred, _, _ = matrice_indicatrices(df_pred, variables, r, ordres)
    res = ajuster_logit(X_fit, df_fit[target])
    return predire(res, X_pred), res, X_fit.shape[1] + 1


def comparer_sous_segmentations(fit: pl.DataFrame, valid: pl.DataFrame, candidats: dict[str, pl.Expr],
                                candidates: list[str], regles: dict[str, dict], target: str,
                                reference: tuple[list[str], dict[str, dict]], defauts_min: int = 200,
                                gain_gini_min: float = 0.001) -> tuple[pl.DataFrame, dict]:
    """Pour chaque coupure candidate (expression booléenne), un modèle par sous-population : sélection guidée sur
    l'estimation, prédictions assemblées sur la validation. Comparé au modèle unique `reference` (variables, règles)
    estimé sur les mêmes données : Gini de validation global et AIC (somme des AIC des deux modèles).
    Une coupure dont une sous-population a moins de defauts_min défauts d'estimation n'est pas modélisée.
    Renvoie le tableau de comparaison et, pour chaque coupure, les variables et règles de chaque sous-population."""
    from sklearn.metrics import roc_auc_score

    y_val = valid[target].to_numpy()
    p_ref, res_ref, _ = predire_sous_population(fit, valid, *reference, target)
    lignes = [{"coupure": "modèle unique", "part_a": None, "defauts_a": int(fit[target].sum()), "defauts_b": None,
               "variables_a": len(reference[0]), "variables_b": None,
               "gini_valid": 2 * roc_auc_score(y_val, p_ref) - 1, "aic": float(res_ref.aic)}]
    sous_modeles = {}
    for nom, expr in candidats.items():
        masque_f = fit.select(expr.fill_null(False)).to_series().to_numpy()
        masque_v = valid.select(expr.fill_null(False)).to_series().to_numpy()
        fa, fb, va, vb = fit.filter(masque_f), fit.filter(~masque_f), valid.filter(masque_v), valid.filter(~masque_v)
        ligne = {"coupure": nom, "part_a": float(masque_f.mean()), "defauts_a": int(fa[target].sum()),
                 "defauts_b": int(fb[target].sum())}
        if min(ligne["defauts_a"], ligne["defauts_b"]) < defauts_min:
            lignes.append(ligne | {"motif": f"moins de {defauts_min} défauts dans une sous-population"})
            continue
        (vars_a, r_a), (vars_b, r_b) = (_modele_sous_population(f, v, candidates, regles, target, gain_gini_min)
                                        for f, v in ((fa, va), (fb, vb)))
        p = np.empty(valid.height)
        p_a, res_a, _ = predire_sous_population(fa, va, vars_a, r_a, target)
        p_b, res_b, _ = predire_sous_population(fb, vb, vars_b, r_b, target)
        p[masque_v], p[~masque_v] = p_a, p_b
        sous_modeles[nom] = {"expr": expr, "a": (vars_a, r_a), "b": (vars_b, r_b)}
        lignes.append(ligne | {"variables_a": len(vars_a), "variables_b": len(vars_b),
                               "gini_valid": 2 * roc_auc_score(y_val, p) - 1, "aic": float(res_a.aic + res_b.aic),
                               "gini_valid_a": 2 * roc_auc_score(va[target].to_numpy(), p_a) - 1,
                               "gini_valid_b": 2 * roc_auc_score(vb[target].to_numpy(), p_b) - 1})
    return pl.DataFrame(lignes, infer_schema_length=None), sous_modeles


def logit_sous_segmente(train: pl.DataFrame, test: pl.DataFrame, sous_modele: dict, target: str,
                        id_col: str) -> dict:
    """Réestimation sur tout l'apprentissage des deux modèles d'une sous-segmentation (logit_final sur chaque
    sous-population) ; prédictions de test réassemblées dans l'ordre des lignes."""
    expr = sous_modele["expr"].fill_null(False)
    m_tr, m_te = (d.select(expr).to_series().to_numpy() for d in (train, test))
    finaux = {"a": logit_final(train.filter(m_tr), test.filter(m_te), *sous_modele["a"], target, id_col),
              "b": logit_final(train.filter(~m_tr), test.filter(~m_te), *sous_modele["b"], target, id_col)}
    p = np.empty(test.height)
    p[m_te] = predire(finaux["a"]["res"], finaux["a"]["X_test"])
    p[~m_te] = predire(finaux["b"]["res"], finaux["b"]["X_test"])
    return {"finaux": finaux, "pd_test": p, "masque_test": m_te, "masque_train": m_tr}


def coupures_quantiles(df: pl.DataFrame, variables: list[str], quantiles=(0.1, 0.25, 0.5, 0.75, 0.9),
                       chiffres: int = 2) -> dict[str, pl.Expr]:
    """Coupures candidates « variable > seuil » aux quantiles de chaque variable numérique (seuils arrondis à
    `chiffres` chiffres significatifs, doublons retirés)."""
    from utils.binning import _arrondi

    coupures = {}
    for v in variables:
        if not df.schema[v].is_numeric():
            continue
        x = df[v].drop_nulls().cast(pl.Float64)
        for s in sorted({_arrondi(float(x.quantile(q)), chiffres) for q in quantiles}):
            if x.min() < s < x.max():
                coupures[f"{v} > {s:g}"] = pl.col(v) > s
    return coupures


def coupures_arbre_residus(df: pl.DataFrame, pd_ref: np.ndarray, variables: list[str], target: str,
                           profondeur: int = 2, part_min_feuille: float = 0.03, chiffres: int = 2) -> dict[str, pl.Expr]:
    """Coupures candidates tirées d'un arbre de régression ajusté sur les résidus (défaut observé − PD du modèle
    unique) : ses coupures désignent les zones où le modèle unique se trompe le plus, donc les interactions qu'il
    ne capte pas. Chaque coupure de l'arbre est proposée comme coupure globale « variable > seuil »."""
    from sklearn.tree import DecisionTreeRegressor
    from utils.binning import _arrondi

    num = [v for v in variables if df.schema[v].is_numeric()]
    X = df.select([pl.col(v).cast(pl.Float64) for v in num]).to_numpy()
    r = df[target].to_numpy() - pd_ref
    arbre = DecisionTreeRegressor(max_depth=profondeur, min_samples_leaf=int(part_min_feuille * len(r)), random_state=0)
    arbre.fit(X, r)
    t, coupures = arbre.tree_, {}
    for noeud in range(t.node_count):
        if t.children_left[noeud] != t.children_right[noeud]:          # nœud interne
            v, s = num[t.feature[noeud]], _arrondi(float(t.threshold[noeud]), chiffres)
            coupures[f"{v} > {s:g} (arbre)"] = pl.col(v) > s
    return coupures


def cribler_coupures(fit: pl.DataFrame, valid: pl.DataFrame, candidats: dict[str, pl.Expr],
                     reference: tuple[list[str], dict[str, dict]], target: str, defauts_min: int = 200) -> pl.DataFrame:
    """Criblage rapide des coupures : les variables du modèle unique sont conservées, seuls les coefficients
    diffèrent entre les deux sous-populations (test de Chow : rapport de vraisemblance entre deux modèles et le
    modèle unique, emboîtés). Renvoie défauts, Gini de validation global, AIC et p-value du test."""
    from scipy.stats import chi2
    from sklearn.metrics import roc_auc_score

    y_val = valid[target].to_numpy()
    p_ref, res_ref, k_ref = predire_sous_population(fit, valid, *reference, target)
    gini_ref = 2 * roc_auc_score(y_val, p_ref) - 1
    lignes = []
    for nom, expr in candidats.items():
        m_f = fit.select(expr.fill_null(False)).to_series().to_numpy()
        m_v = valid.select(expr.fill_null(False)).to_series().to_numpy()
        d_a, d_b = int(fit.filter(m_f)[target].sum()), int(fit.filter(~m_f)[target].sum())
        ligne = {"coupure": nom, "part_a": float(m_f.mean()), "defauts_a": d_a, "defauts_b": d_b}
        if min(d_a, d_b) < defauts_min:
            continue
        try:
            p_a, res_a, k_a = predire_sous_population(fit.filter(m_f), valid.filter(m_v), *reference, target)
            p_b, res_b, k_b = predire_sous_population(fit.filter(~m_f), valid.filter(~m_v), *reference, target)
        except Exception:
            continue
        p = np.empty(valid.height); p[m_v], p[~m_v] = p_a, p_b
        lr = 2 * (res_a.llf + res_b.llf - res_ref.llf)
        lignes.append(ligne | {"gini_valid": 2 * roc_auc_score(y_val, p) - 1, "gain_gini": 2 * roc_auc_score(y_val, p) - 1 - gini_ref,
                               "aic": float(res_a.aic + res_b.aic), "delta_aic": float(res_a.aic + res_b.aic - res_ref.aic),
                               "p_chow": float(chi2.sf(lr, max(k_a + k_b - k_ref, 1)))})
    return pl.DataFrame(lignes).sort("delta_aic")


# ---------------------------------------------------------------------------
# Autres modèles concurrents (5.2) : LightGBM et CatBoost
# ---------------------------------------------------------------------------

def entrainer_lgbm(X_fit: np.ndarray, y_fit, X_valid: np.ndarray, y_valid, seed: int = 0, **params):
    """LightGBM avec arrêt anticipé sur la validation (AUC). Croissance par feuille, limitée par un nombre
    minimal d'observations par feuille élevé (peu de défauts)."""
    import lightgbm as lgb

    reglages = dict(n_estimators=3000, learning_rate=0.02, num_leaves=31, min_child_samples=200, subsample=0.8,
                    subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=-1,
                    verbose=-1) | params
    modele = lgb.LGBMClassifier(**reglages)
    modele.fit(X_fit, np.asarray(y_fit), eval_set=[(X_valid, np.asarray(y_valid))], eval_metric="auc",
               callbacks=[lgb.early_stopping(100, verbose=False)])
    return modele


def matrice_catboost(df: pl.DataFrame, variables: list[str]) -> tuple[np.ndarray, list[int]]:
    """Matrice pour CatBoost : variables numériques en valeurs brutes (manquant = NaN), variables qualitatives
    gardées comme catégories (manquant = 'missing'), encodées par CatBoost lui-même (statistiques ordonnées
    sur la cible, sans fuite). Renvoie la matrice (objet) et les indices des colonnes qualitatives."""
    cols, cat_idx = [], []
    for j, v in enumerate(variables):
        if df.schema[v].is_numeric():
            cols.append(df[v].cast(pl.Float64).fill_null(float("nan")).to_numpy())
        else:
            cols.append(df[v].cast(pl.String).fill_null("missing").to_numpy())
            cat_idx.append(j)
    return np.column_stack(cols).astype(object), cat_idx


def entrainer_catboost(X_fit: np.ndarray, y_fit, X_valid: np.ndarray, y_valid, cat_features: list[int],
                       seed: int = 0, **params):
    """CatBoost (arbres symétriques, traitement natif des variables qualitatives) avec arrêt anticipé sur la
    validation (AUC)."""
    from catboost import CatBoostClassifier, Pool

    reglages = dict(iterations=3000, learning_rate=0.03, depth=6, l2_leaf_reg=3.0, eval_metric="AUC",
                    od_type="Iter", od_wait=100, random_seed=seed, verbose=False, thread_count=-1) | params
    modele = CatBoostClassifier(**reglages)
    modele.fit(Pool(X_fit, np.asarray(y_fit), cat_features=cat_features),
               eval_set=Pool(X_valid, np.asarray(y_valid), cat_features=cat_features), use_best_model=True)
    return modele


# ---------------------------------------------------------------------------
# Dépendance : effet d'une variable dans XGBoost comparé à la grille (10.1)
# ---------------------------------------------------------------------------

def valeurs_shap(modele, X: np.ndarray) -> np.ndarray:
    """Valeurs SHAP de XGBoost par observation et par variable (échelle du log-odds), sans la constante."""
    import xgboost as xgb

    return modele.get_booster().predict(xgb.DMatrix(X), pred_contribs=True,
                                        iteration_range=(0, modele.best_iteration + 1))[:, :-1]


def graphique_dependance(df: pl.DataFrame, var: str, shap_var: np.ndarray, regle: dict | None = None,
                         coef_classes: dict[str, float] | None = None, ax=None, n_tranches: int = 40,
                         quantile_max: float = 0.995):
    """SHAP dependence plot agrégé : la variable est découpée en n_tranches de même effectif ; pour chaque
    tranche, contribution SHAP moyenne de `var` au log-odds de XGBoost (ligne) et ses quartiles (bande).
    Aucune observation individuelle n'est tracée. Si la variable est dans la grille : bornes de son découpage
    (pointillés) et effet moyen de la grille par tranche, c'est-à-dire le coefficient de la classe, centré
    (en rouge), sur la même échelle du log-odds. Les sauts de la courbe bleue sont les seuils vus par XGBoost."""
    import matplotlib.pyplot as plt
    from utils.binning import appliquer_regle

    ax = ax or plt.gca()
    x = df[var].cast(pl.Float64).to_numpy()
    ok = ~np.isnan(x)
    haut = np.quantile(x[ok], quantile_max)
    garde = ok & (x <= haut)
    d = pl.DataFrame({"x": x[garde], "s": shap_var[garde]})
    if coef_classes is not None and regle is not None:
        c = appliquer_regle(df, var, regle)["classe"].replace_strict(coef_classes, default=0.0,
                                                                     return_dtype=pl.Float64).to_numpy()
        d = d.with_columns(c=pl.Series(c[garde] - c[ok].mean()))
    d = d.with_columns(tranche=pl.col("x").rank("ordinal").mul(n_tranches).floordiv(pl.len() + 1))
    aggs = [pl.col("x").median().alias("x"), pl.col("s").mean().alias("moyenne"),
            pl.col("s").quantile(0.25).alias("q1"), pl.col("s").quantile(0.75).alias("q3")]
    if "c" in d.columns:
        aggs.append(pl.col("c").mean().alias("grille"))
    t = d.group_by("tranche").agg(aggs).sort("x")
    ax.fill_between(t["x"], t["q1"], t["q3"], alpha=0.25, label="XGBoost : quartiles")
    ax.plot(t["x"], t["moyenne"], marker=".", label="XGBoost : effet moyen (SHAP)")
    if "grille" in t.columns:
        ax.plot(t["x"], t["grille"], color="red", linewidth=2, label="grille (coefficient centré)")
    if regle is not None and regle["type"] == "num":
        for b in regle["bornes"]:
            if np.nanmin(x) < b <= haut:
                ax.axvline(b, color="grey", linestyle="--", linewidth=1)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set(title=var, xlabel=f"{var} (médiane de chaque tranche)", ylabel="effet sur le log-odds")
    return ax


# ---------------------------------------------------------------------------
# Perte d'information par simplification et courbe de parcimonie (5.4, 7.6)
# ---------------------------------------------------------------------------

def _pertes_cascade(t: pl.DataFrame) -> pl.DataFrame:
    """Pertes incrémentales (vs étape précédente) et cumulées (vs étape 0), en points."""
    g0, pr0, prn0 = t["gini"][0], t["auc_pr"][0], t["auc_pr_norm"][0]
    return t.with_columns(
        delta_gini_pts=100.0 * (pl.col("gini") - pl.col("gini").shift(1)),
        perte_cum_gini_pts=100.0 * (pl.col("gini") - g0),
        delta_auc_pr_pts=100.0 * (pl.col("auc_pr") - pl.col("auc_pr").shift(1)),
        perte_cum_auc_pr_pts=100.0 * (pl.col("auc_pr") - pr0),
        delta_auc_pr_norm_pts=100.0 * (pl.col("auc_pr_norm") - pl.col("auc_pr_norm").shift(1)),
        perte_cum_auc_pr_norm_pts=100.0 * (pl.col("auc_pr_norm") - prn0),
    )


def cascade_simplification(y, etapes: list[tuple[str, np.ndarray]]) -> pl.DataFrame:
    """Décompose la perte d'information le long d'une suite ordonnée de modèles / représentations
    du plus riche (étape 0) au plus simple (dernière étape).
    `etapes` : liste de couples (nom_etape, score_risque) où valeur élevée = risque élevé.
    Renvoie AUC-ROC, Gini, AUC-PR (brute et normalisée), KS, la perte incrémentale (vs étape précédente)
    et la perte cumulée (vs étape 0), en points."""
    lignes = []
    for i, (nom, s) in enumerate(etapes):
        m = metriques(y, s, nom)
        lignes.append({
            "etape": i, "modele": nom, "taux_defaut": m["taux_defaut"],
            "auc": m["auc"], "gini": m["gini"], "auc_pr": m["auc_pr"],
            "auc_pr_norm": m["auc_pr_norm"], "ks": m["ks"],
        })
    return _pertes_cascade(pl.DataFrame(lignes))


def prolonger_cascade(cascade: pl.DataFrame, y, nom: str, score) -> pl.DataFrame:
    """Ajoute une étape à une cascade déjà calculée (ex. la mise en CHR, construite après la grille)
    et recalcule les pertes incrémentales et cumulées."""
    cols = ["etape", "modele", "taux_defaut", "auc", "gini", "auc_pr", "auc_pr_norm", "ks"]
    m = metriques(y, score, nom)
    ligne = pl.DataFrame([{"etape": int(cascade["etape"].max()) + 1, "modele": nom} | {k: m[k] for k in cols[2:]}])
    return _pertes_cascade(pl.concat([cascade.select(cols), ligne], how="vertical_relaxed"))


def courbe_parcimonie(train: pl.DataFrame, test: pl.DataFrame, variables: list[str],
                      regles: dict[str, dict], target: str, id_col: str) -> pl.DataFrame:
    """Performance marginale de la régression logistique en ajoutant les variables une par une
    (de 1 à len(variables), dans l'ordre fourni). Mesure Gini, AUC-PR (brute et normalisée) et KS
    sur train et test à chaque taille de modèle."""
    lignes = []
    for k in range(1, len(variables) + 1):
        vs = variables[:k]
        f = logit_final(train, test, vs, regles, target, id_col)
        m_tr = metriques(train[target], predire(f["res"], f["X_train"]))
        m_te = metriques(test[target], predire(f["res"], f["X_test"]))
        lignes.append({
            "nb_variables": k, "variable_ajoutee": vs[-1], "nb_indicatrices": len(f["noms"]),
            "gini_train": m_tr["gini"], "gini_test": m_te["gini"],
            "auc_pr_test": m_te["auc_pr"], "auc_pr_norm_test": m_te["auc_pr_norm"],
            "ks_test": m_te["ks"],
        })
    t = pl.DataFrame(lignes)
    return t.with_columns(
        gain_gini_test_pts=100.0 * (pl.col("gini_test") - pl.col("gini_test").shift(1)),
        gain_auc_pr_test_pts=100.0 * (pl.col("auc_pr_test") - pl.col("auc_pr_test").shift(1)),
    )


# ===========================================================================
# Logit sur classes discrétisées, stepwise avec fusion, gradient boosting (méthode du segment SM)
# ===========================================================================

# ---------------------------------------------------------------------------
# 1.5 Découpage apprentissage / test
# ---------------------------------------------------------------------------

def decoupage_apprentissage_test(df: pl.DataFrame, id_col: str, target: str, part_test: float = 0.30,
                                 seed: int = 42, nom: str = "echantillon") -> pl.DataFrame:
    """Ajoute la colonne `nom` ("apprentissage" / "test"). Le tirage se fait par identifiant (cours 1.5.5) :
    toutes les observations d'un même dossier sont du même côté. Stratifié sur la cible du dossier
    (défaut au moins une fois), pour garder le même taux de défaut des deux côtés."""
    from sklearn.model_selection import train_test_split
    ids = df.group_by(id_col).agg(_y=pl.col(target).max()).sort(id_col)
    _, ids_test = train_test_split(ids[id_col].to_numpy(), test_size=part_test,
                                   stratify=ids["_y"].to_numpy(), random_state=seed)
    return df.with_columns(
        pl.when(pl.col(id_col).is_in(pl.Series(ids_test))).then(pl.lit("test"))
        .otherwise(pl.lit("apprentissage")).alias(nom)
    )


def bilan_echantillons(df: pl.DataFrame, target: str, nom: str = "echantillon") -> pl.DataFrame:
    return (df.group_by(nom).agg(n=pl.len(), n_defaut=pl.col(target).sum(), taux_defaut=pl.col(target).mean())
            .with_columns(part=pl.col("n") / pl.col("n").sum()).sort(nom))


# ---------------------------------------------------------------------------
# 5.3 Métriques d'ordonnancement
# ---------------------------------------------------------------------------

def auc_hanley_mcneil(auc: float, n0: int, n1: int) -> float:
    """Écart-type de l'AUC (Hanley & McNeil, 1982)."""
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n0 * n1)
    return float(np.sqrt(max(var, 0)))


def ks_stat(y, score) -> float:
    y, score = np.asarray(y), np.asarray(score)
    return float(stats.ks_2samp(score[y == 1], score[y == 0]).statistic)


def performance(y, score, nom: str = "") -> dict:
    """AUC, Gini (= 2 AUC − 1), IC95 % du Gini (Hanley & McNeil), KS, AUC PR (average precision) et ratio PR
    (= AUC PR / taux de défaut, l'AUC PR d'un score aléatoire valant le taux de défaut). `score` croît avec le risque."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    auc = float(roc_auc_score(y, score))
    se = auc_hanley_mcneil(auc, n0, n1)
    auc_pr = float(average_precision_score(y, score))
    return {"modele": nom, "n": len(y), "n_defaut": n1, "auc": auc, "gini": 2 * auc - 1,
            "gini_ic_bas": 2 * (auc - 1.96 * se) - 1, "gini_ic_haut": 2 * (auc + 1.96 * se) - 1,
            "ks": ks_stat(y, score), "auc_pr": auc_pr, "ratio_pr": auc_pr / (n1 / len(y))}


def _midrank(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x, method="average")


def test_delong(y, score_a, score_b) -> dict:
    """Test de DeLong (1988) de comparaison de deux AUC estimées sur les mêmes individus (cours 5.3.1.4)."""
    y = np.asarray(y)
    a, b = np.asarray(score_a), np.asarray(score_b)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v10, v01 = [], [], []
    for s in (a, b):
        r_all = _midrank(s)
        r_pos, r_neg = _midrank(s[pos]), _midrank(s[neg])
        auc = (r_all[pos].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v10.append((r_all[pos] - r_pos) / n)
        v01.append(1 - (r_all[neg] - r_neg) / m)
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    cov = s10 / m + s01 / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "ecart_gini": float(2 * (aucs[0] - aucs[1])),
            "z": float(z), "pvalue": float(2 * stats.norm.sf(abs(z)))}


def table_lift(y, score, n_classes: int = 10) -> pl.DataFrame:
    """Lift par décile de score, du plus risqué (décile 1) au moins risqué (cours 5.3.5)."""
    d = pl.DataFrame({"y": np.asarray(y), "s": np.asarray(score)}).sort("s", descending=True)
    d = d.with_columns(decile=(pl.int_range(pl.len()) * n_classes // pl.len() + 1))
    tau = d["y"].mean()
    return (d.group_by("decile").agg(n=pl.len(), n_defaut=pl.col("y").sum(), taux_defaut=pl.col("y").mean())
            .sort("decile")
            .with_columns(lift=pl.col("taux_defaut") / tau,
                          part_defauts_captes=pl.col("n_defaut").cum_sum() / pl.col("n_defaut").sum(),
                          lift_cumule=(pl.col("n_defaut").cum_sum() / pl.col("n").cum_sum()) / tau))


def plot_roc_cap(courbes: dict[str, tuple], titre: str = ""):
    """ROC et CAP de plusieurs scores : courbes = {nom: (y, score)}."""
    from sklearn.metrics import roc_curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for nom, (y, s) in courbes.items():
        y, s = np.asarray(y), np.asarray(s)
        fpr, tpr, _ = roc_curve(y, s)
        g = performance(y, s)["gini"]
        ax1.plot(fpr, tpr, label=f"{nom} (Gini {g:.1%})")
        ordre = np.argsort(-s)
        ax2.plot(np.arange(1, len(y) + 1) / len(y), np.cumsum(y[ordre]) / y.sum(), label=nom)
    tau = np.asarray(next(iter(courbes.values()))[0]).mean()
    ax1.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax2.plot([0, 1], [0, 1], "k--", lw=0.8, label="aléatoire")
    ax2.plot([0, tau, 1], [0, 1, 1], color="grey", lw=0.8, label="parfait")
    ax1.set(xlabel="Taux de faux positifs (bons)", ylabel="Taux de vrais positifs (défauts)", title="Courbe ROC")
    ax2.set(xlabel="Part de la population (du plus risqué au moins risqué)", ylabel="Part des défauts captés",
            title="Courbe CAP")
    for ax in (ax1, ax2):
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(titre)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5.1 Régression logistique sur dummies
# ---------------------------------------------------------------------------

def modalites_observees(df: pl.DataFrame, variables: list[str]) -> dict[str, list[int]]:
    """Classes autres que la référence (classe 1) observées pour chaque variable."""
    return {v: sorted(int(k) for k in df[v].drop_nulls().unique().to_list() if int(k) != 1) for v in variables}


def matrice_dummies(df: pl.DataFrame, variables: list[str], modalites: dict[str, list[int]]) -> pl.DataFrame:
    """Une indicatrice par classe non-référence (modalité 1 = référence, omise)."""
    cols = [(pl.col(v) == k).cast(pl.Float64).alias(f"{v}_{k}") for v in variables for k in modalites[v]]
    return df.select(cols) if cols else pl.DataFrame()


@dataclass
class ModeleLogit:
    variables: list[str]
    modalites: dict[str, list[int]]
    params: np.ndarray
    bse: np.ndarray
    pvalues: np.ndarray
    llf: float
    llnull: float
    n: int
    convergence: bool = True
    noms: list[str] = field(default_factory=list)

    def score_lineaire(self, df: pl.DataFrame) -> np.ndarray:
        X = matrice_dummies(df, self.variables, self.modalites)
        s = np.full(df.height, self.params[0])
        return s + (X.to_numpy() @ self.params[1:] if X.width else 0)

    def proba(self, df: pl.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(-self.score_lineaire(df)))

    @property
    def beta0(self) -> float:
        return float(self.params[0])

    def coefficients(self) -> pl.DataFrame:
        """Une ligne par modalité, référence comprise (β = 0) : β, écart-type, p-value de Wald, odds ratio et IC95 %."""
        rows, i = [], 1
        for v in self.variables:
            rows.append({"variable": v, "classe": 1, "beta": 0.0, "se": None, "pvalue": None})
            for k in self.modalites[v]:
                rows.append({"variable": v, "classe": k, "beta": float(self.params[i]), "se": float(self.bse[i]),
                             "pvalue": float(self.pvalues[i])})
                i += 1
        schema = {"variable": pl.String, "classe": pl.Int64, "beta": pl.Float64, "se": pl.Float64, "pvalue": pl.Float64}
        return pl.DataFrame(rows, schema=schema).with_columns(
            odds_ratio=pl.col("beta").exp(),
            or_ic_bas=(pl.col("beta") - 1.96 * pl.col("se")).exp(),
            or_ic_haut=(pl.col("beta") + 1.96 * pl.col("se")).exp(),
        )


def ajuster_logit_classes(df: pl.DataFrame, variables: list[str], target: str,
                  modalites: dict[str, list[int]] | None = None) -> ModeleLogit:
    """Régression logistique par maximum de vraisemblance sur les dummies des variables discrétisées."""
    import statsmodels.api as sm
    modalites = modalites or modalites_observees(df, variables)
    X = matrice_dummies(df, variables, modalites)
    Xn = np.column_stack([np.ones(df.height), X.to_numpy()]) if X.width else np.ones((df.height, 1))
    y = df[target].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = sm.Logit(y, Xn).fit(disp=0, maxiter=200)
            ok = bool(res.mle_retvals.get("converged", True)) and np.all(np.isfinite(res.bse))
        except Exception:
            res = sm.Logit(y, Xn).fit(disp=0, method="bfgs", maxiter=500)
            ok = False
    return ModeleLogit(variables=list(variables), modalites=modalites, params=np.asarray(res.params),
                       bse=np.asarray(res.bse), pvalues=np.asarray(res.pvalues), llf=float(res.llf),
                       llnull=float(res.llnull), n=df.height, convergence=ok, noms=["const", *X.columns])


def vif_variables(df: pl.DataFrame, variables: list[str]) -> dict[str, float]:
    """VIF de chaque variable, calculé sur le numéro de classe (ordinal) : multicolinéarité entre variables du modèle."""
    if len(variables) < 2:
        return {v: 1.0 for v in variables}
    X = df.select(pl.col(variables).cast(pl.Float64)).to_numpy()
    X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 0, X.std(axis=0), 1)
    R = np.corrcoef(X, rowvar=False)
    try:
        inv = np.linalg.inv(R)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(R)
    return {v: float(inv[i, i]) for i, v in enumerate(variables)}


def tests_modele(modele: ModeleLogit, df: pl.DataFrame, target: str, alpha: float = 0.05,
                 seuil_vif: float = 5, test_variables: bool = True) -> tuple[dict, pl.DataFrame, pl.DataFrame]:
    """Tests de validité du cours 5.1.
    - global : LR test du modèle contre le modèle nul ;
    - par variable : LR test de la variable (modèle sans elle), VIF, monotonie des β ;
    - par modalité : Wald (p < alpha), IC95 % de l'odds ratio excluant 1, signe positif (classe plus risquée
      que la référence).
    Renvoie (global, par variable, par modalité)."""
    p = len(modele.params) - 1
    lr = 2 * (modele.llf - modele.llnull)
    glob = {"lr": lr, "ddl": p, "pvalue": float(stats.chi2.sf(lr, p)) if p else None, "convergence": modele.convergence,
            "pseudo_r2": 1 - modele.llf / modele.llnull}
    coefs = modele.coefficients().with_columns(
        significatif=pl.when(pl.col("classe") == 1).then(None).otherwise(pl.col("pvalue") < alpha),
        ic_exclut_1=pl.when(pl.col("classe") == 1).then(None).otherwise(pl.col("or_ic_bas") > 1),
        signe_ok=pl.when(pl.col("classe") == 1).then(None).otherwise(pl.col("beta") > 0),
    )
    vif = vif_variables(df, modele.variables)
    rows = []
    for v in modele.variables:
        b = coefs.filter(pl.col("variable") == v).sort("classe")["beta"].to_numpy()
        lr_v, p_v = None, None
        if test_variables:
            autres = [w for w in modele.variables if w != v]
            m0 = ajuster_logit_classes(df, autres, target, {w: modele.modalites[w] for w in autres})
            lr_v = 2 * (modele.llf - m0.llf)
            p_v = float(stats.chi2.sf(lr_v, len(modele.modalites[v])))
        c = coefs.filter((pl.col("variable") == v) & (pl.col("classe") != 1))
        rows.append({"variable": v, "n_classes": len(b), "lr": lr_v, "pvalue_lr": p_v,
                     "monotone": bool(np.all(np.diff(b) > 0)), "vif": vif[v],
                     "modalites_significatives": bool(c["significatif"].all()),
                     "ic_exclut_1": bool(c["ic_exclut_1"].all()), "signes_ok": bool(c["signe_ok"].all())})
    par_var = pl.DataFrame(rows).with_columns(
        conforme=pl.col("monotone") & pl.col("modalites_significatives") & pl.col("ic_exclut_1")
        & pl.col("signes_ok") & (pl.col("vif") <= seuil_vif)
        & (pl.col("pvalue_lr").is_null() | (pl.col("pvalue_lr") < alpha))
    )
    return glob, par_var, coefs


# ---------------------------------------------------------------------------
# Fusions de classes (retour au chapitre 4)
# ---------------------------------------------------------------------------

def appliquer_fusions(df: pl.DataFrame, fusions: dict[str, dict[int, int]]) -> pl.DataFrame:
    """Renumérote les classes selon fusions = {variable: {ancienne classe: nouvelle classe}}."""
    return df.with_columns(
        pl.col(v).replace_strict({int(a): int(b) for a, b in m.items()}, default=pl.col(v)).cast(pl.Int32).alias(v)
        for v, m in fusions.items() if m
    )


def _fusion_avec_precedente(classes: list[int], k: int) -> dict[int, int]:
    """Fusionne la classe k avec la classe k−1, puis renumérote 1..N."""
    cible = {c: (c if c != k else k - 1) for c in classes}
    nouvelles = sorted(set(cible.values()))
    rang = {c: i + 1 for i, c in enumerate(nouvelles)}
    return {c: rang[cible[c]] for c in classes}


def _composer(m1: dict[int, int], m2: dict[int, int]) -> dict[int, int]:
    return {a: m2.get(b, b) for a, b in m1.items()}


def _classe_a_fusionner(coefs_v: pl.DataFrame, alpha: float) -> int | None:
    """Première classe non conforme d'une variable (rupture de monotonie, signe, non-significativité)."""
    c = coefs_v.sort("classe")
    b, p, lo = c["beta"].to_list(), c["pvalue"].to_list(), c["or_ic_bas"].to_list()
    for i in range(1, len(b)):
        if b[i] <= b[i - 1] or b[i] <= 0:
            return c["classe"][i]
    for i in range(1, len(b)):
        if p[i] is None or p[i] >= alpha or lo[i] is None or lo[i] <= 1:
            return c["classe"][i]
    return None


# ---------------------------------------------------------------------------
# 5.5 Stepwise par ordre de liaison
# ---------------------------------------------------------------------------

@dataclass
class ResultatStepwise:
    variables: list[str]
    fusions: dict[str, dict[int, int]]
    journal: pl.DataFrame
    modele: ModeleLogit


def stepwise_liaison_fusion(df_app: pl.DataFrame, candidates: list[str], target: str, df_test: pl.DataFrame | None = None,
                     alpha: float = 0.05, gain_min: float = 0.005, seuil_vif: float = 5, fusion: bool = True,
                     max_variables: int | None = None, fusions_initiales: dict[str, dict[int, int]] | None = None,
                     fusion_retenues: bool = False) -> ResultatStepwise:
    """Construction pas à pas du cours 5.5.
    Les candidates, déjà ordonnées par IV décroissant, sont ajoutées une à une (toutes leurs modalités à la fois).
    Après chaque ajout, tous les tests de 5.1 sont vérifiés sur le modèle complet :
    - si seule la nouvelle variable est non conforme (modalité non significative, IC de l'OR contenant 1,
      rupture de monotonie, signe), sa classe fautive est fusionnée avec la classe précédente (retour au ch. 4)
      et le modèle est réestimé, jusqu'à conformité ou jusqu'à une seule classe (variable écartée) ;
    - si l'ajout rend non conforme une variable déjà retenue, ou dépasse le seuil de VIF, la variable est écartée ;
    - la variable n'est retenue que si son LR test est significatif et si elle apporte un gain de Gini
      d'apprentissage d'au moins gain_min.
    Le Gini de test est suivi à chaque étape pour information (il ne sert pas à la sélection).

    Options :
    - fusions_initiales = {variable: {classe: nouvelle classe}} : regroupements décidés avant le stepwise
      (ex. deux classes aux β quasi identiques), appliqués à l'apprentissage et au test ;
    - fusion_retenues = True : si l'ajout rend non conforme une variable déjà retenue, la classe fautive de
      celle-ci est fusionnée avec sa voisine (au lieu d'écarter la candidate), tant qu'il lui reste 2 classes."""
    retenues: list[str] = []
    fusions: dict[str, dict[int, int]] = {}
    if fusions_initiales:
        fusions = {v: {int(a): int(b) for a, b in m.items()} for v, m in fusions_initiales.items()}
        df_app = appliquer_fusions(df_app, fusions)
    journal = []
    courant = ajuster_logit_classes(df_app, [], target)
    gini_prec = 0.0
    y_app = df_app[target].to_numpy()
    for etape, v in enumerate(candidates, start=1):
        if max_variables and len(retenues) >= max_variables:
            break
        classes = sorted(int(k) for k in df_app[v].drop_nulls().unique().to_list())
        mapping = {c: c for c in classes}
        d = df_app
        motif, n_fusions, m = None, 0, None
        fus_ret: dict[str, dict[int, int]] = {}   # fusions provisoires des variables déjà retenues (numérotation courante)
        while True:
            if len(set(mapping.values())) < 2:
                motif = "une seule classe après fusions"
                break
            d = appliquer_fusions(df_app, {**fus_ret, v: mapping})
            m = ajuster_logit_classes(d, retenues + [v], target)
            if not m.convergence:
                motif = "non convergence (quasi-séparation)"
                break
            _, par_var, coefs = tests_modele(m, d, target, alpha, seuil_vif, test_variables=False)
            pb_autres = par_var.filter((pl.col("variable") != v) & ~(
                pl.col("monotone") & pl.col("modalites_significatives") & pl.col("ic_exclut_1") & pl.col("signes_ok")))
            if pb_autres.height:
                u = pb_autres["variable"][0]
                ku = _classe_a_fusionner(coefs.filter(pl.col("variable") == u), alpha)
                classes_u = sorted(int(c) for c in d[u].drop_nulls().unique().to_list())
                if fusion_retenues and ku is not None and len(classes_u) > 2:
                    base_u = fus_ret.get(u, {c: c for c in sorted(int(c) for c in df_app[u].drop_nulls().unique().to_list())})
                    fus_ret[u] = _composer(base_u, _fusion_avec_precedente(classes_u, ku))
                    n_fusions += 1
                    continue
                motif = f"rend non conforme {', '.join(pb_autres['variable'])}"
                break
            k = _classe_a_fusionner(coefs.filter(pl.col("variable") == v), alpha)
            if k is None:
                break
            if not fusion:
                motif = "modalité non conforme (fusion désactivée)"
                break
            mapping = _composer(mapping, _fusion_avec_precedente(sorted(set(mapping.values())), k))
            n_fusions += 1
        gini_app = gini_test = p_lr = vif_max = None
        if motif is None:
            p_lr = float(stats.chi2.sf(2 * (m.llf - courant.llf), len(m.modalites[v])))
            vif_max = max(vif_variables(d, retenues + [v]).values())
            gini_app = performance(y_app, m.score_lineaire(d))["gini"]
            if p_lr >= alpha:
                motif = f"LR test non significatif (p = {p_lr:.3f})"
            elif vif_max > seuil_vif:
                motif = f"multicolinéarité (VIF max = {vif_max:.1f})"
            elif gini_app - gini_prec < gain_min:
                motif = f"gain de Gini insuffisant (+{gini_app - gini_prec:.2%})"
        # fusions complètes (depuis les classes d'origine) si la candidate est retenue
        fus_new = dict(fusions)
        for u, mu in fus_ret.items():
            fus_new[u] = _composer(fusions.get(u, {c: c for c in mu}), mu)
        fus_new[v] = _composer(fusions[v], mapping) if v in fusions else mapping
        if df_test is not None and m is not None and motif is None:
            dt = appliquer_fusions(df_test, fus_new)
            gini_test = performance(dt[target].to_numpy(), m.score_lineaire(dt))["gini"]
        retenue = motif is None
        journal.append({"etape": etape, "variable": v, "statut": "retenue" if retenue else "écartée",
                        "motif": motif or "", "n_classes_initial": len(classes),
                        "n_classes_final": len(set(mapping.values())), "n_fusions": n_fusions,
                        "pvalue_lr": p_lr, "vif_max": vif_max, "gini_app": gini_app,
                        "gain_gini": None if gini_app is None else gini_app - gini_prec, "gini_test": gini_test})
        if retenue:
            retenues.append(v)
            fusions = {u: mu for u, mu in fus_new.items() if any(a != b for a, b in mu.items())}
            df_app = d
            courant, gini_prec = m, gini_app
    schema = {"etape": pl.Int64, "variable": pl.String, "statut": pl.String, "motif": pl.String,
              "n_classes_initial": pl.Int64, "n_classes_final": pl.Int64, "n_fusions": pl.Int64,
              "pvalue_lr": pl.Float64, "vif_max": pl.Float64, "gini_app": pl.Float64, "gain_gini": pl.Float64,
              "gini_test": pl.Float64}
    return ResultatStepwise(retenues, fusions, pl.DataFrame(journal, schema=schema), courant)


def plot_journal(journal: pl.DataFrame):
    """Gini d'apprentissage et de test au fil des variables retenues (courbe de gain marginal, 5.5)."""
    j = journal.filter(pl.col("statut") == "retenue")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(1, j.height + 1)
    ax.plot(x, j["gini_app"], marker="o", label="apprentissage")
    if j["gini_test"].null_count() < j.height:
        ax.plot(x, j["gini_test"], marker="s", label="test")
    ax.set_xticks(x, j["variable"].to_list(), rotation=45, ha="right", fontsize=8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set(ylabel="Gini", title="Gini du modèle au fil des ajouts de variables")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_coefficients(coefs: pl.DataFrame, n_cols: int = 3):
    """Odds ratios et IC95 % par classe : la monotonie doit se lire directement (5.1)."""
    variables = coefs["variable"].unique(maintain_order=True).to_list()
    n_rows = int(np.ceil(len(variables) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 3.2 * n_rows), squeeze=False)
    for ax, v in zip(axes.flat, variables):
        c = coefs.filter(pl.col("variable") == v).sort("classe")
        x, orr = c["classe"].to_numpy(), c["odds_ratio"].to_numpy()
        lo = c["or_ic_bas"].fill_null(1).to_numpy()
        hi = c["or_ic_haut"].fill_null(1).to_numpy()
        ax.errorbar(x, orr, yerr=[orr - lo, hi - orr], fmt="o-", capsize=3)
        ax.axhline(1, color="grey", ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_title(v, fontsize=9)
        ax.set_xlabel("classe")
    for ax in list(axes.flat)[len(variables):]:
        ax.axis("off")
    fig.suptitle("Odds ratios par classe (référence = classe 1) et IC95 %")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5.2 Modèle concurrent : gradient boosting
# ---------------------------------------------------------------------------

def _encoder(df: pl.DataFrame, variables: list[str], codes: dict | None = None):
    """Variables numériques telles quelles (manquants = NaN, gérés nativement) ; qualitatives codées en entiers
    selon les modalités vues en apprentissage (modalité nouvelle = NaN)."""
    codes = codes if codes is not None else {
        v: {m: i for i, m in enumerate(df[v].cast(pl.String).drop_nulls().unique().sort().to_list())}
        for v in variables if not df.schema[v].is_numeric()}
    cols = [pl.col(v).cast(pl.String).replace_strict(codes[v], default=None, return_dtype=pl.Float64).alias(v)
            if v in codes else pl.col(v).cast(pl.Float64).alias(v) for v in variables]
    return df.select(cols).to_numpy(), codes


def gradient_boosting(df_app: pl.DataFrame, variables: list[str], target: str, seed: int = 42, **params):
    """Gradient boosting (HistGradientBoostingClassifier) sur les variables brutes préparées (5.2).
    Régularisation par défaut adaptée à un faible nombre de défauts : arbres peu profonds, feuilles d'au moins
    200 dossiers, arrêt précoce sur un échantillon de validation interne."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, codes = _encoder(df_app, variables)
    categ = [v in codes for v in variables]
    defaut = dict(learning_rate=0.05, max_iter=500, max_depth=3, min_samples_leaf=200, l2_regularization=1.0,
                  early_stopping=True, validation_fraction=0.2, n_iter_no_change=30, scoring="roc_auc",
                  random_state=seed)
    gb = HistGradientBoostingClassifier(categorical_features=categ if any(categ) else None, **(defaut | params))
    gb.fit(X, df_app[target].to_numpy())
    gb.codes_, gb.variables_ = codes, list(variables)
    return gb


def predire_gb(gb, df: pl.DataFrame) -> np.ndarray:
    X, _ = _encoder(df, gb.variables_, gb.codes_)
    return gb.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# 5.4 Régularisation : passe exploratoire
# ---------------------------------------------------------------------------

def lasso_exploratoire(df: pl.DataFrame, variables: list[str], target: str, n_c: int = 15, cv: int = 5,
                       seed: int = 42) -> tuple[pl.DataFrame, float]:
    """LASSO logistique sur les dummies (modalité 1 = référence), pénalité choisie par validation croisée sur l'AUC
    (cours 5.4). Outil de dégrossissage seulement : renvoie, par variable, le nombre de modalités au coefficient non
    nul (0 = variable écartée par la pénalisation) et la valeur de C retenue."""
    from sklearn.linear_model import LogisticRegressionCV
    modalites = modalites_observees(df, variables)
    X = matrice_dummies(df, variables, modalites)
    lasso = LogisticRegressionCV(Cs=n_c, cv=cv, penalty="l1", solver="liblinear", scoring="roc_auc",
                                 random_state=seed, max_iter=500)
    lasso.fit(X.to_numpy(), df[target].to_numpy())
    coef = dict(zip(X.columns, lasso.coef_[0]))
    rows = [{"variable": v, "n_modalites": len(modalites[v]),
             "n_non_nuls": sum(abs(coef[f"{v}_{k}"]) > 1e-8 for k in modalites[v])} for v in variables]
    return pl.DataFrame(rows).with_columns(retenue_lasso=pl.col("n_non_nuls") > 0), float(lasso.C_[0])


# ---------------------------------------------------------------------------
# 5.2 bis Diagnostic du modèle concurrent : d'où vient l'écart de Gini ?
# ---------------------------------------------------------------------------

def _plis(y, n_plis: int = 5, seed: int = 0):
    from sklearn.model_selection import StratifiedKFold
    y = np.asarray(y)
    return list(StratifiedKFold(n_plis, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def gini_cv_logit(df: pl.DataFrame, variables: list[str], target: str, n_plis: int = 5, seed: int = 0) -> float:
    """Gini de validation croisée (n_plis stratifiés) de la logistique sur les variables discrétisées : chaque dossier
    est noté par un modèle estimé sans lui. Plus stable qu'un seul échantillon de test quand les défauts sont rares."""
    from sklearn.metrics import roc_auc_score
    y = df[target].to_numpy()
    s = np.zeros(len(y))
    for tr, va in _plis(y, n_plis, seed):
        s[va] = ajuster_logit_classes(df[tr], variables, target).score_lineaire(df[va])
    return float(2 * roc_auc_score(y, s) - 1)


def gini_cv_gb(df: pl.DataFrame, variables: list[str], target: str, n_plis: int = 5, seed: int = 0, **params) -> float:
    """Gini de validation croisée du gradient boosting (mêmes plis que gini_cv_logit à seed égal)."""
    from sklearn.metrics import roc_auc_score
    y = df[target].to_numpy()
    p = np.zeros(len(y))
    for tr, va in _plis(y, n_plis, seed):
        p[va] = predire_gb(gradient_boosting(df[tr], variables, target, **params), df[va])
    return float(2 * roc_auc_score(y, p) - 1)


def importance_permutation_gb(gb, df: pl.DataFrame, target: str, n_repeats: int = 5, seed: int = 0) -> pl.DataFrame:
    """Importance par permutation (perte d'AUC quand la variable est mélangée) du gradient boosting."""
    from sklearn.inspection import permutation_importance
    X, _ = _encoder(df, gb.variables_, gb.codes_)
    pi = permutation_importance(gb, X, df[target].to_numpy(), scoring="roc_auc", n_repeats=n_repeats, random_state=seed)
    return pl.DataFrame({"variable": gb.variables_, "importance_auc": pi.importances_mean,
                         "ecart_type": pi.importances_std}).sort("importance_auc", descending=True)


def ajouts_un_a_un(df_app: pl.DataFrame, df_test: pl.DataFrame, variables: list[str], candidates: list[str], target: str,
                   n_plis: int = 5, seed: int = 0, alpha: float = 0.05, seuil_vif: float = 5) -> pl.DataFrame:
    """Ajoute chaque candidate, seule, au modèle `variables` : Gini de validation croisée (gain par rapport au modèle
    de départ), Gini de test pour information, et conformité de toutes les variables aux tests du cours 5.1."""
    from sklearn.metrics import roc_auc_score
    base = gini_cv_logit(df_app, variables, target, n_plis, seed)
    rows = []
    for v in candidates:
        m = ajuster_logit_classes(df_app, variables + [v], target)
        _, tv, _ = tests_modele(m, df_app, target, alpha=alpha, seuil_vif=seuil_vif)
        rows.append({"variable": v, "gini_cv": gini_cv_logit(df_app, variables + [v], target, n_plis, seed),
                     "gini_test": float(2 * roc_auc_score(df_test[target].to_numpy(), m.score_lineaire(df_test)) - 1),
                     "conforme": bool(tv["conforme"].all()),
                     "variables_non_conformes": ", ".join(tv.filter(~pl.col("conforme"))["variable"].to_list())})
    return (pl.DataFrame(rows).with_columns(gain_cv=pl.col("gini_cv") - base)
            .sort("gain_cv", descending=True))
