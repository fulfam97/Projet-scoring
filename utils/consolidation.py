"""
Application Out-of-Time (OOT) commune aux trois segments (SA, SB, SM) :
- préparation unique du périmètre OOT (mêmes exclusions, unification des joints et segmentation qu'au notebook 0) ;
- application de la chaîne figée de chaque segment (notebooks 2 à 4), sans rien réestimer ;
- chaque CHR porte son taux de défaut observé en apprentissage (`taux_chr`), qui la rattache à l'échelle maître
  commune (7.5) — le calibrage (ch. 8) n'est pas traité ;
- backtesting portefeuille (discrimination, perte liée à l'échelle maître, homogénéité inter-segments,
  discrimination résiduelle intra-grade).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from utils import binning, exploration, scorecard
from utils.echelle_maitre import affecter_grade, charger_echelle_segment, echelle_maitre
from utils.segmentation import construire_candidats

TRONQUES_JOINTS = {
    "RATIO_SOLDE_MOYEN_SUR_EPAR": "RATIO_SOLDE_MOYEN_SUR_EPARGNE",
    "RATIO_NBJDEB_NONAUTO_SUR_NBJ": "RATIO_NBJDEB_NONAUTO_SUR_NBJDEB",
}
MAX_SEUL_JOINTS = ("CODITDBDF_PAR", "CODITDBDF_PRO", "cod_axe_unite")

COLONNES_COMMUNES = [
    "gdt", "datdelhis", "ddefaut_ndb", "segment",
    "score", "pd_score", "chr", "taux_chr", "grade",
]


def _requis(chemin: Path) -> Path:
    if not chemin.exists():
        raise FileNotFoundError(f"{chemin} introuvable : exécuter d'abord les notebooks 2 à 4.")
    return chemin


def _taux_chr(segment: str, root: Path) -> dict[int, float]:
    """Taux de défaut observé en apprentissage de chaque CHR du segment (export de l'échelle maître, notebook 4)."""
    em = charger_echelle_segment(segment, root / "outputs/echelle_maitre")
    if em is None:
        raise FileNotFoundError(f"échelle maître du segment {segment} introuvable : exécuter d'abord le notebook 4.")
    return dict(zip(em["chr"].to_list(), em["taux_defaut"].to_list()))


def score_pdo_vers_pd(score, score_ref: float = 600, odds_ref: float = 50, pdo: float = 20) -> np.ndarray:
    """Convertit un score PDO (score élevé = risque faible) en probabilité de défaut."""
    factor = pdo / np.log(2)
    offset = score_ref - factor * np.log(odds_ref)
    return 1.0 / (1.0 + np.exp((np.asarray(score, dtype=float) - offset) / factor))


# ---------------------------------------------------------------------------
# Préparation unique de la base OOT (périmètre + dossiers joints + segments)
# ---------------------------------------------------------------------------

def charger_base_brute(source: str | Path, cache: str | Path | None = None,
                       date: str = "datdelhis") -> pl.DataFrame:
    """Charge une base brute (.parquet, .sas7bdat ou .sas7bdat.gz) avec cache parquet optionnel,
    convertit NaN -> null et normalise la colonne date au format pl.Date (comme au notebook 0)."""
    source = Path(source)
    if cache is not None and Path(cache).exists():
        df = pl.read_parquet(cache)
    elif source.suffix == ".parquet":
        df = pl.read_parquet(source)
    else:
        import pandas as pd

        df = pl.from_pandas(pd.read_sas(source, encoding="latin1"))
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(cache)

    df = exploration.nan_to_null(df)
    if date in df.columns and df.schema[date] != pl.Date:
        df = df.with_columns(
            pl.date(pl.col(date).cast(pl.Int32) // 100, pl.col(date).cast(pl.Int32) % 100, 1).alias(date)
        )
    return df


def charger_et_segmenter_oot(source: Path, cache: Path, target: str = "ddefaut_ndb",
                             date_col: str = "datdelhis", root: Path = Path(".")) -> tuple[pl.DataFrame, dict]:
    """Charge l'OOT brute une seule fois, applique le périmètre du notebook 0 (NBJ_ARR_SS < 90, âge >= 18 ans),
    unifie les dossiers joints comme au notebook 0 et affecte les 3 segments SA / SB / SM (D4)."""
    brute = charger_base_brute(source, cache=cache, date=date_col)
    age_cols = [c for c in ("AGE_PP_EN_MOIS", "AGE_PP_EN_MOIS_med") if c in brute.columns]
    age_ans = pl.coalesce(age_cols) / 12
    perim, suivi_perim = exploration.appliquer_filtres(brute, {
        "défaut à date (NBJ_ARR_SS >= 90)": pl.col("NBJ_ARR_SS") >= 90,
        "mineurs (< 18 ans)": age_ans < 18,
    }, target)
    perim, rapport_joints = exploration.unifier_joints(perim, TRONQUES_JOINTS, max_seul=MAX_SEUL_JOINTS)
    cand = construire_candidats(perim).with_columns(
        segment_lib=pl.when(pl.col("nb_tiers") > 1).then(pl.lit("SM_multi"))
        .when(pl.col("has_engagement") == 0).then(pl.lit("SA_mono_sans_eng"))
        .otherwise(pl.lit("SB_mono_avec_eng"))
    )

    repartition = (
        cand.group_by("segment_lib")
        .agg(n=pl.len(), n_defaut=pl.col(target).sum(), taux_defaut=pl.col(target).mean())
        .with_columns(part=pl.col("n") / pl.col("n").sum())
        .sort("segment_lib")
    )
    return cand, {"perimetre": suivi_perim, "joints": rapport_joints, "segments": repartition}


# ---------------------------------------------------------------------------
# Scoring de chaque segment (SA, SB, SM) -> format commun
# ---------------------------------------------------------------------------

def _standardiser(df: pl.DataFrame, segment: str, id_col: str, date_col: str, target: str,
                  extra: list[str] = ()) -> pl.DataFrame:
    """Format commun aux trois segments ; `extra` : colonnes supplémentaires conservées (classes cl__*)."""
    return df.select(
        pl.col(id_col).alias("gdt"),
        pl.col(date_col).cast(pl.Date).alias("datdelhis"),
        pl.col(target).cast(pl.Int64).alias("ddefaut_ndb"),
        pl.lit(segment).alias("segment"),
        pl.col("score").cast(pl.Float64),
        pl.col("pd_score").cast(pl.Float64),
        pl.col("chr").cast(pl.Int64),
        pl.col("taux_chr").cast(pl.Float64),
        pl.Series("grade", affecter_grade(df["taux_chr"].to_numpy())).cast(pl.Int64),
        *[pl.col(c) for c in extra],
    )


def scorer_segment_sa(oot_cand: pl.DataFrame, root: Path = Path("."),
                      id_col: str = "gdt", date_col: str = "datdelhis", target: str = "ddefaut_ndb",
                      classes: bool = False, classe_inconnue: str = "plus_risquee") -> pl.DataFrame:
    """Applique la chaîne figée du segment SA (Cheikna, notebooks 2 à 4) sur SA_mono_sans_eng : mêmes corrections
    et mêmes variables créées qu'en développement, arbres des croisements figés, règles de découpage, grille PDO
    (points arrondis), probabilité du modèle (`pd_score`) et règle des CHR.
    classes=True : garde aussi la classe de chaque variable du modèle (colonnes cl__<variable>)."""
    import joblib

    from utils import feature_engineering as fe

    sorties = root / "outputs/scorecard/SA_mono_sans_engagement"
    etat4 = json.loads(_requis(sorties / "etat_chapitre4.json").read_text(encoding="utf-8"))
    etat6 = json.loads(_requis(sorties / "etat_chapitre6.json").read_text(encoding="utf-8"))
    regles = binning.charger_regles(_requis(sorties / "regles_binning.json"))
    arbres = joblib.load(_requis(sorties / "arbres_interactions.joblib"))
    grille = pl.read_csv(_requis(sorties / "grille_score.csv"), schema_overrides={"variable": pl.String, "classe": pl.String})
    chr_sa = binning.charger_regles(_requis(sorties / "regle_chr_SA.json"))
    taux = _taux_chr("SA", root)

    # Mêmes colonnes et mêmes types que la base de développement du segment (notebook 0)
    oot = oot_cand.filter(pl.col("segment_lib") == "SA_mono_sans_eng")
    schema_dev = pl.read_parquet_schema(
        _requis(root / "data/segments/mono_sans_engagement/base_mono_sans_engagement.parquet"))
    oot = oot.with_columns([pl.lit(None).alias(c) for c in schema_dev if c not in oot.columns])
    oot = oot.select([pl.col(c).cast(t, strict=False) for c, t in schema_dev.items()])

    # Mêmes corrections qu'au notebook 2 (SA, partie 0)
    oot = exploration.nan_to_null(oot)
    oot = oot.with_columns([pl.when(pl.col(c).is_in(["NaN", "nan", ""])).then(None).otherwise(pl.col(c)).alias(c)
                            for c, t in oot.schema.items() if t == pl.String])
    oot = oot.with_columns([pl.col(c).cast(pl.Int64, strict=False).cast(pl.String)
                            for c in etat4["COLONNES_CATEGORIELLES_NUMERIQUES"] if c in oot.columns])
    oot = oot.with_columns(fe.en_date(oot, date_col).alias(etat4["DATE_OBS"]))

    # Variables créées (2.4) et croisements par arbres figés sur le train
    oot = fe.creer_variables(oot, etat4["DATE_OBS"], etat4["COLS_THIN_FILE"])
    for nom, paire in etat4["INTERACTIONS"].items():
        oot = fe.appliquer_interaction_arbre(oot, arbres[nom], list(paire), nom)

    # Grille PDO et probabilité du modèle. Classe jamais vue en développement (ex. manquant absent du train) :
    # classe la plus risquée de la variable, comme pour SM (classe_inconnue="plus_risquee", défaut) ;
    # classe_inconnue="reference" reproduit l'ancienne règle (classe de référence), pour comparaison.
    coefs = etat6["coefficients"]
    score = np.zeros(oot.height)
    logit = np.full(oot.height, coefs["const"])
    cl = {}
    for v in etat6["VARS_FINALES"]:
        classe = binning.appliquer_regle(oot, v, regles[v])["classe"]
        cl[f"cl__{v}"] = classe.cast(pl.String)
        g = grille.filter(pl.col("variable") == v)
        points = dict(zip(g["classe"].to_list(), g["points_pdo"].cast(pl.Float64).to_list()))
        reference = etat6["modalites"][v][0]
        betas = {k: float(coefs.get(f"{v} = {k}", 0.0)) for k in etat6["modalites"][v]}
        if classe_inconnue == "reference":
            defaut_points, defaut_beta = points[reference], 0.0
        else:
            defaut_points, defaut_beta = min(points.values()), max(betas.values())
        score += classe.replace_strict(points, default=defaut_points, return_dtype=pl.Float64).to_numpy()
        logit += classe.replace_strict(betas, default=defaut_beta, return_dtype=pl.Float64).to_numpy()

    classe_chr = binning.appliquer_regle(pl.DataFrame({"score": score}), "score", chr_sa["chr"])["classe"]
    num_chr = classe_chr.replace_strict(chr_sa["noms"], return_dtype=pl.String).str.extract(r"(\d+)").cast(pl.Int64)
    res = oot.with_columns(
        score=pl.Series(score), pd_score=pl.Series(1 / (1 + np.exp(-logit))), chr=num_chr, **cl,
    ).with_columns(taux_chr=pl.col("chr").replace_strict(taux, return_dtype=pl.Float64))
    return _standardiser(res, "SA", id_col, date_col, target, list(cl) if classes else [])


def scorer_segment_sb(oot_cand: pl.DataFrame, root: Path = Path("."),
                      id_col: str = "gdt", date_col: str = "datdelhis", target: str = "ddefaut_ndb",
                      classes: bool = False) -> pl.DataFrame:
    """Applique la chaîne figée du segment SB (Maxime, notebooks 2 à 4) sur SB_mono_avec_eng.
    classes=True : garde aussi la classe de chaque variable du modèle (colonnes cl__<variable>)."""
    oot_sb = oot_cand.filter(pl.col("segment_lib") == "SB_mono_avec_eng")

    if "CODACVPRO_modif" in oot_sb.columns:
        oot_sb = oot_sb.with_columns(pl.col("CODACVPRO_modif").cast(pl.Int64).cast(pl.String))
    valeurs_impossibles = {
        "AGE_PP_EN_MOIS": pl.col("AGE_PP_EN_MOIS") > 110 * 12,
        "ANCIENNETE_modif": pl.col("ANCIENNETE_modif") > pl.col("AGE_PP_EN_MOIS"),
        "PART_EPARGNE_DANS_AVOIRS": ~pl.col("PART_EPARGNE_DANS_AVOIRS").is_between(0, 1),
    }
    oot_sb = exploration.neutraliser_valeurs(
        oot_sb, {k: e for k, e in valeurs_impossibles.items() if k in oot_sb.columns}
    )
    if "anciennete_jour_sain_M0" in oot_sb.columns:
        oot_sb = oot_sb.with_columns(pl.col("anciennete_jour_sain_M0").clip(lower_bound=0))
    dfo_cols = [c for c in oot_sb.columns if c.startswith("Dfo_max") and c != "Dfo_max_Mm4_Mm36"]
    if dfo_cols:
        oot_sb = oot_sb.with_columns(Dfo_max_Mm4_Mm36=pl.max_horizontal(dfo_cols))
    oot_sb = exploration.variables_arrieres(oot_sb)
    oot_sb = exploration.taux_utilisation_decouvert(oot_sb)

    regles_modele = binning.charger_regles(_requis(root / "outputs/scorecard/regles_modele_SB.json"))
    grille = pl.read_excel(_requis(root / "outputs/scorecard/grille_SB.xlsx"), sheet_name="SB_Grille")
    regle_chr = binning.charger_regles(_requis(root / "outputs/chr/regle_chr_SB.json"))["chr"]
    chr_ref = pl.read_excel(_requis(root / "outputs/chr/chr_SB.xlsx"), sheet_name="SB_CHR_train")
    numeros_chr = dict(zip(chr_ref["intervalle_score"], chr_ref["chr"]))
    score = scorecard.appliquer_grille(oot_sb, grille, regles_modele)
    pd_score = pl.Series("pd_score", scorecard.score_vers_pd(score, 600, 50, 20))
    cl = {f"cl__{v}": binning.appliquer_regle(oot_sb, v, regles_modele[v])["classe"].cast(pl.String)
          for v in grille["variable"].unique(maintain_order=True)}
    res = oot_sb.with_columns(score=score, pd_score=pd_score, **cl)
    dec = binning.appliquer_regle(res, "score", regle_chr)
    res = res.with_columns(chr=dec["classe"].replace_strict(numeros_chr, return_dtype=pl.Int64))

    res = res.with_columns(taux_chr=pl.col("chr").replace_strict(_taux_chr("SB", root), return_dtype=pl.Float64))
    return _standardiser(res, "SB", id_col, date_col, target, list(cl) if classes else [])


def _harmoniser_modalites(df: pl.DataFrame, modalites_ref: dict[str, list[str]]) -> pl.DataFrame:
    """Recode les modalités qualitatives ne différant d'une modalité vue en apprentissage que par la casse
    ou des espaces en bordure (comme lors de la préparation de SM.2)."""
    exprs = []
    for v, ref in modalites_ref.items():
        if v not in df.columns:
            continue
        ref_str = [str(m) for m in ref]
        cle = {m.strip().lower(): m for m in ref_str}
        s = pl.col(v).cast(pl.String).fill_null("missing")
        e = s.str.strip_chars().str.to_lowercase().replace_strict(cle, default=None)
        exprs.append(pl.coalesce(pl.when(s.is_in(ref_str)).then(s), e, s).alias(v))
    return df.with_columns(exprs) if exprs else df


def scorer_segment_sm(oot_cand: pl.DataFrame, root: Path = Path("."), version: str = "_v2",
                      id_col: str = "gdt", date_col: str = "datdelhis", target: str = "ddefaut_ndb",
                      classes: bool = False) -> pl.DataFrame:
    """Applique la chaîne figée du segment SM comptes joints (Anis, notebooks 2 à 4) sur SM_multi : découpages
    (SM.4), fusions et grille PDO (SM.5, SM.6), bornes des CHR (SM.7).
    classes=True : garde aussi la classe de chaque variable du modèle (colonnes cl__<variable>)."""
    from utils.chr import affecter_chr

    oot_sm = oot_cand.filter(pl.col("segment_lib") == "SM_multi")
    decoupages = json.loads(_requis(root / "outputs/binning/decoupages_joint.json").read_text(encoding="utf-8"))
    g = json.loads(_requis(root / f"outputs/scorecard/grille_joint{version}.json").read_text(encoding="utf-8"))
    bornes = json.loads(_requis(root / f"outputs/chr/chr_joint{version}.json").read_text(encoding="utf-8"))["bornes_points"]
    taux = _taux_chr("SM", root)
    vars_m = g["variables"]
    quali = [v for v in vars_m if decoupages[v]["nature"] == "qualitative"]
    grille = pl.DataFrame(g["grille_pdo"])

    oot_sm = _harmoniser_modalites(oot_sm, {v: list(decoupages[v]["modalites"]) for v in quali})
    scored = scorecard.scorer_nouvelle_base(oot_sm, decoupages, g["fusions"], grille, quali, "score")
    chr_arr = affecter_chr(scored["score"], bornes)
    res = scored.with_columns(
        pd_score=pl.Series(score_pdo_vers_pd(scored["score"])),
        chr=pl.Series(chr_arr).cast(pl.Int64),
        **{f"cl__{v}": pl.col(v).cast(pl.String) for v in vars_m},
    ).with_columns(taux_chr=pl.col("chr").replace_strict(taux, return_dtype=pl.Float64))
    return _standardiser(res, "SM", id_col, date_col, target, [f"cl__{v}" for v in vars_m] if classes else [])


# ---------------------------------------------------------------------------
# Métriques portefeuille, échelle maître, homogénéité inter-segments
# ---------------------------------------------------------------------------

def _wilson(d, n, z: float = 1.96):
    n_safe = np.maximum(n, 1)
    p = d / n_safe
    c = (p + z ** 2 / (2 * n_safe)) / (1 + z ** 2 / n_safe)
    h = z * np.sqrt(p * (1 - p) / n_safe + z ** 2 / (4 * n_safe ** 2)) / (1 + z ** 2 / n_safe)
    return np.maximum(c - h, 0.0), np.minimum(c + h, 1.0)


def _metriques_score(y, s) -> dict:
    y, s = np.asarray(y, dtype=int), np.asarray(s, dtype=float)
    pi = float(y.mean())
    fpr, tpr, _ = roc_curve(y, s)
    auc = float(roc_auc_score(y, s))
    ap = float(average_precision_score(y, s))
    apn = (ap - pi) / (1 - pi) if pi < 1 else float("nan")
    return {
        "n": int(y.size), "n_defaut": int(y.sum()), "taux_defaut": pi,
        "auc": auc, "gini": 2 * auc - 1, "auc_pr": ap, "auc_pr_norm": apn,
        "lift_pr": ap / pi if pi > 0 else float("nan"),
        "ks": float(np.max(tpr - fpr)),
    }


def synthese_discrimination_portefeuille(df: pl.DataFrame, target: str = "ddefaut_ndb") -> pl.DataFrame:
    """Discrimination OOT par segment (SA, SB, SM) et sur le portefeuille consolidé, pour 3 niveaux :
    - `pd_score` (score continu) ;
    - `taux_chr` (CHR : taux de défaut de la classe en apprentissage) ;
    - `grade` (échelle maître unifiée)."""
    lignes = []
    groupes = [(s, df.filter(pl.col("segment") == s)) for s in sorted(df["segment"].unique().to_list())]
    groupes.append(("PORTEFEUILLE", df))
    for nom_seg, sub in groupes:
        y = sub[target].to_numpy()
        for niveau, col in (("1. Score continu (pd_score)", "pd_score"),
                            ("2. CHR (taux_chr)", "taux_chr"),
                            ("3. Échelle maître (grade)", "grade")):
            m = _metriques_score(y, sub[col].to_numpy())
            lignes.append({"segment": nom_seg, "niveau": niveau, **m})
    return pl.DataFrame(lignes)


def cascade_echelle_maitre(df: pl.DataFrame, target: str = "ddefaut_ndb") -> pl.DataFrame:
    """Perte d'information du portefeuille consolidé entre score continu, CHR et échelle maître."""
    y = df[target].to_numpy()
    etapes = [
        ("0. Score continu (pd_score)", df["pd_score"].to_numpy()),
        ("1. CHR (taux_chr)", df["taux_chr"].to_numpy()),
        ("2. Échelle maître (grade)", df["grade"].to_numpy()),
    ]
    lignes = [{"etape": i, "modele": nom, **_metriques_score(y, s)} for i, (nom, s) in enumerate(etapes)]
    t = pl.DataFrame(lignes)
    g0, pr0, prn0 = t["gini"][0], t["auc_pr"][0], t["auc_pr_norm"][0]
    return t.with_columns(
        delta_gini_pts=100.0 * (pl.col("gini") - pl.col("gini").shift(1)),
        perte_cum_gini_pts=100.0 * (pl.col("gini") - g0),
        delta_auc_pr_pts=100.0 * (pl.col("auc_pr") - pl.col("auc_pr").shift(1)),
        perte_cum_auc_pr_pts=100.0 * (pl.col("auc_pr") - pr0),
        delta_auc_pr_norm_pts=100.0 * (pl.col("auc_pr_norm") - pl.col("auc_pr_norm").shift(1)),
        perte_cum_auc_pr_norm_pts=100.0 * (pl.col("auc_pr_norm") - prn0),
    )


def table_echelle_maitre_oot(df: pl.DataFrame, target: str = "ddefaut_ndb") -> pl.DataFrame:
    """Taux de défaut observés par grade de l'échelle maître unifiée sur l'OOT (grades 1..11)."""
    em = echelle_maitre()
    agg = (
        df.group_by("grade")
        .agg(
            n=pl.len(), n_defaut=pl.col(target).sum(), taux_observe=pl.col(target).mean(),
            taux_chr_moy=pl.col("taux_chr").mean(),
            n_SA=(pl.col("segment") == "SA").sum(),
            n_SB=(pl.col("segment") == "SB").sum(),
            n_SM=(pl.col("segment") == "SM").sum(),
        )
        .sort("grade")
    )
    t = em.join(agg, on="grade", how="inner")
    n, d = t["n"].to_numpy(), t["n_defaut"].to_numpy()
    bas, haut = _wilson(d, n)
    return t.with_columns(
        part_population=pl.col("n") / pl.col("n").sum(),
        ic_bas=pl.Series(bas), ic_haut=pl.Series(haut),
    ).select(
        "grade", "pd_min", "pd_max", "n", "part_population", "n_SA", "n_SB", "n_SM",
        "n_defaut", "taux_observe", "ic_bas", "ic_haut", "taux_chr_moy",
    )


def heterogeneite_grades(table_em: pl.DataFrame) -> pl.DataFrame:
    """Séparation entre grades adjacents de l'échelle maître (rapport de taux, h de Cohen, recouvrement IC, z-test)."""
    lignes = []
    rows = list(table_em.iter_rows(named=True))
    for a, b in zip(rows, rows[1:]):
        p1, p2 = a["taux_observe"], b["taux_observe"]
        pp = (a["n_defaut"] + b["n_defaut"]) / (a["n"] + b["n"])
        denom = np.sqrt(pp * (1 - pp) * (1 / a["n"] + 1 / b["n"])) if 0 < pp < 1 else np.nan
        z = (p2 - p1) / denom if denom and np.isfinite(denom) else np.nan
        lignes.append({
            "paire": f"G{a['grade']} → G{b['grade']}", "taux_1": p1, "taux_2": p2,
            "rapport": p2 / p1 if p1 > 0 else np.inf,
            "h_cohen": float(2 * np.arcsin(np.sqrt(p2)) - 2 * np.arcsin(np.sqrt(p1))),
            "ic_se_recouvrent": bool(a["ic_haut"] >= b["ic_bas"]),
            "p_value": float(stats.norm.sf(z)) if np.isfinite(z) else np.nan,
        })
    return pl.DataFrame(lignes)


def discrimination_intra_grade(df: pl.DataFrame, target: str = "ddefaut_ndb",
                               score_col: str = "pd_score") -> pl.DataFrame:
    """Discrimination résiduelle (AUC-ROC, Gini, AUC-PR brute & normalisée) de `score_col` au sein de chaque grade."""
    y_all = df[target].to_numpy().astype(int)
    s_all = df[score_col].to_numpy().astype(float)
    g_all = df["grade"].to_numpy()
    lignes = []
    for g in sorted(np.unique(g_all)):
        m = g_all == g
        yg, sg = y_all[m], s_all[m]
        n, nd = int(yg.size), int(yg.sum())
        pi = float(yg.mean()) if n else float("nan")
        if 0 < nd < n:
            auc = float(roc_auc_score(yg, sg))
            ap = float(average_precision_score(yg, sg))
            apn = (ap - pi) / (1 - pi) if pi < 1 else float("nan")
            gini = 2 * auc - 1
        else:
            auc = gini = ap = apn = float("nan")
        lignes.append({
            "grade": int(g), "n": n, "n_defaut": nd, "taux_defaut": pi,
            "auc_roc": auc, "gini": gini, "auc_pr": ap, "auc_pr_norm": apn,
        })
    return pl.DataFrame(lignes)


def homogeneite_inter_segments(df: pl.DataFrame, target: str = "ddefaut_ndb",
                               n_min: int = 30) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Vérifie à grade égal de l'échelle maître que les segments SA, SB et SM ont des taux de défaut
    comparables (homogénéité inter-segments, 7.5) : tableau croisé + test du Chi² et h de Cohen max."""
    detail = (
        df.group_by("grade", "segment")
        .agg(n=pl.len(), n_defaut=pl.col(target).sum(), taux_defaut=pl.col(target).mean(),
             taux_chr_moy=pl.col("taux_chr").mean())
        .sort("grade", "segment")
    )
    lignes = []
    for g in sorted(df["grade"].unique().to_list()):
        sub = detail.filter((pl.col("grade") == g) & (pl.col("n") >= n_min))
        if sub.height < 2:
            continue
        taux = sub["taux_defaut"].to_numpy()
        tab = np.column_stack([sub["n_defaut"].to_numpy(), (sub["n"] - sub["n_defaut"]).to_numpy()])
        p_val = float(stats.chi2_contingency(tab)[1]) if tab[:, 0].sum() > 0 else 1.0
        h = float(2 * np.arcsin(np.sqrt(taux.max())) - 2 * np.arcsin(np.sqrt(taux.min())))
        lignes.append({
            "grade": int(g), "segments": ", ".join(sub["segment"].to_list()),
            "taux_min": float(taux.min()), "taux_max": float(taux.max()),
            "rapport_max_min": float(taux.max() / taux.min()) if taux.min() > 0 else float("inf"),
            "h_cohen_max": h, "p_chi2": p_val,
        })
    return detail, pl.DataFrame(lignes)


def plot_roc_pr_portefeuille(df: pl.DataFrame, target: str = "ddefaut_ndb", col: str = "pd_score"):
    """Trace côte à côte les courbes ROC et Précision-Rappel de SA, SB, SM et du portefeuille global."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    groupes = [(s, df.filter(pl.col("segment") == s)) for s in sorted(df["segment"].unique().to_list())]
    groupes.append(("PORTEFEUILLE", df))
    for nom, sub in groupes:
        y, s = sub[target].to_numpy(), sub[col].to_numpy()
        fpr, tpr, _ = roc_curve(y, s)
        gini = 2 * roc_auc_score(y, s) - 1
        lw = 2.4 if nom == "PORTEFEUILLE" else 1.5
        axes[0].plot(fpr, tpr, linewidth=lw, label=f"{nom} (Gini = {gini:.3f})")

        prec, rec, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        pi = float(y.mean())
        apn = (ap - pi) / (1 - pi) if pi < 1 else float("nan")
        axes[1].plot(rec, prec, linewidth=lw, label=f"{nom} (PR={ap:.3f} | norm={apn:.3f} | π={pi:.2%})")

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="grey", label="hasard")
    axes[0].set(xlabel="taux de faux positifs", ylabel="taux de vrais positifs", title=f"Courbes ROC OOT ({col})")
    axes[0].legend(loc="lower right", fontsize=8); axes[0].grid(alpha=0.25)

    pi_glob = float(df[target].mean())
    axes[1].axhline(pi_glob, linestyle="--", color="grey", label=f"hasard portefeuille ({pi_glob:.2%})")
    axes[1].set(xlabel="rappel", ylabel="précision", title=f"Courbes Précision-Rappel OOT ({col})")
    axes[1].legend(loc="upper right", fontsize=8); axes[1].grid(alpha=0.25)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Stabilité de la population entre développement et OOT : PSI et CSI (ch. 9.3)
# ---------------------------------------------------------------------------

def indice_stabilite(ref: pl.Series, cible: pl.Series, y_ref: pl.Series, y_cible: pl.Series,
                     eps: float = 1e-4) -> tuple[float, pl.DataFrame]:
    """PSI / CSI entre une répartition de référence (développement) et une répartition cible (OOT) :
    Σ (p_oot − p_dev) · ln(p_oot / p_dev) sur les classes. Le détail donne aussi le taux de défaut de chaque
    classe dans les deux bases, pour distinguer une dérive de volume d'une dérive de risque."""
    def repartition(c, y, suffixe):
        return (pl.DataFrame({"classe": c.cast(pl.String), "y": y.cast(pl.Float64)})
                .group_by("classe").agg(pl.len().alias(f"n_{suffixe}"), pl.col("y").mean().alias(f"taux_{suffixe}")))
    t = (repartition(ref, y_ref, "dev").join(repartition(cible, y_cible, "oot"), on="classe", how="full", coalesce=True)
         .with_columns(pl.col("n_dev", "n_oot").fill_null(0))
         .with_columns(p_dev=pl.col("n_dev") / pl.col("n_dev").sum(), p_oot=pl.col("n_oot") / pl.col("n_oot").sum())
         .with_columns(contribution=(pl.col("p_oot") - pl.col("p_dev"))
                       * ((pl.col("p_oot") + eps) / (pl.col("p_dev") + eps)).log())
         .sort(pl.col("classe").cast(pl.Float64, strict=False), "classe"))
    return float(t["contribution"].sum()), t


def lecture_psi(x: float) -> str:
    """Seuils usuels : < 0,10 stable ; 0,10 – 0,25 à surveiller ; ≥ 0,25 dérive significative."""
    return "stable" if x < 0.10 else ("à surveiller" if x < 0.25 else "dérive")


def _iv(classe: pl.Series, y: pl.Series, eps: float = 0.5) -> float:
    """IV d'une variable en classes (lissage de 0,5 pour les classes sans défaut)."""
    t = pl.DataFrame({"c": classe.cast(pl.String), "y": y.cast(pl.Int64)}).group_by("c").agg(d=pl.col("y").sum(), n=pl.len())
    d, nd = t["d"].to_numpy() + eps, (t["n"] - t["d"]).to_numpy() + eps
    d, nd = d / d.sum(), nd / nd.sum()
    return float(((nd - d) * np.log(nd / d)).sum())


def stabilite_segment(dev: pl.DataFrame, oot: pl.DataFrame, target: str = "ddefaut_ndb",
                      n_tranches: int = 10) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    """Stabilité d'un segment entre développement et OOT : PSI du score (tranches = déciles du développement),
    PSI des CHR (stabilité en volume, 7.2) et CSI de chaque variable du modèle (colonnes cl__*), avec l'IV
    dans les deux bases pour voir si la variable perd son pouvoir discriminant."""
    bornes = np.unique(np.quantile(dev["score"].to_numpy(), np.linspace(0, 1, n_tranches + 1)[1:-1]))
    tranche = lambda d: pl.Series(np.searchsorted(bornes, d["score"].to_numpy(), side="right") + 1)
    niveaux = {"score (déciles dev)": (tranche(dev), tranche(oot)), "CHR": (dev["chr"], oot["chr"])}
    niveaux |= {c.removeprefix("cl__"): (dev[c], oot[c]) for c in dev.columns if c.startswith("cl__")}
    lignes, details = [], {}
    for nom, (a, b) in niveaux.items():
        psi, det = indice_stabilite(a, b, dev[target], oot[target])
        details[nom] = det
        lignes.append({"niveau": nom, "type": "PSI" if nom in ("score (déciles dev)", "CHR") else "CSI",
                       "indice": psi, "lecture": lecture_psi(psi), "n_classes": det.height,
                       "iv_dev": _iv(a, dev[target]), "iv_oot": _iv(b, oot[target])})
    return pl.DataFrame(lignes).with_columns(delta_iv=pl.col("iv_oot") - pl.col("iv_dev")), details
