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
    perim, rapport_joints = exploration.unifier_joints(perim, TRONQUES_JOINTS, max_seul=MAX_SEUL_JOINTS,
                                                       garder_min_max=True)   # _min/_max : candidates du modèle SM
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


MAP_SEGMENTS = {
    "SA": "SA_mono_sans_eng",
    "SB": "SB_mono_avec_eng",
    "SM": "SM_multi",
    "SU": None,   # sans segmentation : toute la population, segment D4 en variable candidate
}
FENETRES_DFO_4_36 = (
    "Dfo_max_Mm4_Mm6",
    "Dfo_max_Mm7_Mm9",
    "Dfo_max_Mm10_Mm12",
    "Dfo_max_Mm13_Mm18",
    "Dfo_max_Mm19_Mm24",
    "Dfo_max_Mm25_Mm36",
)


def _harmoniser_modalites_strict(df: pl.DataFrame, modalites_ref: dict[str, list[str]]) -> pl.DataFrame:
    """Harmonise casse et espaces des qualitatives sans altérer les nulls d'origine."""
    exprs = []
    for v, ref in modalites_ref.items():
        if v not in df.columns:
            continue
        ref_str = [str(m) for m in ref]
        cle = {m.strip().lower(): m for m in ref_str}
        s = pl.col(v).cast(pl.String)
        e = s.str.strip_chars().str.to_lowercase().replace_strict(cle, default=None)
        exprs.append(
            pl.when(s.is_null()).then(None)
            .when(s.is_in(ref_str)).then(s)
            .otherwise(pl.coalesce(e, s))
            .alias(v)
        )
    return df.with_columns(exprs) if exprs else df


def preparer_variables_unifiees(df: pl.DataFrame) -> pl.DataFrame:
    """Corrections (2.3) et feature engineering (2.4) identiques au notebook 2 unifié."""
    if "CODACVPRO_modif" in df.columns:
        df = df.with_columns(pl.col("CODACVPRO_modif").cast(pl.Int64, strict=False).cast(pl.String))
    valeurs_impossibles = {
        "AGE_PP_EN_MOIS": pl.col("AGE_PP_EN_MOIS") > 110 * 12,
        "ANCIENNETE_modif": pl.col("ANCIENNETE_modif") > pl.col("AGE_PP_EN_MOIS"),
        "PART_EPARGNE_DANS_AVOIRS": ~pl.col("PART_EPARGNE_DANS_AVOIRS").is_between(0, 1),
    }
    df = exploration.neutraliser_valeurs(df, {k: e for k, e in valeurs_impossibles.items() if k in df.columns})
    if "anciennete_jour_sain_M0" in df.columns:
        df = df.with_columns(pl.col("anciennete_jour_sain_M0").clip(lower_bound=0))
    dfo_cols = [c for c in FENETRES_DFO_4_36 if c in df.columns]
    if dfo_cols:
        df = df.with_columns(Dfo_max_Mm4_Mm36=pl.max_horizontal(dfo_cols))
    fen_arr = exploration.FENETRES_ARR_RECENTES + exploration.FENETRES_ARR_ANCIENNES
    if all(c in df.columns for c in fen_arr):
        df = exploration.variables_arrieres(df)
    if {"solde_debiteur", "engagement_DAV"}.issubset(df.columns):
        df = exploration.taux_utilisation_decouvert(df)
    return df


def scorer_segment_unifie(oot_cand: pl.DataFrame, code: str, root: Path = Path("."),
                          id_col: str = "gdt", date_col: str = "datdelhis", target: str = "ddefaut_ndb",
                          score_ref: float = 600, odds_ref: float = 50, pdo: float = 20,
                          classes: bool = False, classe_inconnue: str = "plus_risquee") -> pl.DataFrame:
    """Applique la chaîne figée unifiée (méthode SB, notebooks 2 à 4) au segment `code` ('SA', 'SB', 'SM',
    ou 'SU' pour le modèle sans segmentation, appliqué à toute la population).
    Modalité qualitative non nulle absente de l'apprentissage ou classe hors grille : affectée par prudence
    à la classe la plus risquée (points PDO minimaux) si classe_inconnue='plus_risquee'."""
    if code not in MAP_SEGMENTS:
        raise ValueError(f"Segment inconnu : {code!r} (attendu parmi {tuple(MAP_SEGMENTS)}).")
    lib = MAP_SEGMENTS[code]
    perim = oot_cand if lib is None else oot_cand.filter(pl.col("segment_lib") == lib)
    # `segment` : libellé D4, variable candidate du modèle sans segmentation (SU)
    oot = preparer_variables_unifiees(perim.with_columns(segment=pl.col("segment_lib")))
    regles_modele = binning.charger_regles(_requis(root / f"outputs/scorecard/regles_modele_{code}.json"))
    grille = pl.read_excel(_requis(root / f"outputs/scorecard/grille_{code}.xlsx"), sheet_name=f"{code}_Grille")
    regle_chr = binning.charger_regles(_requis(root / f"outputs/chr/regle_chr_{code}.json"))["chr"]
    chr_ref = pl.read_excel(_requis(root / f"outputs/chr/chr_{code}.xlsx"), sheet_name=f"{code}_CHR_train")
    numeros_chr = dict(zip(chr_ref["intervalle_score"], chr_ref["chr"]))

    quali_ref = {v: list(r["groupes"]) for v, r in regles_modele.items() if r.get("type") == "quali"}
    oot = _harmoniser_modalites_strict(oot, quali_ref)

    total = np.zeros(oot.height, dtype=float)
    cl = {}
    for v in grille["variable"].unique(maintain_order=True):
        g = grille.filter(pl.col("variable") == v)
        pts = dict(zip(g["classe"].to_list(), g["points"].cast(pl.Float64).to_list()))
        pire_classe = min(pts, key=pts.get)
        classe = binning.appliquer_regle(oot, v, regles_modele[v])["classe"].cast(pl.String)
        if classe_inconnue == "plus_risquee":
            if v in quali_ref:
                brut = oot[v].cast(pl.String)
                inconnue = brut.is_not_null() & ~brut.is_in(quali_ref[v])
                classe = pl.select(pl.when(inconnue).then(pl.lit(pire_classe)).otherwise(classe)).to_series()
            classe = pl.select(pl.when(classe.is_in(list(pts))).then(classe).otherwise(pl.lit(pire_classe))).to_series()
        total += classe.replace_strict(pts, default=pts[pire_classe], return_dtype=pl.Float64).to_numpy()
        cl[f"cl__{v}"] = classe

    score = pl.Series("score", total)
    pd_score = pl.Series("pd_score", scorecard.score_vers_pd(score, score_ref, odds_ref, pdo))
    res = oot.with_columns(score=score, pd_score=pd_score, **cl)
    dec = binning.appliquer_regle(res, "score", regle_chr)
    res = res.with_columns(chr=dec["classe"].replace_strict(numeros_chr, return_dtype=pl.Int64))
    res = res.with_columns(taux_chr=pl.col("chr").replace_strict(_taux_chr(code, root), return_dtype=pl.Float64))
    return _standardiser(res, code, id_col, date_col, target, list(cl) if classes else [])


def scorer_segment_sa(oot_cand: pl.DataFrame, root: Path = Path("."),
                      id_col: str = "gdt", date_col: str = "datdelhis", target: str = "ddefaut_ndb",
                      classes: bool = False, classe_inconnue: str = "plus_risquee") -> pl.DataFrame:
    """Alias vers `scorer_segment_unifie` pour le segment SA."""
    return scorer_segment_unifie(
        oot_cand, "SA", root=root, id_col=id_col, date_col=date_col,
        target=target, classes=classes, classe_inconnue=classe_inconnue,
    )


def scorer_segment_sb(oot_cand: pl.DataFrame, root: Path = Path("."),
                      id_col: str = "gdt", date_col: str = "datdelhis", target: str = "ddefaut_ndb",
                      classes: bool = False, classe_inconnue: str = "plus_risquee") -> pl.DataFrame:
    """Alias vers `scorer_segment_unifie` pour le segment SB."""
    return scorer_segment_unifie(
        oot_cand, "SB", root=root, id_col=id_col, date_col=date_col,
        target=target, classes=classes, classe_inconnue=classe_inconnue,
    )


def scorer_segment_sm(oot_cand: pl.DataFrame, root: Path = Path("."),
                      id_col: str = "gdt", date_col: str = "datdelhis", target: str = "ddefaut_ndb",
                      classes: bool = False, classe_inconnue: str = "plus_risquee") -> pl.DataFrame:
    """Alias vers `scorer_segment_unifie` pour le segment SM."""
    return scorer_segment_unifie(
        oot_cand, "SM", root=root, id_col=id_col, date_col=date_col,
        target=target, classes=classes, classe_inconnue=classe_inconnue,
    )


def comparer_baseline_oot(disc_nouvelle: pl.DataFrame, chemin_baseline: Path) -> pl.DataFrame:
    """Compare la discrimination OOT courante à la sauvegarde de la branche `reunification`."""
    base = pl.read_excel(_requis(chemin_baseline), sheet_name="Discrimination").select(
        "segment", "niveau",
        pl.col("gini").alias("gini_reunif"),
        pl.col("auc_pr").alias("auc_pr_reunif"),
        pl.col("auc_pr_norm").alias("auc_pr_norm_reunif"),
        pl.col("ks").alias("ks_reunif"),
    )
    return (
        disc_nouvelle.select(
            "segment", "niveau", "n", "n_defaut", "taux_defaut",
            pl.col("gini").alias("gini_unif"),
            pl.col("auc_pr").alias("auc_pr_unif"),
            pl.col("auc_pr_norm").alias("auc_pr_norm_unif"),
            pl.col("lift_pr").alias("lift_pr_unif"),
            pl.col("ks").alias("ks_unif"),
        )
        .join(base, on=["segment", "niveau"], how="left")
        .with_columns(
            delta_gini_pts=(100.0 * (pl.col("gini_unif") - pl.col("gini_reunif"))).round(2),
            delta_auc_pr_pts=(100.0 * (pl.col("auc_pr_unif") - pl.col("auc_pr_reunif"))).round(2),
            delta_auc_pr_norm_pts=(100.0 * (pl.col("auc_pr_norm_unif") - pl.col("auc_pr_norm_reunif"))).round(2),
            delta_ks_pts=(100.0 * (pl.col("ks_unif") - pl.col("ks_reunif"))).round(2),
        )
    )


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


# ---------------------------------------------------------------------------
# Backtesting du pouvoir discriminant entre développement et OOT (ch. 9.1)
# ---------------------------------------------------------------------------

def test_degradation_gini(y_ref, s_ref, y_oot, s_oot) -> dict:
    """Backtesting du pouvoir discriminant sur échantillons indépendants (cours 9.1.1 à 9.1.3) :
    - ΔGini_rel = (Gini_ref − Gini_oot) / Gini_ref ;
    - statistique Z_t = (AUC_ref − AUC_oot) / sqrt(Var_HM(AUC_ref) + Var_HM(AUC_oot)) ~ N(0, 1) sous H0 ;
    - zone d'alerte : Vert (< 10 %), Orange (10 % à 20 %), Rouge (> 20 %)."""
    from utils.models import auc_hanley_mcneil

    y_r, s_r = np.asarray(y_ref, dtype=int), np.asarray(s_ref, dtype=float)
    y_o, s_o = np.asarray(y_oot, dtype=int), np.asarray(s_oot, dtype=float)
    n1_r, n0_r = int(y_r.sum()), int(y_r.size - y_r.sum())
    n1_o, n0_o = int(y_o.sum()), int(y_o.size - y_o.sum())
    auc_r, auc_o = float(roc_auc_score(y_r, s_r)), float(roc_auc_score(y_o, s_o))
    g_r, g_o = 2 * auc_r - 1, 2 * auc_o - 1
    se = np.sqrt(auc_hanley_mcneil(auc_r, n0_r, n1_r) ** 2 + auc_hanley_mcneil(auc_o, n0_o, n1_o) ** 2)
    z = (auc_r - auc_o) / se if se > 0 else 0.0
    p_bilat = float(2 * stats.norm.sf(abs(z)))
    deg_rel = (g_r - g_o) / g_r if g_r > 0 else float("nan")
    zone = "Vert (< 10 %)" if deg_rel < 0.10 else ("Orange (10–20 %)" if deg_rel <= 0.20 else "Rouge (> 20 %)")
    return {
        "n_ref": int(y_r.size), "n_defaut_ref": n1_r, "gini_ref": g_r,
        "n_oot": int(y_o.size), "n_defaut_oot": n1_o, "gini_oot": g_o,
        "delta_gini_pts": 100.0 * (g_o - g_r),
        "degradation_rel_pct": 100.0 * deg_rel,
        "z_hanley_mcneil": float(z), "p_value": p_bilat, "zone_alerte": zone,
    }


def backtesting_degradation_oot(ref_all: pl.DataFrame, oot_all: pl.DataFrame,
                                target: str = "ddefaut_ndb", reference_nom: str = "dev") -> pl.DataFrame:
    """Tableau de backtesting 9.1 par segment et sur le portefeuille consolidé (score continu, CHR, échelle maître)."""
    lignes = []
    segs = sorted(oot_all["segment"].unique().to_list())
    groupes = [(s, ref_all.filter(pl.col("segment") == s), oot_all.filter(pl.col("segment") == s)) for s in segs]
    groupes.append(("PORTEFEUILLE", ref_all, oot_all))
    for nom_seg, sub_r, sub_o in groupes:
        for niveau, col in (("1. Score continu (pd_score)", "pd_score"),
                            ("2. CHR (taux_chr)", "taux_chr"),
                            ("3. Échelle maître (grade)", "grade")):
            res = test_degradation_gini(sub_r[target], sub_r[col], sub_o[target], sub_o[col])
            lignes.append({"reference": reference_nom, "segment": nom_seg, "niveau": niveau, **res})
    return pl.DataFrame(lignes)
