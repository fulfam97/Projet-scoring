# ---------------------------------------------------------------------------
# Échelle maître (7.5)
# ---------------------------------------------------------------------------
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

BORNES_ECHELLE = [0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256]


def echelle_maitre(bornes: list[float] = BORNES_ECHELLE) -> pl.DataFrame:
    """Grades de l'échelle maître définis par des bornes de PD (doublement d'un grade au suivant)."""
    b = [0.0] + list(bornes) + [1.0]
    return pl.DataFrame({"grade": list(range(1, len(b))), "pd_min": b[:-1], "pd_max": b[1:]})


def affecter_grade(pd_finale, bornes: list[float] = BORNES_ECHELLE) -> np.ndarray:
    """Grade de l'échelle maître de chaque PD : grade g si pd_min < PD ≤ pd_max."""
    return np.searchsorted(np.asarray(bornes), np.asarray(pd_finale, dtype=float), side="left") + 1


def construire_et_exporter_echelle(segment: str, table_chr: pl.DataFrame,
                                   dossier: str | Path = "outputs/echelle_maitre",
                                   bornes: list[float] = BORNES_ECHELLE) -> pl.DataFrame:
    """Rattache directement les CHR d'un segment à l'échelle maître à partir de leur taux de défaut observé
    (sans calibration ch. 8) et exporte en JSON + Excel dans `dossier`.
    `table_chr` doit contenir : chr (int), intervalle_score (str), n, n_defaut, taux_defaut."""
    import xlsxwriter

    em = echelle_maitre(bornes)
    t_base = table_chr.select(
        pl.lit(segment).alias("segment"),
        pl.col("chr").cast(pl.Int64),
        pl.col("intervalle_score").cast(pl.String),
        pl.col("n").cast(pl.Int64),
        pl.col("n_defaut").cast(pl.Int64),
        pl.col("taux_defaut").cast(pl.Float64),
    ).sort("chr")
    t = t_base.with_columns(
        grade=pl.Series(affecter_grade(t_base["taux_defaut"].to_numpy(), bornes)).cast(pl.Int64)
    ).join(em, on="grade", how="left")

    out_dir = Path(dossier)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "segment": segment,
        "source": "taux de défaut observé par CHR sur l'apprentissage (échelle maître directe, sans calibration ch. 8)",
        "bornes_echelle": list(bornes),
        "classes": t.to_dicts(),
    }
    (out_dir / f"echelle_maitre_{segment}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with xlsxwriter.Workbook(out_dir / f"echelle_maitre_{segment}.xlsx") as wb:
        t.write_excel(workbook=wb, worksheet=f"{segment}_Echelle_maitre", autofit=True)
        em.write_excel(workbook=wb, worksheet="Grille_echelle_maitre", autofit=True)
    return t


def charger_echelle_segment(segment: str, dossier: str | Path = "outputs/echelle_maitre") -> pl.DataFrame | None:
    """Charge la table d'échelle maître exportée pour un segment (`echelle_maitre_{segment}.json`),
    ou renvoie None si le fichier n'existe pas encore."""
    chemin = Path(dossier) / f"echelle_maitre_{segment}.json"
    if not chemin.exists():
        return None
    data = json.loads(chemin.read_text(encoding="utf-8"))
    return pl.DataFrame(data["classes"]).sort("chr")
