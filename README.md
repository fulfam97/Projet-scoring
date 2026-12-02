# Projet Scoring PD — Clientèle Retail

Construction d'un système complet de notation PD sur la clientèle Retail, de la segmentation amont au backtesting Out-of-Time (OOT) consolidé sur une échelle maître unifiée.

## Architecture harmonisée à la racine (`0` → `6`)

| Étape | Commun | SA (`SA_mono_sans_eng` — Cheikna) | SB (`SB_mono_avec_eng` — Maxime) | SM (`SM_multi` — Anis) |
|---|---|---|---|---|
| **0. Segmentation** | `0 - Segmentation_exploration.ipynb` | — | — | — |
| **0b. Stats desc.** | — | `0b - Stats_descriptives - Cheikna.ipynb` | `0b - Stats_descriptives - Maxime.ipynb` | `0b - Stats_descriptives - Anis.ipynb` |
| **1. Prépa / Binning** | — | `1 - Differenciation + Calibration - Cheikna.ipynb` | `1 - Differenciation - Maxime.ipynb` | `1a - Preparation - Anis.ipynb`<br>`1b - Exploration - Anis.ipynb`<br>`1c - Discretisation - Anis.ipynb` |
| **2. Modèle / Grille** | — | *(inclus dans 1)* | `2 - Modélisation_finale_SB - Maxime.ipynb` | `2a - Modélisation - Anis.ipynb`<br>`2b - Grille_score - Anis.ipynb` |
| **3. CHR** | — | *(inclus dans 1)* | `3 - CHR - Maxime.ipynb` | `3 - CHR - Anis.ipynb` |
| **4. Quantification** | — | *(inclus dans 1)* | `4 - Quantification - Maxime.ipynb` | `4 - Quantification - Anis.ipynb` |
| **5. OOT par segment** | — | `5 - Application_OOT - Cheikna.ipynb` | `5 - Application_OOT - Maxime.ipynb` | `5 - Application_OOT - Anis.ipynb` |
| **6. OOT commun** | `6 - Application_OOT_commune.ipynb` | — | — | — |

### Modules utilitaires & archives
- `utils/` : modules partagés à la racine (utilisés par `0`, Cheikna, Maxime et la consolidation `6`, dont `echelle_maitre.py` et `consolidation.py`).
- `Anis/` : dossier autonome d'Anis (`Anis/utils/`, `Anis/outputs/` et originaux dans `Anis/Segmentation_joint/`). Les notebooks `*- Anis.ipynb` à la racine chargent automatiquement `Anis/utils/` et `Anis/outputs/`.
- `Maxime/` : archives de recherche de Maxime (dont `2 - Modélisation_SB.ipynb`).

## Installation & règles
- **Environnement Python** :
  ```bash
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
  ```
- **Données** : conservées localement sous `data/` (non versionnées dans Git, cf. `.gitignore` et `GUIDE_GIT.md`).
