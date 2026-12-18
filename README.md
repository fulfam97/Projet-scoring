# Projet Scoring PD — Clientèle Retail

Construction d'un système de notation PD sur la clientèle Retail : segmentation amont, risk differentiation par segment (préparation, discrétisation, modèle, grille de score, CHR), échelle maître commune, application Out-of-Time (OOT) et risk quantification. Le calibrage (ch. 8) est fait au niveau des CHR de chaque segment : la PD de chaque CHR est son Long Run Average (LRA), rendu croissant avec la CHR, et cette PD fixe son grade sur l'échelle maître. Aucun Margin of Conservatism (8.7) n'est appliqué.

## Pipeline (un notebook par étape, à exécuter dans l'ordre)

Segmentation retenue (D4) : **SA** mono-détenus sans engagement (Cheikna), **SB** mono-détenus avec engagement (Maxime), **SM** multi-détenus (Anis). Chaque notebook contient une partie par segment ; chaque segment garde la méthode de son responsable.

| Notebook | Contenu | Cours |
|---|---|---|
| `0 - Segmentation_exploration.ipynb` | périmètre, dossiers joints, segmentation (commun) | 1, 2.5 |
| `1 - Stats_descriptives.ipynb` | statistiques descriptives SA / SB / SM | 2, 3 |
| `2 - Preparation_Discretisation.ipynb` | préparation, analyse exploratoire, discrétisation (WOE / IV) | 2, 3, 4 |
| `3 - Modelisation_Grille.ipynb` | régression logistique, modèle concurrent, grille PDO | 5, 6 |
| `4 - CHR_Echelle_maitre.ipynb` | classes homogènes de risque, échelle maître commune | 7 |
| `5 - Application_OOT.ipynb` | application de la chaîne figée sur l'OOT, portefeuille consolidé | 9 |
| `6 - Calibration.ipynb` | calibrage des CHR (LRA), comparaison des méthodes, vérification sur l'OOT, échelle maître calibrée | 8, 7.5 |

Les notebooks 4 et 5 placent les CHR dans les grades d'après leur taux de défaut observé en apprentissage ; le notebook 6 remplace ce taux par la PD calibrée.

Règles communes aux trois segments : découpage apprentissage / test par client, manquant gardé comme modalité, écart de risque d'au moins 30 % entre classes voisines **chaque mois** (discrétisation et CHR).

## Modules `utils/`

| Module | Rôle |
|---|---|
| `exploration.py`, `stats_descriptives.py`, `synthese.py` | qualité des données, liaisons, redondances, constats automatiques |
| `segmentation.py` | candidats de segmentation, arbres, AFDM, test poolé / interactions, découpage train / test |
| `feature_engineering.py` | variables créées (SA) et croisements par arbres |
| `binning.py` | discrétisation, WOE / IV, stabilité |
| `models.py` | logit, stepwise, modèles concurrents, métriques d'ordonnancement |
| `scorecard.py` | grilles PDO et normalisée |
| `chr.py` | construction et contrôles des CHR |
| `echelle_maitre.py` | grades de l'échelle maître commune |
| `consolidation.py` | application OOT des trois chaînes et backtesting portefeuille |
| `calibrage.py` | LRA, méthodes de calibrage, Brier / Murphy, tests binomial, de Jeffreys et de Hosmer-Lemeshow, PD finale et grade calibré |

Les fonctions propres à la méthode d'un segment portent un nom explicite quand une fonction homonyme existait déjà (`table_chr_ecarts`, `perte_information_points`, `bornes_chr_optbinning`, `grille_pdo_coefs`, `ajuster_logit_classes`, `stepwise_liaison_fusion` : méthode SM).

Les travaux individuels d'origine (notebooks par personne, quantification, OOT par segment) sont archivés sur les branches `anis`, `cheikna`, `maxime` et dans l'historique de `main`.

## Installation & règles
- **Environnement Python** :
  ```bash
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
  ```
- **Données** : conservées localement sous `data/` (non versionnées dans Git, cf. `.gitignore` et `GUIDE_GIT.md`).
