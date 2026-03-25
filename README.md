# Causal Head Sandbox

Mini-projet de **mechanistic interpretability** orienté **attribution causale** sur un petit transformer.

## Objectif

On étudie une tâche simple de récupération de faits :

- clean : `The capital of France is`
- corrupt : `The capital of Italy is`

On mesure ensuite deux signaux complémentaires :

1. **Ablation d'une tête sur un run clean** → approximation de la **nécessité**
2. **Patching clean -> corrupt** → approximation de la **suffisance**

L'idée est de repérer des têtes d'attention qui ne sont pas seulement corrélées au bon comportement, mais qui ont un **rôle causal plausible** dans la récupération du bon token.

## Structure du projet

- `src/data.py` : mini-dataset de faits + génération des paires clean/corrupted
- `src/interventions.py` : hooks d'ablation et de patching
- `scripts/run_experiment.py` : scan complet couches × têtes
- `results/run_01/` : résultats du premier run commités dans le repo

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

## Lancer une expérience

```bash
python scripts/run_experiment.py --model-name gpt2-small --max-pairs 16 --output-dir results/run_01
```

Tu peux aussi changer le dossier de sortie :

```bash
python scripts/run_experiment.py --model-name gpt2-small --max-pairs 64 --output-dir results/run_02
```

## Résultats du run actuel

Configuration du run :

- modèle : `gpt2-small`
- nombre de paires : `16`
- device : `cpu`
- sortie : `results/run_01/`

### Score de base du benchmark

Sur ce premier run :

- score clean moyen : **+6.78**
- score corrupt moyen : **-6.96**
- écart moyen clean vs corrupt : **~13.74**

Le protocole sépare donc correctement les deux comportements : le modèle favorise la bonne réponse sur les prompts clean et bascule bien vers la réponse concurrente sur les prompts corrupted.

### Têtes les plus nécessaires (ablation)

Plus la valeur est négative, plus supprimer la tête dégrade le comportement clean.

| Rang | Layer | Head | Mean ablation delta |
|---|---:|---:|---:|
| 1 | 10 | 0 | -1.6646 |
| 2 | 9 | 8 | -1.0087 |
| 3 | 1 | 10 | -0.6276 |
| 4 | 1 | 3 | -0.5546 |
| 5 | 6 | 1 | -0.5107 |

### Têtes les plus suffisantes (patching)

Plus la recovery est haute, plus la tête restaurée depuis le run clean vers le run corrupted suffit à faire revenir le bon comportement.

| Rang | Layer | Head | Mean patch recovery |
|---|---:|---:|---:|
| 1 | 9 | 8 | 0.3766 |
| 2 | 10 | 0 | 0.3415 |
| 3 | 10 | 10 | 0.0815 |
| 4 | 11 | 2 | 0.0658 |
| 5 | 8 | 11 | 0.0569 |

### Lecture rapide des résultats

Le résultat principal est que **L9H8** et **L10H0** ressortent dans les deux analyses :

- elles sont fortement touchées par l'ablation,
- et elles restaurent fortement le comportement sous patching.

Ce sont donc les meilleurs **candidats de circuit causal local** dans ce premier run.

À l'inverse, certaines têtes ont un effet quasi nul ou même légèrement négatif sous patching, ce qui suggère qu'elles sont soit accessoires, soit concurrentes, soit qu'elles agissent plus en amont dans un chemin plus distribué.

## Visualisations

### Ablation heatmap

<img src="outputs/run_01/ablation_heatmap.png" alt="Ablation heatmap" width="400">

### Patching heatmap

<img src="outputs/run_01/patch_heatmap.png" alt="Patching heatmap" width="400">

## Fichiers produits

Le run courant est stocké dans `results/run_01/` :

- `config.json`
- `pairs.csv`
- `pair_scores.csv`
- `head_scan_results.csv`
- `top_ablation_heads.csv`
- `top_patch_heads.csv`
- `ablation_heatmap.png`
- `patch_heatmap.png`


