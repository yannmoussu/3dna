# Optimisation du rebouclement plasmidique par algorithme génétique

Ce projet utilise un **algorithme génétique** pour optimiser les paramètres géométriques (angles de *Twist* et de *Wedge*) de dinucléotides afin de modéliser la trajectoire 3D d'une séquence d'ADN, avec pour objectif principal de trouver des configurations permettant le bouclage de la structure (plasmides).

## Présentation du Projet

La structure 3D de l'ADN dépend des angles de rotation entre chaque paire de bases. Ce programme cherche à ajuster ces angles (partant de valeurs expérimentales standards) pour minimiser la distance entre le début et la fin d'une séquence donnée, tout en respectant des contraintes biologiques.

## Structure des fichiers

* `main.py` : Point d'entrée de l'algorithme. Gère la boucle d'évolution, les statistiques et l'affichage des résultats.
* `dna/` :
    * `RotTable.py` : Classe gérant la table de rotation des dinucléotides.
    * `Traj3D.py` : Calcul des coordonnées 3D de l'ADN à partir des matrices de transformation.
    * `genese.py` : Initialisation de la population initiale avec des variations aléatoires.
    * `fitness.py` : Fonctions d'évaluation.
    * `selection.py` : Stratégies de sélection.
    * `croisement.py` : Méthodes de croisement génétique.
    * `mutation.py` : Gestion des mutations aléatoires.
    * `variance.py` : Mesure la diversité génétique d'une population.
    * `plot.py` : Permet de tracer des graphes présents dans l'analyse statistique présentées dans le rapport.
    * `plot2.py` : Permet de tracer des graphes présents dans l'analyse statistique présentées dans le rapport.
    * `plotAngle.py` : Permet de tracer des graphes non exploités dans l'analyse statistique du rapport.
    
* `data/` : Contient les séquences ADN (format `.fasta`).
* `tests/` : Contient tous les codes de tests.


## Utilisation

### Lancement

Pour démarrer l'algorithme génétique, se placer à la racine du projet puis faire :
```bash
python -m dna.main
```
Pour afficher les heatmaps, se placer à la racine du projet puis faire :
```bash
python -m dna.plot
```
---

## Configuration de l'Algorithme

Dans le fichier `main.py`, vous pouvez ajuster les hyperparamètres suivants pour modifier le comportement de l'évolution :

| Paramètre | Description |
| --- | --- |
| `N` | Taille de la population (nombre d'individus). |
| `epochs` | Nombre total de générations à simuler. |
| `selection` | Fonction de sélection (parmi : `selection_elite`, `selection_tournois`, `selection_hybride`, `selection_rang_roulette`, `selection_score_roulette`). |
|`fonction_fitness`| Fonction d'évaluation d'un individu (parmi : `fitness`, `fitnessDistAndAngle`, `fitnessExp` )|
| `croisement` | Méthode de brassage génétique (parmi: `coupe_1`, `coupe_2`,`croisement_eugeniste`, `croisement_uniforme`). |
| `elite_fraction` | Fraction de la population sélectionné d'office par selection_hybride. |
| `rapport_delta_mutation` | Facteur de largeur de l'intervalle dans lequel les mutations de rotations s'opèrent. |
| `proba_mutation` | Probabilité pour chaque individu de subir une mutation. |
| `alpha` | Facteur régissant la décroissance exponentielle du taux de mutation au fil des époques. |
| `mutation_number` | Nombre de gênes changés par mutation. |

---

## Résultats et Analyse

À l'issue de l'exécution, le programme génère deux types de sorties visuelles :

1. **Visualisation 3D** : Une fenêtre affiche la trajectoire spatiale du meilleur individu (le plasmide le plus "fermé").
2. **Tableau de bord statistique** : Une grille de 4 graphiques permet de suivre la convergence de l'algorithme :
* **Max Fitness** : Score de l'individu le plus performant de chaque génération.
* **Mean Fitness** : Score moyen à chaque génération.
* **Distance minimum** : "Distance entre les deux bouts" de la séquence nucléotidique du meilleur individu de chaque génération.
* **Variance de la Population** : Mesure de la diversité génétique.

## Tests et Couverture du Code

Pour réaliser les tests et le calcul du coverage, installez les dépendances nécessaires :
```bash
pip install pytest pytest-cov
```
Pour analyser la couverture du code, dans le dossier racine du projet, utilisez la commande suivante :
```bash
pytest --cov=dna --cov-report=term-missing --cov-report=html
```
