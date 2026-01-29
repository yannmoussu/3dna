'''
Fichier principal; on fait tourner l'algorithme
'''
from dna.genese import genese
from dna.selection import *
from dna.fitness import *
from dna.mutation import mutation
from dna.croisement import *
from dna.Traj3D import *
from dna.RotTable import RotTable
from dna.variance import *
import matplotlib.pyplot as plt
import json

# ---------- Mémoïsation des valeurs de fitness calculées (accélère l'algorithme) ----------
fitness_cache = {}

def individu_key(individu):
    """
    Associe ses valeurs de rotations à un individu afin d'en faire un identifiant unique
    """
    return tuple(
        v for rotations in individu.getTable().values()
        for v in rotations
    )

def fitness_cached(sequence, individu, fonction_fitness):
    """ Alimente le dictionnaire des fitness des individus, identifiés par leurs valeurs de rotations"""
    key = individu_key(individu)
    if key not in fitness_cache:
        fitness_cache[key] = fonction_fitness(sequence, individu)
    return fitness_cache[key]

# ---------- Lecture de la séquence nucléotidique ----------
lineList = [line.rstrip('\n') for line in open('data/plasmid_8k.fasta')]
sequence = ''.join(lineList[1:])
sequence=sequence+sequence[0]+sequence[1]
default_individu = RotTable("dna/table.json").getTable()

# ---------- Paramètres à modifier à sa guise -----------
N = 32
epochs = 200
selection = selection_elite
fonction_fitness = fitnessExp
croisement = coupe_1
proba_mutation = 0.4  
elite_fraction = 0.25  
rapport_delta_mutation = 0.6  
alpha = epochs//3  
mutation_number = 1 

# -------- Affectation de variables utiles à l'algorithme ---------
population = genese(N)
default_individu = json.load(open("dna/table.json"))
max_fitness = [None for _ in range(epochs+1)]
mean_fitness = [None for _ in range(epochs+1)]
min_distance = [None for _ in range(epochs+1)]
mean_distance = [None for _ in range(epochs+1)]
variance_population = [None for _ in range(epochs+1)]

# ------------ Boucle d'évolution de la population ------------
for epoch in range(epochs + 1):
    # Reset du cache pour éviter de surcharger la mémoire vive
    fitness_cache.clear()
    # ---------- Evaluation des individus ----------
    fitness_values = [(individu, fitness_cached(sequence, individu, fonction_fitness)) for individu in population]
    
    # ---------- Statistiques affichées à chaque epoch ----------
    list_fitness = [f[0] for _, f in fitness_values]
    list_distance = [f[1] for _, f in fitness_values]
    best_idx = np.argmax(list_fitness)
    max_fitness[epoch] = list_fitness[best_idx]
    mean_fitness[epoch] = np.mean(list_fitness)
    min_distance[epoch] = list_distance[best_idx]
    mean_distance[epoch] = np.mean(list_distance)
    variance_population[epoch] = variance(population)
    angle_max = fitness_values[best_idx][1][2]
    print(
        f"Epoque : {epoch} --- "
        f"fitness max : {max_fitness[epoch]} --- "
        f"dist : {min_distance[epoch]} --- "
        f"var : {variance_population[epoch]} --- "
        f"fitness moy : {mean_fitness[epoch]} --- "
        f"dist moy : {mean_distance[epoch]} --- "
        f"angle max : {angle_max}"
    )

    # --------- Affectation de la bonne fonction de sélection ----------
    if selection == selection_hybride: #Sélection hybride prend des paramètres supplémentaires
        selectionnes = selection(
            population,
            sequence,
            elite_fraction,
            lambda s, i: fitness_cached(s, i, fonction_fitness)
        )
    else:
        selectionnes = selection(
            population,
            sequence,
            lambda s, i: fitness_cached(s, i, fonction_fitness)
        )

    # ---------- Croisement ----------
    enfants = croisement(selectionnes, default_individu)

    # ---------- Mutation ----------
    mutation(enfants, default_individu, proba_mutation, rapport_delta_mutation, mutation_number)
    
    # ---------- Nouvelle population ----------
    population = (selectionnes + enfants)[:N] # On s'assure que la population reste stable en nombre

    # ---------- Décroissance mutation ----------
    
    rapport_delta_mutation = 0.12 * np.exp(-epoch / alpha) + 0.01

# ---------- Affichage du meilleur plasmide obtenu ----------
best = max(population, key=lambda table: fonction_fitness(sequence, table))
traj = Traj3D()
traj.compute(sequence,best)
traj.draw()

# Création de la grille 2x2
fig, axs = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("Évolution des indicateurs de la population", fontsize=16)

# --- Graphique 1 : Max Fitness ---
axs[0, 0].plot(range(epochs+1), max_fitness, color='blue', linewidth=2)
axs[0, 0].set_title("Max Fitness")
axs[0, 0].set_xlabel("Epoch")
axs[0, 0].grid(True, linestyle='--')

# --- Graphique 2 : Mean Fitness ---
axs[0, 1].plot(range(epochs+1), mean_fitness, color='green', linewidth=2)
axs[0, 1].set_title("Mean Fitness")
axs[0, 1].set_xlabel("Epoch")
axs[0, 1].grid(True, linestyle='--')

# --- Graphique 3 : Distance min ---
axs[1, 0].plot(range(epochs+1), min_distance, color='red', linewidth=2)
axs[1, 0].set_title("Distance minimum")
axs[1, 0].set_xlabel("Epoch")
axs[1, 0].grid(True, linestyle='--')

# --- Graphique 4 : Variance Population ---
axs[1, 1].plot(range(epochs+1), variance_population, color='purple', linewidth=2)
axs[1, 1].set_title("Variance de la Population")
axs[1, 1].set_xlabel("Epoch")
axs[1, 1].grid(True, linestyle='--')

# Ajustement automatique des espacements
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

plt.show()