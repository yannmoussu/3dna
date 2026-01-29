"""
Comparaison de l'angle final selon la fonction de fitness utilisée
"""
from dna.genese import genese
from dna.selection import *
from dna.fitness import *
from dna.mutation import mutation
from dna.croisement import *
from dna.Traj3D import *
from dna.RotTable import RotTable
from dna.variance import *
import matplotlib.pyplot as plt
import numpy as np
import json

# ---------- Mémoïsation des valeurs de fitness ----------
fitness_cache = {}

def individu_key(individu):
    return tuple(
        v for rotations in individu.getTable().values()
        for v in rotations
    )

def fitness_cached(sequence, individu, fonction_fitness):
    key = individu_key(individu)
    if key not in fitness_cache:
        fitness_cache[key] = fonction_fitness(sequence, individu)
    return fitness_cache[key]

num_essais = 20
# ---------- Fonction pour exécuter un essai ----------
def run_evolution(sequence, default_individu, fonction_fitness, N=32, epochs=50):
    """
    Exécute l'algorithme génétique et retourne l'angle du meilleur individu
    """
    global fitness_cache
    fitness_cache.clear()
    
    population = genese(N)
    proba_mutation = 0.4
    elite_fraction = 0.25
    rapport_delta_mutation = 0.6
    alpha = epochs // 3
    mutation_number = 1
    
    for epoch in range(epochs + 1):
        fitness_cache.clear()
        
        # Évaluation
        fitness_values = [(individu, fitness_cached(sequence, individu, fonction_fitness)) 
                         for individu in population]
        
        # Sélection
        selectionnes = selection_hybride(
            population,
            sequence,
            elite_fraction,
            lambda s, i: fitness_cached(s, i, fonction_fitness)
        )
        
        # Croisement
        enfants = coupe_1(selectionnes, default_individu)
        
        # Mutation
        mutation(enfants, default_individu, proba_mutation, rapport_delta_mutation, mutation_number)
        rapport_delta_mutation = 0.12 * np.exp(-epoch / alpha) + 0.01
        
        # Nouvelle population
        population = (selectionnes + enfants)[:N]
    
    # Retourner l'angle du meilleur individu
    best = max(population, key=lambda table: fitness_cached(sequence, table, fonction_fitness))
    _, _, angle_max = fitness_cached(sequence, best, fonction_fitness)
    
    return angle_max

# ---------- Lecture de la séquence ----------
lineList = [line.rstrip('\n') for line in open('data/plasmid_8k.fasta')]
sequence = ''.join(lineList[1:])
sequence = sequence + sequence[0] + sequence[1]
default_individu = json.load(open("dna/table.json"))

# ---------- Paramètres de l'expérience ----------

fitness_functions = {
    'fitnessExp': fitnessExp,
    'fitnessDistAndAngle': fitnessDistAndAngle
}

# ---------- Exécution des essais ----------
results = {name: [] for name in fitness_functions.keys()}

for func_name, func in fitness_functions.items():
    print(f"\n{'='*60}")
    print(f"Exécution de {num_essais} essais avec {func_name}")
    print(f"{'='*60}")
    
    for essai in range(num_essais):
        print(f"\nEssai {essai + 1}/{num_essais}...")
        angle = run_evolution(sequence, default_individu, func)
        results[func_name].append(angle)
        print(f"Angle obtenu : {angle:.2f}°")

# ---------- Calcul des statistiques ----------
moyennes = {name: np.mean(angles) for name, angles in results.items()}
ecarts_types = {name: np.std(angles) for name, angles in results.items()}

print(f"\n{'='*60}")
print("RÉSULTATS")
print(f"{'='*60}")
for name in fitness_functions.keys():
    print(f"{name}:")
    print(f"  Moyenne: {moyennes[name]:.2f}°")
    print(f"  Écart-type: {ecarts_types[name]:.2f}°")
    print(f"  Min: {min(results[name]):.2f}°")
    print(f"  Max: {max(results[name]):.2f}°")

# ---------- Visualisation ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Graphique 1 : Diagramme en barres des moyennes
labels = list(fitness_functions.keys())
x_pos = np.arange(len(labels))
moyennes_list = [moyennes[name] for name in labels]
ecarts_types_list = [ecarts_types[name] for name in labels]

bars = ax1.bar(x_pos, moyennes_list, yerr=ecarts_types_list, 
               capsize=10, alpha=0.7, color=['blue', 'orange'])
ax1.set_ylabel('Angle moyen (degrés)', fontsize=12)
ax1.set_title(f'Angle final moyen selon la fonction de fitness\n({num_essais} essais)', 
              fontsize=14, fontweight='bold')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(['Sans score-angle', 'Avec score-angle'], fontsize=11)
ax1.grid(axis='y', linestyle='--', alpha=0.3)

# Ajout des valeurs sur les barres
for i, (v, e) in enumerate(zip(moyennes_list, ecarts_types_list)):
    ax1.text(i, v + e + 0.5, f'{v:.1f}°±{e:.1f}°', 
             ha='center', va='bottom', fontweight='bold')

# Graphique 2 : Boxplot pour voir la distribution
data_for_boxplot = [results[name] for name in labels]
bp = ax2.boxplot(data_for_boxplot, labels=['Sans score-angle', 'Avec score-angle'],
                 patch_artist=True)

# Coloration des boxplots
colors = ['blue', 'orange']
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

ax2.set_ylabel('Angle (degrés)', fontsize=12)
ax2.set_title(f'Distribution des angles finaux\n({num_essais} essais)', 
              fontsize=14, fontweight='bold')
ax2.grid(axis='y', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig('comparaison_fitness_angle.png', dpi=300, bbox_inches='tight')
plt.show()

# ---------- Affichage détaillé des résultats ----------
print(f"\n{'='*60}")
print("DONNÉES DÉTAILLÉES")
print(f"{'='*60}")
for name in fitness_functions.keys():
    print(f"\n{name}:")
    angles_sorted = sorted(results[name])
    print(f"  {angles_sorted}")