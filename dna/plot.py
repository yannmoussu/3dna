'''
Fichier principal avec analyses statistiques avancées
Inclut : taux de convergence, variance, diversité génétique, analyse de puissance ET DISTANCES
'''
from dna.genese import genese
from dna.selection import *
from dna.mutation import mutation
from dna.croisement import *
from dna.Traj3D import *
import numpy as np
from dna.fitness import *
import matplotlib.pyplot as plt
import json
from dna.variance import variance

fitness_cache = {}

def individu_key(individu):
    """
    Transforme un individu (RotTable) en clé hashable
    """
    return tuple(
        v for rotations in individu.getTable().values()
        for v in rotations
    )

def fitness_cached(sequence, individu, fonction_fitness):
    key = individu_key(individu)
    if key not in fitness_cache:
        fitness_cache[key] = fonction_fitness(sequence, individu)
    return fitness_cache[key]


lineList = [line.rstrip('\n') for line in open('data/plasmid_8k.fasta')]

sequence = ''.join(lineList[1:])
sequence=sequence+sequence[0]+sequence[1]
# ---------- Paramètres -----------
N = 32
epochs = 50 # Augmenté pour voir la convergence
selection = selection_tournois
croisement = coupe_eugeniste
elite_fraction = 0.5
fonction_fitness=fitnessExp
nb_essais = 4
rapport_delta = 0.6
# ---------------------------------

# Paramètres à tester
probas_mutation = [0.1, 0.3, 0.5, 0.7, 0.9]
mutations_numbers = list(range(1, 10, 2))

# Matrices pour stocker les résultats
fitness_finale_matrix = np.zeros((len(mutations_numbers), len(probas_mutation)))
fitness_max_matrix = np.zeros((len(mutations_numbers), len(probas_mutation)))
distance_min_matrix = np.zeros((len(mutations_numbers), len(probas_mutation)))
distance_finale_matrix = np.zeros((len(mutations_numbers), len(probas_mutation)))

# NOUVELLES MATRICES pour analyses statistiques
convergence_rate_matrix = np.zeros((len(mutations_numbers), len(probas_mutation)))
variance_matrix = np.zeros((len(mutations_numbers), len(probas_mutation)))
diversity_matrix = np.zeros((len(mutations_numbers), len(probas_mutation)))

# Stockage détaillé pour analyse de puissance
all_fitness_results = {}  # Structure: {(mut_num, proba): [essai1, essai2, ...]}
all_epoch_fitness = {}    # Structure: {(mut_num, proba): [[epoch0, epoch1, ...], ...]}
all_distance_results = {}  # Structure: {(mut_num, proba): [essai1, essai2, ...]}

# Créer un individu par défaut
population_init = genese(N)
default_individu = RotTable("dna/table.json").getTable()

print("🧬 Démarrage de l'analyse paramétrique complète")
print(f"Configuration: {len(probas_mutation)} probas × {len(mutations_numbers)} nb_mutations × {nb_essais} essais")
print(f"Total de configurations: {len(probas_mutation) * len(mutations_numbers) * nb_essais}")
print(f"Epochs par configuration: {epochs}\n")

# Boucle principale sur les essais
for essai in range(nb_essais):
    print(f"\n{'='*70}")
    print(f"ESSAI {essai + 1}/{nb_essais}")
    print(f"{'='*70}")
    
    for i, proba_mutation in enumerate(probas_mutation):
        print(f"\n--- Probabilité de mutation p = {proba_mutation} ---")
        
        for j, mutation_number in enumerate(mutations_numbers):
            print(f"  Nombre de mutations: {mutation_number}", end=" ... ")
            
            key = (j, i)  # (index mutation_number, index proba)
            
            # Initialisation des structures de stockage
            if key not in all_fitness_results:
                all_fitness_results[key] = []
                all_epoch_fitness[key] = []
                all_distance_results[key] = []
            
            # Réinitialiser la population
            population = genese(N)
            max_fitness_per_epoch = []
            min_distance_per_epoch = []
            diversity_per_epoch = []
            rapport_delta_local = rapport_delta
            
            for epoch in range(epochs + 1):
                fitness_cache.clear()
                # 1. Sélection
                
                if selection == selection_hybride:
                    selectionnes = selection(population, sequence, elite_fraction, lambda s, i: fitness_cached(s, i, fonction_fitness))
                else:
                    selectionnes = selection(population, sequence,lambda s, i: fitness_cached(s, i, fonction_fitness))

                # 2. Reproduction
                if croisement == coupe_eugeniste :
                    enfants = croisement(selectionnes, default_individu, sequence, fonction_fitness)
                else :
                    enfants = croisement(selectionnes, default_individu)
                
                # 3. Mutation
                mutation(enfants, default_individu, proba_mutation, rapport_delta_local, mutation_number)
                rapport_delta_local *= 0.9
                
                # 4. Nouvelle population
                population = selectionnes + enfants

                # 5. Métriques - fitness retourne maintenant (score, distance)
                list_fitness_distance = [fitness_cached(sequence, population[k],fonction_fitness) for k in range(N)]
                list_fitness = [list_fitness_distance[i][0] for i in range(N)]
                list_distance = [list_fitness_distance[i][1] for i in range(N)]
                
                max_fitness_per_epoch.append(np.max(list_fitness))
                min_distance_per_epoch.append(np.min(list_distance))
                
                # Calculer la diversité génétique
                diversity = variance(population)
                diversity_per_epoch.append(diversity)
            
            # Stocker les résultats de cet essai
            fitness_finale = max_fitness_per_epoch[-1]
            fitness_max = np.max(max_fitness_per_epoch)
            distance_min = np.min(min_distance_per_epoch)
            distance_finale = min_distance_per_epoch[-1]
            
            fitness_finale_matrix[j, i] += fitness_finale
            fitness_max_matrix[j, i] += fitness_max
            distance_min_matrix[j, i] += distance_min
            distance_finale_matrix[j, i] += distance_finale
            
            all_fitness_results[key].append(fitness_finale)
            all_epoch_fitness[key].append(max_fitness_per_epoch)
            all_distance_results[key].append(distance_min)
            
            # Calculer le taux de convergence (nombre d'époques pour atteindre 95% du max)
            threshold = 0.95 * fitness_max
            convergence_epoch = epochs + 1  # Par défaut, si jamais atteint
            for ep, fit in enumerate(max_fitness_per_epoch):
                if fit >= threshold:
                    convergence_epoch = ep
                    break
            convergence_rate_matrix[j, i] += convergence_epoch
            
            # Calculer la variance sur toutes les époques
            variance_across_epochs = np.var(max_fitness_per_epoch)
            variance_matrix[j, i] += variance_across_epochs
            
            # Diversité génétique moyenne
            avg_diversity = np.mean(diversity_per_epoch)
            diversity_matrix[j, i] += avg_diversity
            
            print(f"Fitness: {fitness_finale:.2f}, Distance min: {distance_min:.4f}, Distance finale: {distance_finale:.4f}")
    
    # Sauvegarder les données intermédiaires
    with open(f"data/data_essai{essai}.json", "w") as f:
        json.dump({
            'fitness_finale': fitness_finale_matrix.tolist(),
            'distance_min': distance_min_matrix.tolist(),
            'distance_finale': distance_finale_matrix.tolist()
        }, f, indent=2)

# Calculer les moyennes
fitness_finale_matrix /= nb_essais
fitness_max_matrix /= nb_essais
distance_min_matrix /= nb_essais
distance_finale_matrix /= nb_essais
convergence_rate_matrix /= nb_essais
variance_matrix /= nb_essais
diversity_matrix /= nb_essais

# ========== ANALYSE DE PUISSANCE STATISTIQUE ==========
print("\n" + "="*70)
print("ANALYSE DE PUISSANCE STATISTIQUE")
print("="*70)

# Calculer l'écart-type global des résultats
all_values_fitness = []
all_values_distance = []
for key in all_fitness_results:
    all_values_fitness.extend(all_fitness_results[key])
    all_values_distance.extend(all_distance_results[key])

global_std_fitness = np.std(all_values_fitness)
global_mean_fitness = np.mean(all_values_fitness)
global_std_distance = np.std(all_values_distance)
global_mean_distance = np.mean(all_values_distance)

print(f"\nStatistiques globales FITNESS:")
print(f"  Moyenne fitness: {global_mean_fitness:.4f}")
print(f"  Écart-type: {global_std_fitness:.4f}")
print(f"  Coefficient de variation: {(global_std_fitness/global_mean_fitness)*100:.2f}%")

print(f"\nStatistiques globales DISTANCE:")
print(f"  Moyenne distance: {global_mean_distance:.4f}")
print(f"  Écart-type: {global_std_distance:.4f}")
print(f"  Distance minimale observée: {np.min(all_values_distance):.6f}")
print(f"  Distance maximale observée: {np.max(all_values_distance):.4f}")

# ========== FONCTION HELPER POUR CRÉER LES HEATMAPS ==========
def create_heatmap(data_matrix, title, filename, cmap='YlOrRd', label='Valeur', 
                   reverse_cmap=False, vmin=None, vmax=None, format_str='.2f'):
    """Crée une heatmap avec style cohérent"""
    fig, ax = plt.subplots(figsize=(14, 9))
    
    if reverse_cmap:
        cmap = cmap + '_r'
    
    # Préparer les données pour scatter
    x_coords = []
    y_coords = []
    colors = []
    
    for i in range(len(mutations_numbers)):
        for j in range(len(probas_mutation)):
            x_coords.append(j)
            y_coords.append(i)
            colors.append(data_matrix[i, j])
    
    # Créer le scatter plot
    scatter = ax.scatter(x_coords, y_coords, c=colors, cmap=cmap, 
                        edgecolor='black', linewidth=0.5, s=3000, marker='s',
                        vmin=vmin, vmax=vmax)
    
    # Configurer les axes
    ax.set_xticks(range(len(probas_mutation)))
    ax.set_xticklabels([f"{p:.1f}" for p in probas_mutation], fontsize=11)
    ax.set_yticks(range(len(mutations_numbers)))
    ax.set_yticklabels(mutations_numbers, fontsize=11)
    ax.set_xlabel('Probabilité de mutation', fontsize=13, weight='bold')
    ax.set_ylabel('Nombre de rotations modifiées par mutation', fontsize=13, weight='bold')
    ax.set_title(f'{title}\n(moyenne sur {nb_essais} essais, {epochs} époques, {N} individus)', 
                 fontsize=15, weight='bold', pad=20)
    
    # Limites
    ax.set_xlim(-0.5, len(probas_mutation) - 0.5)
    ax.set_ylim(-0.5, len(mutations_numbers) - 0.5)
    
    # Ajouter les valeurs
    for i in range(len(mutations_numbers)):
        for j in range(len(probas_mutation)):
            value = data_matrix[i, j]
            # Choisir la couleur du texte pour contraste
            color_val = (value - np.min(data_matrix)) / (np.max(data_matrix) - np.min(data_matrix))
            text_color = 'white' if color_val > 0.5 else 'black'
            
            ax.text(j, i, f'{value:{format_str}}',
                   ha="center", va="center", color=text_color, 
                   fontsize=8, weight='bold')
    
    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax, label=label, pad=0.02)
    cbar.ax.tick_params(labelsize=11)
    
    # Grille
    ax.grid(True, which='major', color='gray', linewidth=0.5, alpha=0.2)
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✅ Graphique sauvegardé: {filename}")
    plt.close()

# ========== GRAPHIQUES DES DISTANCES (NOUVEAUX !) ==========
print("\n" + "="*70)
print("GÉNÉRATION DES HEATMAPS")
print("="*70)

# 1. DISTANCE MINIMALE (la plus importante !)
create_heatmap(distance_min_matrix,
               '🎯 DISTANCE MINIMALE atteinte (toutes époques)',
               'heatmap_distance_min.png',
               cmap='RdYlGn',  # Rouge = mauvais, Vert = bon
               label='Distance minimale (plus bas = meilleur)',
               reverse_cmap=True,  # Inverser pour que vert = bas
               format_str='.4f')

# 2. DISTANCE FINALE
create_heatmap(distance_finale_matrix,
               'DISTANCE FINALE (après toutes les époques)',
               'heatmap_distance_finale.png',
               cmap='RdYlGn',
               label='Distance finale',
               reverse_cmap=True,
               format_str='.4f')

# 3. Écart entre distance minimale et finale (stabilité)
distance_stability_matrix = distance_finale_matrix - distance_min_matrix
create_heatmap(distance_stability_matrix,
               'STABILITÉ : Écart entre distance minimale et finale',
               'heatmap_distance_stability.png',
               cmap='RdYlGn',
               label='Écart (plus bas = plus stable)',
               reverse_cmap=True,
               format_str='.4f')

# ========== GRAPHIQUES FITNESS (ORIGINAUX) ==========
create_heatmap(fitness_finale_matrix, 
               f'Fitness FINALE',
               'heatmap_fitness_finale.png',
               cmap='YlOrRd',
               label='Fitness finale moyenne',
               format_str='.2f')

create_heatmap(fitness_max_matrix,
               'Fitness MAXIMALE atteinte',
               'heatmap_fitness_max.png',
               cmap='YlOrRd',
               label='Fitness maximale moyenne',
               format_str='.2f')

fitness_loss_matrix = fitness_max_matrix - fitness_finale_matrix
create_heatmap(fitness_loss_matrix,
               'Perte de fitness entre maximum et finale',
               'heatmap_fitness_loss.png',
               cmap='RdYlGn',
               label='Perte de fitness (plus bas = meilleur)',
               reverse_cmap=True,
               format_str='.2f')

# ========== GRAPHIQUES STATISTIQUES ==========

# 1. TAUX DE CONVERGENCE
create_heatmap(convergence_rate_matrix,
               'Taux de convergence : époques pour atteindre 95% du maximum',
               'heatmap_convergence_rate.png',
               cmap='RdYlGn',
               label='Époques nécessaires (plus bas = plus rapide)',
               reverse_cmap=True,
               format_str='.1f')

# 2. VARIANCE
create_heatmap(variance_matrix,
               'Variance de la fitness sur l\'ensemble des époques',
               'heatmap_variance.png',
               cmap='RdYlGn',
               label='Variance (plus bas = plus stable)',
               reverse_cmap=True,
               format_str='.2f')

# 3. DIVERSITÉ GÉNÉTIQUE
create_heatmap(diversity_matrix,
               'Diversité génétique moyenne de la population',
               'heatmap_diversity.png',
               cmap='viridis',
               label='Indice de diversité',
               format_str='.4f')

# ========== STATISTIQUES FINALES ==========
print("\n" + "="*70)
print("ANALYSE DES RÉSULTATS")
print("="*70)

print("\n========== 🎯 RÉSULTATS - DISTANCES (OBJECTIF PRINCIPAL) ==========")
best_distance_min_idx = np.unravel_index(np.argmin(distance_min_matrix), distance_min_matrix.shape)
best_distance_finale_idx = np.unravel_index(np.argmin(distance_finale_matrix), distance_finale_matrix.shape)
best_stability_idx = np.unravel_index(np.argmin(distance_stability_matrix), distance_stability_matrix.shape)

print(f"Distance minimale globale: {np.min(distance_min_matrix):.6f}")
print(f"  → Meilleurs paramètres: proba={probas_mutation[best_distance_min_idx[1]]:.1f}, "
      f"nb_mutations={mutations_numbers[best_distance_min_idx[0]]}")

print(f"\nDistance finale minimale: {np.min(distance_finale_matrix):.6f}")
print(f"  → Meilleurs paramètres: proba={probas_mutation[best_distance_finale_idx[1]]:.1f}, "
      f"nb_mutations={mutations_numbers[best_distance_finale_idx[0]]}")

print(f"\nMeilleure stabilité (écart min-finale): {np.min(distance_stability_matrix):.6f}")
print(f"  → Meilleurs paramètres: proba={probas_mutation[best_stability_idx[1]]:.1f}, "
      f"nb_mutations={mutations_numbers[best_stability_idx[0]]}")

print("\n========== RÉSULTATS - FITNESS ==========")
best_fitness_finale_idx = np.unravel_index(np.argmax(fitness_finale_matrix), fitness_finale_matrix.shape)
best_fitness_max_idx = np.unravel_index(np.argmax(fitness_max_matrix), fitness_max_matrix.shape)

print(f"Fitness finale maximale: {np.max(fitness_finale_matrix):.2f}")
print(f"  → Meilleurs paramètres: proba={probas_mutation[best_fitness_finale_idx[1]]:.1f}, "
      f"nb_mutations={mutations_numbers[best_fitness_finale_idx[0]]}")

print(f"\nFitness maximale atteinte: {np.max(fitness_max_matrix):.2f}")
print(f"  → Meilleurs paramètres: proba={probas_mutation[best_fitness_max_idx[1]]:.1f}, "
      f"nb_mutations={mutations_numbers[best_fitness_max_idx[0]]}")

print("\n========== RÉSULTATS - CONVERGENCE ==========")
best_convergence_idx = np.unravel_index(np.argmin(convergence_rate_matrix), convergence_rate_matrix.shape)
print(f"Convergence la plus rapide: {np.min(convergence_rate_matrix):.2f} époques")
print(f"  → Meilleurs paramètres: proba={probas_mutation[best_convergence_idx[1]]:.1f}, "
      f"nb_mutations={mutations_numbers[best_convergence_idx[0]]}")

print(f"\nConvergence la plus lente: {np.max(convergence_rate_matrix):.2f} époques")

print("\n========== RÉSULTATS - VARIANCE ==========")
best_variance_idx = np.unravel_index(np.argmin(variance_matrix), variance_matrix.shape)
print(f"Variance minimale (plus stable): {np.min(variance_matrix):.4f}")
print(f"  → Meilleurs paramètres: proba={probas_mutation[best_variance_idx[1]]:.1f}, "
      f"nb_mutations={mutations_numbers[best_variance_idx[0]]}")

print("\n========== RÉSULTATS - DIVERSITÉ GÉNÉTIQUE ==========")
best_diversity_idx = np.unravel_index(np.argmax(diversity_matrix), diversity_matrix.shape)
print(f"Diversité maximale: {np.max(diversity_matrix):.4f}")
print(f"  → Meilleurs paramètres: proba={probas_mutation[best_diversity_idx[1]]:.1f}, "
      f"nb_mutations={mutations_numbers[best_diversity_idx[0]]}")

# ========== TRACER LA MEILLEURE TRAJECTOIRE ==========
print("\n" + "="*70)
print("GÉNÉRATION DE LA MEILLEURE TRAJECTOIRE 3D")
print("="*70)

# Utiliser les paramètres qui donnent la distance minimale
population = genese(N)
best_proba = probas_mutation[best_distance_min_idx[1]]
best_nb_mut = mutations_numbers[best_distance_min_idx[0]]

print(f"Paramètres utilisés: proba={best_proba:.1f}, nb_mutations={best_nb_mut}")

for epoch in range(epochs + 1):
    if selection == selection_hybride:
        selectionnes = selection(population, sequence, elite_fraction)
    else:
        selectionnes = selection(population, sequence)
    enfants = croisement(selectionnes, default_individu)
    mutation(enfants, default_individu, best_proba, rapport_delta, best_nb_mut)
    population = selectionnes + enfants

# Trouver le meilleur individu (distance minimale)
best_individu = min(population, key=lambda table: fonction_fitness(sequence, table)[1])
best_fitness_score, best_distance = fonction_fitness(sequence, best_individu)

print(f"Meilleur individu trouvé:")
print(f"  Fitness: {best_fitness_score:.2f}")
print(f"  Distance: {best_distance:.6f}")

traj = Traj3D()
traj.compute(sequence, best_individu)
traj.draw()

# ========== RÉSUMÉ FINAL DES RECOMMANDATIONS ==========
print("\n" + "="*70)
print("🏆 RÉSUMÉ DES RECOMMANDATIONS")
print("="*70)

print(f"\n1️⃣  Pour la MEILLEURE DISTANCE (objectif principal):")
print(f"   → proba={probas_mutation[best_distance_min_idx[1]]:.1f}, "
      f"nb_mutations={mutations_numbers[best_distance_min_idx[0]]}")
print(f"   → Distance minimale: {distance_min_matrix[best_distance_min_idx]:.6f}")

print(f"\n2️⃣  Pour la meilleure fitness finale:")
print(f"   → proba={probas_mutation[best_fitness_finale_idx[1]]:.1f}, "
      f"nb_mutations={mutations_numbers[best_fitness_finale_idx[0]]}")
print(f"   → Fitness: {fitness_finale_matrix[best_fitness_finale_idx]:.2f}")

print(f"\n3️⃣  Pour la convergence la plus rapide:")
print(f"   → proba={probas_mutation[best_convergence_idx[1]]:.1f}, "
      f"nb_mutations={mutations_numbers[best_convergence_idx[0]]}")
print(f"   → Convergence: {convergence_rate_matrix[best_convergence_idx]:.2f} époques")

print(f"\n4️⃣  Pour la plus grande stabilité:")
print(f"   → proba={probas_mutation[best_variance_idx[1]]:.1f}, "
      f"nb_mutations={mutations_numbers[best_variance_idx[0]]}")
print(f"   → Variance: {variance_matrix[best_variance_idx]:.4f}")

print(f"\n5️⃣  Pour la meilleure diversité génétique:")
print(f"   → proba={probas_mutation[best_diversity_idx[1]]:.1f}, "
      f"nb_mutations={mutations_numbers[best_diversity_idx[0]]}")
print(f"   → Diversité: {diversity_matrix[best_diversity_idx]:.4f}")

# Sauvegarder toutes les matrices
print("\n" + "="*70)
print("SAUVEGARDE DES DONNÉES")
print("="*70)

all_results = {
    'configuration': {
        'N': N,
        'epochs': epochs,
        'nb_essais': nb_essais,
        'probas_mutation': probas_mutation,
        'mutations_numbers': mutations_numbers
    },
    'matrices': {
        'distance_min': distance_min_matrix.tolist(),
        'distance_finale': distance_finale_matrix.tolist(),
        'distance_stability': distance_stability_matrix.tolist(),
        'fitness_finale': fitness_finale_matrix.tolist(),
        'fitness_max': fitness_max_matrix.tolist(),
        'convergence_rate': convergence_rate_matrix.tolist(),
        'variance': variance_matrix.tolist(),
        'diversity': diversity_matrix.tolist()
    },
    'best_params': {
        'distance_min': {
            'proba': probas_mutation[best_distance_min_idx[1]],
            'nb_mutations': mutations_numbers[best_distance_min_idx[0]],
            'value': float(distance_min_matrix[best_distance_min_idx])
        },
        'fitness_finale': {
            'proba': probas_mutation[best_fitness_finale_idx[1]],
            'nb_mutations': mutations_numbers[best_fitness_finale_idx[0]],
            'value': float(fitness_finale_matrix[best_fitness_finale_idx])
        },
        'convergence': {
            'proba': probas_mutation[best_convergence_idx[1]],
            'nb_mutations': mutations_numbers[best_convergence_idx[0]],
            'value': float(convergence_rate_matrix[best_convergence_idx])
        }
    }
}

with open("data/resultats_complets.json", "w") as f:
    json.dump(all_results, f, indent=2)

print("✅ Toutes les données sauvegardées dans: data/resultats_complets.json")
print("\n✅ Analyse terminée avec succès !")