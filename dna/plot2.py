'''
Analyse comparative des méthodes de sélection et de croisement
Génère une heatmap : Sélection (X) × Croisement (Y) → Distance minimale
'''
from dna.genese import genese, individu
from dna.selection import *
from dna.mutation import mutation
from dna.croisement import *
from dna.fitness import *
from dna.RotTable import RotTable
from dna.Traj3D import Traj3D
import numpy as np
import matplotlib.pyplot as plt
import json
from random import sample

# Lecture de la séquence
lineList = [line.rstrip('\n') for line in open('data/plasmid_8k.fasta')]
sequence = ''.join(lineList[1:])

# ---------- Paramètres -----------
N = 32  # Taille de population
epochs = 60  # Nombre d'époques
nb_essais = 4  # Répétitions pour fiabilité statistique
elite_fraction = 0.5  # Pour selection_hybride
proba_mutation = 0.9  # Probabilité de mutation
mutation_number = 10  # Nombre de mutations
rapport_delta = 0.6  # Amplitude de mutation
fonction_fitness = fitnessDistAndAngle  # Fonction de fitness à utiliser
# ---------------------------------

# Définition des méthodes à tester
SELECTIONS = {
    'Elite': lambda tables, seq: selection_elite(tables, seq, fonction_fitness),
    'Roulette': lambda tables, seq: selection_rang_roulette(tables, seq, fonction_fitness),
    'Tournois': lambda tables, seq: selection_tournois(tables, seq, fonction_fitness),
    'Hybride': lambda tables, seq: selection_hybride(tables, seq, elite_fraction, fonction_fitness)
}

CROISEMENTS = {
    'Coupe 1 pt': coupe_1,
    'Coupe 2 pts': coupe_2,
    'Uniforme': croisement_uniforme,
    'Eugéniste': lambda liste, defaut: coupe_eugeniste(liste, defaut, sequence, fonction_fitness)
}

# Création de l'individu par défaut
default_individu = RotTable("dna/table.json").getTable()

# Matrices pour stocker les résultats
selection_names = list(SELECTIONS.keys())
croisement_names = list(CROISEMENTS.keys())

distance_min_matrix = np.zeros((len(croisement_names), len(selection_names)))
distance_finale_matrix = np.zeros((len(croisement_names), len(selection_names)))
fitness_max_matrix = np.zeros((len(croisement_names), len(selection_names)))
convergence_matrix = np.zeros((len(croisement_names), len(selection_names)))

# Stockage détaillé
all_results = {}

print("🧬 Analyse comparative : Sélection × Croisement")
print(f"Configuration: {len(selection_names)} sélections × {len(croisement_names)} croisements × {nb_essais} essais")
print(f"Population: {N}, Epochs: {epochs}\n")

# Boucle principale
for essai in range(nb_essais):
    print(f"\n{'='*70}")
    print(f"ESSAI {essai + 1}/{nb_essais}")
    print(f"{'='*70}")
    
    for i, (sel_name, selection_func) in enumerate(SELECTIONS.items()):
        print(f"\n--- Sélection: {sel_name} ---")
        
        for j, (crois_name, croisement_func) in enumerate(CROISEMENTS.items()):
            print(f"  Croisement: {crois_name}", end=" ... ")
            
            key = (sel_name, crois_name)
            if key not in all_results:
                all_results[key] = {
                    'distance_min': [],
                    'distance_finale': [],
                    'fitness_max': [],
                    'convergence': []
                }
            
            try:
                # Initialisation
                population = genese(N)
                min_distance_per_epoch = []
                max_fitness_per_epoch = []
                rapport_delta_local = rapport_delta
                
                for epoch in range(epochs + 1):
                    # 1. Sélection
                    selectionnes = selection_func(population, sequence)
                    
                    # 2. Reproduction
                    enfants = croisement_func(selectionnes, default_individu)
                    
                    # Vérifier que le croisement produit le bon nombre d'enfants
                    if len(enfants) != len(selectionnes):
                        print(f"⚠️ Croisement produit {len(enfants)} enfants au lieu de {len(selectionnes)}")
                        # Ajuster si nécessaire
                        if len(enfants) > len(selectionnes):
                            enfants = enfants[:len(selectionnes)]
                        else:
                            # Dupliquer aléatoirement
                            while len(enfants) < len(selectionnes):
                                enfants.append(np.random.choice(enfants))
                    
                    # 3. Mutation
                    mutation(enfants, default_individu, proba_mutation, rapport_delta_local, mutation_number)
                    rapport_delta_local *= 0.9
                    
                    # 4. Nouvelle population
                    population = selectionnes + enfants
                    
                    # 5. Métriques
                    list_fitness_distance = [fonction_fitness(sequence, ind) for ind in population]
                    list_fitness = [item[0] for item in list_fitness_distance]
                    list_distance = [item[1] for item in list_fitness_distance]
                    
                    min_distance_per_epoch.append(np.min(list_distance))
                    max_fitness_per_epoch.append(np.max(list_fitness))
                
                # Stocker les résultats
                distance_min = np.min(min_distance_per_epoch)
                distance_finale = min_distance_per_epoch[-1]
                fitness_max = np.max(max_fitness_per_epoch)
                
                # Convergence (époques pour atteindre 95% du max)
                threshold = 0.95 * fitness_max
                convergence_epoch = epochs + 1
                for ep, fit in enumerate(max_fitness_per_epoch):
                    if fit >= threshold:
                        convergence_epoch = ep
                        break
                
                distance_min_matrix[j, i] += distance_min
                distance_finale_matrix[j, i] += distance_finale
                fitness_max_matrix[j, i] += fitness_max
                convergence_matrix[j, i] += convergence_epoch
                
                all_results[key]['distance_min'].append(distance_min)
                all_results[key]['distance_finale'].append(distance_finale)
                all_results[key]['fitness_max'].append(fitness_max)
                all_results[key]['convergence'].append(convergence_epoch)
                
                print(f"✓ Distance min: {distance_min:.4f}, Fitness max: {fitness_max:.2f}")
                
            except Exception as e:
                print(f"❌ ERREUR: {str(e)}")
                # Valeurs par défaut en cas d'erreur
                distance_min_matrix[j, i] += 999
                distance_finale_matrix[j, i] += 999
                fitness_max_matrix[j, i] += 0
                convergence_matrix[j, i] += epochs + 1

# Calculer les moyennes
distance_min_matrix /= nb_essais
distance_finale_matrix /= nb_essais
fitness_max_matrix /= nb_essais
convergence_matrix /= nb_essais

# ========== CALCUL DES ÉCARTS-TYPES ==========
distance_min_std_matrix = np.zeros((len(croisement_names), len(selection_names)))
distance_finale_std_matrix = np.zeros((len(croisement_names), len(selection_names)))

for i, sel_name in enumerate(selection_names):
    for j, crois_name in enumerate(croisement_names):
        key = (sel_name, crois_name)
        if key in all_results and len(all_results[key]['distance_min']) > 0:
            distance_min_std_matrix[j, i] = np.std(all_results[key]['distance_min'])
            distance_finale_std_matrix[j, i] = np.std(all_results[key]['distance_finale'])

# ========== FONCTION POUR CRÉER LES HEATMAPS ==========
def create_heatmap_selection_croisement(data_matrix, title, filename, 
                                        cmap='RdYlGn', label='Valeur', 
                                        reverse_cmap=True, format_str='.4f',
                                        std_matrix=None):
    """Crée une heatmap Sélection × Croisement"""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    if reverse_cmap:
        cmap = cmap + '_r'
    
    # Préparer les données
    x_coords = []
    y_coords = []
    colors = []
    
    for i in range(len(croisement_names)):
        for j in range(len(selection_names)):
            x_coords.append(j)
            y_coords.append(i)
            colors.append(data_matrix[i, j])
    
    # Créer le scatter plot
    scatter = ax.scatter(x_coords, y_coords, c=colors, cmap=cmap,
                        edgecolor='black', linewidth=1.5, s=8000, marker='s')
    
    # Configurer les axes
    ax.set_xticks(range(len(selection_names)))
    ax.set_xticklabels(selection_names, fontsize=13, weight='bold', rotation=0)
    ax.set_yticks(range(len(croisement_names)))
    ax.set_yticklabels(croisement_names, fontsize=13, weight='bold')
    ax.set_xlabel('Méthode de Sélection', fontsize=15, weight='bold', labelpad=15)
    ax.set_ylabel('Méthode de Croisement', fontsize=15, weight='bold', labelpad=15)
    ax.set_title(f'{title}\n(moyenne sur {nb_essais} essais, {epochs} époques, {N} individus)',
                 fontsize=16, weight='bold', pad=20)
    
    # Limites
    ax.set_xlim(-0.5, len(selection_names) - 0.5)
    ax.set_ylim(-0.5, len(croisement_names) - 0.5)
    
    # Ajouter les valeurs avec écart-type si fourni
    for i in range(len(croisement_names)):
        for j in range(len(selection_names)):
            value = data_matrix[i, j]
            
            # Couleur du texte pour contraste
            color_val = (value - np.min(data_matrix)) / (np.max(data_matrix) - np.min(data_matrix) + 1e-10)
            text_color = 'white' if color_val > 0.5 else 'black'
            
            # Texte principal
            if std_matrix is not None:
                std_val = std_matrix[i, j]
                text = f'{value:{format_str}}\n±{std_val:.4f}'
                fontsize = 10
            else:
                text = f'{value:{format_str}}'
                fontsize = 12
            
            ax.text(j, i, text, ha="center", va="center",
                   color=text_color, fontsize=fontsize, weight='bold')
    
    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax, label=label, pad=0.02, fraction=0.046)
    cbar.ax.tick_params(labelsize=12)
    
    # Grille
    ax.grid(True, which='major', color='gray', linewidth=0.8, alpha=0.3)
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✅ Graphique sauvegardé: {filename}")
    plt.close()

# ========== GÉNÉRATION DES HEATMAPS ==========
print("\n" + "="*70)
print("GÉNÉRATION DES HEATMAPS")
print("="*70)

# 1. Distance minimale (LA PLUS IMPORTANTE)
create_heatmap_selection_croisement(
    distance_min_matrix,
    '🎯 DISTANCE MINIMALE : Comparaison Sélection × Croisement',
    'heatmap_selection_croisement_distance_min.png',
    cmap='RdYlGn',
    label='Distance minimale (plus bas = meilleur)',
    reverse_cmap=True,
    format_str='.3f',
    std_matrix=distance_min_std_matrix
)

# 2. Distance finale
create_heatmap_selection_croisement(
    distance_finale_matrix,
    'DISTANCE FINALE : Comparaison Sélection × Croisement',
    'heatmap_selection_croisement_distance_finale.png',
    cmap='RdYlGn',
    label='Distance finale',
    reverse_cmap=True,
    format_str='.3f',
    std_matrix=distance_finale_std_matrix
)

# 3. Stabilité (écart entre min et finale)
stability_matrix = distance_finale_matrix - distance_min_matrix
create_heatmap_selection_croisement(
    stability_matrix,
    'STABILITÉ : Écart distance finale - distance minimale',
    'heatmap_selection_croisement_stability.png',
    cmap='RdYlGn',
    label='Écart (plus bas = plus stable)',
    reverse_cmap=True,
    format_str='.3f'
)

# 4. Fitness maximale
create_heatmap_selection_croisement(
    fitness_max_matrix,
    'FITNESS MAXIMALE : Comparaison Sélection × Croisement',
    'heatmap_selection_croisement_fitness.png',
    cmap='YlOrRd',
    label='Fitness maximale (plus haut = meilleur)',
    reverse_cmap=False,
    format_str='.1f'
)

# 5. Convergence
create_heatmap_selection_croisement(
    convergence_matrix,
    'CONVERGENCE : Époques pour atteindre 95% du maximum',
    'heatmap_selection_croisement_convergence.png',
    cmap='RdYlGn',
    label='Époques (plus bas = plus rapide)',
    reverse_cmap=True,
    format_str='.1f'
)

# ========== ANALYSE STATISTIQUE ==========
print("\n" + "="*70)
print("ANALYSE STATISTIQUE DES RÉSULTATS")
print("="*70)

# Trouver les meilleures combinaisons
best_distance_idx = np.unravel_index(np.argmin(distance_min_matrix), distance_min_matrix.shape)
best_fitness_idx = np.unravel_index(np.argmax(fitness_max_matrix), fitness_max_matrix.shape)
best_convergence_idx = np.unravel_index(np.argmin(convergence_matrix), convergence_matrix.shape)
best_stability_idx = np.unravel_index(np.argmin(stability_matrix), stability_matrix.shape)

print("\n🏆 MEILLEURES COMBINAISONS\n")

print("1️⃣  MEILLEURE DISTANCE MINIMALE:")
print(f"   Sélection: {selection_names[best_distance_idx[1]]}")
print(f"   Croisement: {croisement_names[best_distance_idx[0]]}")
print(f"   Distance: {distance_min_matrix[best_distance_idx]:.6f}")
if best_distance_idx in [(i, j) for i in range(len(croisement_names)) for j in range(len(selection_names))]:
    std = distance_min_std_matrix[best_distance_idx]
    print(f"   Écart-type: ±{std:.6f}")

print("\n2️⃣  MEILLEURE FITNESS:")
print(f"   Sélection: {selection_names[best_fitness_idx[1]]}")
print(f"   Croisement: {croisement_names[best_fitness_idx[0]]}")
print(f"   Fitness: {fitness_max_matrix[best_fitness_idx]:.2f}")

print("\n3️⃣  CONVERGENCE LA PLUS RAPIDE:")
print(f"   Sélection: {selection_names[best_convergence_idx[1]]}")
print(f"   Croisement: {croisement_names[best_convergence_idx[0]]}")
print(f"   Époques: {convergence_matrix[best_convergence_idx]:.1f}")

print("\n4️⃣  MEILLEURE STABILITÉ:")
print(f"   Sélection: {selection_names[best_stability_idx[1]]}")
print(f"   Croisement: {croisement_names[best_stability_idx[0]]}")
print(f"   Écart: {stability_matrix[best_stability_idx]:.6f}")

# Comparaison par méthode
print("\n" + "="*70)
print("COMPARAISON PAR MÉTHODE DE SÉLECTION")
print("="*70)

for i, sel_name in enumerate(selection_names):
    distances = distance_min_matrix[:, i]
    print(f"\n{sel_name}:")
    print(f"  Distance moyenne: {np.mean(distances):.4f}")
    print(f"  Distance min: {np.min(distances):.4f}")
    print(f"  Distance max: {np.max(distances):.4f}")
    print(f"  Écart-type: {np.std(distances):.4f}")

print("\n" + "="*70)
print("COMPARAISON PAR MÉTHODE DE CROISEMENT")
print("="*70)

for j, crois_name in enumerate(croisement_names):
    distances = distance_min_matrix[j, :]
    print(f"\n{crois_name}:")
    print(f"  Distance moyenne: {np.mean(distances):.4f}")
    print(f"  Distance min: {np.min(distances):.4f}")
    print(f"  Distance max: {np.max(distances):.4f}")
    print(f"  Écart-type: {np.std(distances):.4f}")

# ========== SAUVEGARDE DES RÉSULTATS ==========
results_dict = {
    'configuration': {
        'N': N,
        'epochs': epochs,
        'nb_essais': nb_essais,
        'proba_mutation': proba_mutation,
        'mutation_number': mutation_number,
        'selections': selection_names,
        'croisements': croisement_names
    },
    'matrices': {
        'distance_min': distance_min_matrix.tolist(),
        'distance_finale': distance_finale_matrix.tolist(),
        'stability': stability_matrix.tolist(),
        'fitness_max': fitness_max_matrix.tolist(),
        'convergence': convergence_matrix.tolist()
    },
    'best_combinations': {
        'distance_min': {
            'selection': selection_names[best_distance_idx[1]],
            'croisement': croisement_names[best_distance_idx[0]],
            'value': float(distance_min_matrix[best_distance_idx])
        },
        'fitness_max': {
            'selection': selection_names[best_fitness_idx[1]],
            'croisement': croisement_names[best_fitness_idx[0]],
            'value': float(fitness_max_matrix[best_fitness_idx])
        }
    }
}

with open("data/resultats_selection_croisement.json", "w") as f:
    json.dump(results_dict, f, indent=2)

print(f"   {selection_names[best_distance_idx[1]]} + {croisement_names[best_distance_idx[0]]}")
print(f"   Distance: {distance_min_matrix[best_distance_idx]:.6f}")