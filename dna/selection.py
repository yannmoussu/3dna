from dna.fitness import *
import random
import numpy as np
 

# Entrée: une liste de N tables de rotations (dict), une séquence ADN
# Sortie: les N/2 meilleures selon une sélection


def selection_elite(population,sequence,fonction_fitness=fitness):
    """Effectue une sélection des N//2 meilleurs individus au sens de la fitness"""
    # On trie la population selon son score (ordre croissant ici)
    sorted_list=sorted(population, key=lambda table: fonction_fitness(sequence,table)[0])
    # On renvoie la moitié supérieure :
    N=len(population)
    return sorted_list[N//2:]


def selection_rang_roulette(population,sequence,fonction_fitness=fitness):
    """Effectue une sélection par roulette avec des surfaces pondérées par les rangs des individus au sens de la fitness"""
    # On trie la population selon son score (ordre décroissant ici)
    sorted_list=sorted(population, key=lambda table: -1*fonction_fitness(sequence,table)[0])
    # Fonction de répartition retenue
    def f(x,n):
        a=n/350
        inflexion=n/2
        return 1 / (1 + np.exp(a * (x - inflexion)))
    # Calcul de la distribution
    N=len(population)
    distribution = np.array([f(k,N) for k in range(N)])
    distribution = 1/np.sum(distribution) * distribution # Renormalisation
    # Tirages:
    selection = np.random.choice(sorted_list, size=N//2,p=distribution,replace=False)
    # On revient à une liste (sinon, bugs lors des concaténations dans main)
    return selection.tolist()


def selection_tournois(tables,sequence,fonction_fitness=fitness):
    """Effectue une sélection par tournois.
    La population est coupée en deux listes. Chaque individu d'une liste
    combat un individu de l'autre liste. Le gagnant passe à la génération suivante.
    Probabilité de victoire du plus faible: p = 1 / (2 + écart_de_rang / N)
    où N est le nombre total d'individus."""
    N=len(tables)
    middle=N//2 #La population est coupée en deux listes qui s'affrontent
    selected_tables=[]
    for i in range(middle):
        table1=tables[i]
        table2=tables[i+middle] 
        fitness1=fonction_fitness(sequence,table1)[0]
        fitness2=fonction_fitness(sequence,table2)[0]
        if fitness1==fitness2: #En cas d'égalité, tirage au sort
            n=random.random()
            if n<0.5:
                winner=table1
            else:
                winner=table2
        else: 
            if fitness1<fitness2: #sinon, on identifie le plus faible et le plus fort
                weaker, stronger = table1, table2
            else:
                weaker, stronger = table2, table1
            p=1/(100 + abs(fitness1-fitness2)) #Probabilité de victoire du plus faible
            if random.random()<p: 
                winner=weaker
            else:
                winner=stronger
        selected_tables.append(winner) #Ajout du gagnant à la liste des sélectionnés
    return selected_tables

def selection_hybride(tables, sequence, elite_fraction, fonction_fitness=fitness):
    """
    Sélection hybride :
    - elite_fraction = 1 -> Sélection élitiste pure (N/2 meilleurs)
    - elite_fraction = 0 -> Sélection par tournoi pure (N/2 issus des tournois)
    """
    N = len(tables)
    target_size = N // 2
    # L'élite est une fraction de la taille cible N/2
    elite_count = int(target_size * elite_fraction)
    # On trie (du moins bon au meilleur)
    sorted_tables = sorted(tables, key=lambda table: fonction_fitness(sequence, table)[0])
    # On récupère les élites (les 'elite_count' derniers de la liste triée)
    if elite_count > 0:
        elite_tables = sorted_tables[-elite_count:]
    else:
        elite_tables = []
    # Le reste de la population pour les tournois
    # On exclut les élites pour ne pas les sélectionner deux fois
    remaining_tables = sorted_tables[:-elite_count] if elite_count > 0 else sorted_tables
    # On complète avec le tournoi pour atteindre target_size
    needed_from_tournois = target_size - elite_count
    if needed_from_tournois > 0:
        # On lance les tournois sur le reste
        tournois_candidates = selection_tournois(remaining_tables, sequence)
        # On prend les meilleurs parmi les vainqueurs de tournois
        # On trie à nouveau car selection_tournois peut renvoyer les individus dans le désordre
        tournois_tables = sorted(tournois_candidates, key=lambda table: fonction_fitness(sequence, table)[0])[-needed_from_tournois:]
    else:
        tournois_tables = []
    return elite_tables + tournois_tables

def selection_score_roulette(tables, sequence, fonction_fitness=fitness):
    """Effectue une sélection par roulette avec des surfaces pondérées par les fitness des individus"""
    N = len(tables)
    # Calcul des fitness
    scores = [fonction_fitness(sequence, table)[0] for table in tables]
    # Transformation en array numpy pour les calculs vectoriels
    distribution = np.array(scores)
    # Sécurité : si tous les scores sont nuls, on force une distribution uniforme
    somme_scores = np.sum(distribution)
    if somme_scores == 0:
        distribution = np.ones(N) / N
    else:
        # Normalisation pour que la somme des probabilités égale 1
        distribution = distribution / somme_scores
    # Tirage aléatoire pondéré
    # On tire les indices pour éviter les erreurs de comparaison d'objets
    indices_choisis = np.random.choice(range(N), size=N//2, p=distribution, replace=False)
    # Reconstruction de la liste d'objets
    selection = [tables[i] for i in indices_choisis]
    return selection