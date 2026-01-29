import random
from dna.RotTable import RotTable
from json import load as json_load
import numpy as np

def mutation(liste_indiv, default_individu, proba_mutation, rapport_delta, mutation_nbr):
    """Algorithme qui réalise les mutations sur une population"""
    for indiv in liste_indiv:
        if random.random() > proba_mutation: # L'individu subit-il une mutation ? non => on saute le tour de boucle
            continue
        table_indiv = indiv.getTable()
        for _ in range(mutation_nbr): # Combien de mutations effectuer par individus ? Celle choisie avec mutation_nbr
            # Sélection aléatoire d'un dinucléotide et du type d'angle (0: Twist, 1: Wedge)
            key = random.choice(list(table_indiv.keys()))
            rota = random.randint(0, 1)
            # La nouvelle valeur de rotation est centrée sur celle de l'individu par défaut,
            # et dans un intervalle qui dépend de l'écart-type par défaut et du rapport_delta (qui diminue au cours des epochs)
            centre = table_indiv[key][rota]
            sigma = default_individu[key][rota + 3] * rapport_delta
            value = random.gauss(centre, sigma)
            # On vérifie que l'on ne sort pas des intervalles autorisés et si c'est le cas on sature
            min_val = default_individu[key][rota] - default_individu[key][rota + 3]
            max_val = default_individu[key][rota] + default_individu[key][rota + 3]
            value = max(min_val, min(max_val, value))
            # Affectation de la nouvelle valeur
            if rota == 0:
                indiv.setTwist(key, value)
            else:
                indiv.setWedge(key, value)
    return