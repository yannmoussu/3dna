import numpy as np

def variance(population) :
    """Calcule un indicateur global de la diversité génétique de la population."""
    liste_xi = []
    for individu in population :
        # xi contiendra l'ensemble des angles (Twist et Wedge) de l'individu sous forme de vecteur plat
        xi = []
        for rotations in individu.getTable().values() :
            xi.append(rotations[0])
            xi.append(rotations[1])
        liste_xi.append(xi)
    # Conversion en matrice NumPy : lignes = individus, colonnes = angles (caractéristiques)
    data = np.array(liste_xi)
    # On calcule la variance pour chaque angle (axis=0) à travers toute la population
    # ddof=1 : calcule la variance échantillonnale (divise par N-1 au lieu de N)
    # .sum() : additionne les variances de chaque angle pour obtenir un indicateur global de diversité
    return np.var(data, axis=0, ddof=1).sum()
            