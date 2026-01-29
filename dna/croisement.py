from dna.RotTable import RotTable
from random import randint, sample
from dna.genese import individu
import numpy as np
from dna.fitness import *

def coupe_1(liste_indiv, default_individu):
    """Réalise le croisement de deux individus parents avec une coupe en un point """
    # On mélange la liste des individus pour éviter tout biais de sélection
    liste_indiv = liste_indiv.copy()
    np.random.shuffle(liste_indiv)
    # On initialise la liste des enfants
    n = len(liste_indiv)
    liste_enfant = []
    # On calcule chaque enfant à partir de deux parents choisis (deux parents donnent deux enfants)
    for i in range(0, n, 2):
        # On choisit les deux parents
        parent_a = liste_indiv[i]
        parent_b = liste_indiv[i+1]
        tab_a = parent_a.getTable()
        tab_b = parent_b.getTable()
        # On choisit où couper le chromosome
        k = randint(1, len(tab_a) - 1)
        # On initialise les enfants
        tab_c = {}
        tab_d = {}
        # On calcule les chromosomes de chaque enfant
        for j, key in enumerate(sorted(tab_a.keys())):
            if j < k:
                tab_c[key] = tab_a[key]
                tab_d[key] = tab_b[key]
            else:
                tab_c[key]=tab_b[key]
                tab_d[key]=tab_a[key]
            j+=1
        # On associe les chromosomes calculés à des instances d'individus enfants
        enfant_c=individu()
        enfant_d=individu()
        for dinucleotide in default_individu:
            enfant_c.setTwist(dinucleotide, tab_c[dinucleotide][0])
            enfant_d.setTwist(dinucleotide, tab_d[dinucleotide][0])
            enfant_c.setWedge(dinucleotide, tab_c[dinucleotide][1])
            enfant_d.setWedge(dinucleotide, tab_d[dinucleotide][1])
        liste_enfant.extend([enfant_c, enfant_d])
    return liste_enfant

def coupe_2(liste_indiv, default_individu):
    """Prend en entrée la liste des parents de taille paire et 
    renvoie la liste des enfants selon une coupe en 2 points"""
    # On mélange la liste des individus pour éviter tout biais de sélection
    np.random.shuffle(liste_indiv)
    # On initialise la liste des enfants
    n = len(liste_indiv)
    liste_enfant = []
    # On calcule chaque enfant à partir de deux parents choisis (deux parents donnent deux enfants)
    for i in range(0, n, 2):
        # On choisit les deux parents
        parent_a = liste_indiv[i]
        parent_b = liste_indiv[i+1]
        tab_a = parent_a.getTable()
        tab_b = parent_b.getTable()
        # On choisit où couper le chromosome
        points = sorted(sample(range(1, 16), 2))
        k1, k2 = points[0], points[1]
        # On initialise les enfants
        tab_c = {}
        tab_d = {}
        # On calcule les chromosomes de chaque enfant
        j = 0
        for key in tab_a:
            if j <= k1 or j > k2:
                tab_c[key] = tab_a[key]
                tab_d[key] = tab_b[key]
            else:
                tab_c[key] = tab_b[key]
                tab_d[key] = tab_a[key]
            j += 1
        # On associe les chromosomes calculés à des instances d'individus enfants
        enfant_c = individu()
        enfant_d = individu()
        for dinucleotide in default_individu:
            enfant_c.setTwist(dinucleotide, tab_c[dinucleotide][0])
            enfant_d.setTwist(dinucleotide, tab_d[dinucleotide][0])
            enfant_c.setWedge(dinucleotide, tab_c[dinucleotide][1])
            enfant_d.setWedge(dinucleotide, tab_d[dinucleotide][1])
        liste_enfant.append(enfant_c)
        liste_enfant.append(enfant_d)
    return liste_enfant

def coupe_eugeniste(liste_indiv, default_individu, sequence, fonction_fitness) :
    # On initialise la liste des enfants
    n=len(liste_indiv)
    liste_enfant=[]
    # On effectue deux passes de reproduction pour générer une descendance complète
    for _ in range(2) :
        # On mélange la liste des individus pour éviter tout biais de sélection
        np.random.shuffle(liste_indiv)
        # On calcule chaque enfant à partir de deux parents choisis (deux parents donnent 1 enfant)
        for i in range(0,n,2):
            # On choisit les deux parents
            parent_a=liste_indiv[i]
            parent_b=liste_indiv[i+1]
            tab_a=parent_a.getTable()
            tab_b=parent_b.getTable()
            # On évalue la fitness des parents
            fitness_a = fonction_fitness(sequence, parent_a)[0]
            fitness_b = fonction_fitness(sequence, parent_b)[0]
            # On calcule le point de coupe proportionnellement à la qualité des parents
            k=fitness_a/(fitness_a + fitness_b)
            k*=n
            # On initialise l'enfant
            tab_c={}
            # On calcule le chromosome de l'enfant en fonction du point de coupe eugéniste
            j=0
            for key in tab_a:
                if j<=k:
                    tab_c[key]=tab_a[key]
                else:
                    tab_c[key]=tab_b[key]
                j+=1
            # On associe les chromosome calculé à une instance d'individu enfant
            enfant_c=individu()
            for dinucleotide in default_individu:
                enfant_c.setTwist(dinucleotide,tab_c[dinucleotide][0])
                enfant_c.setWedge(dinucleotide,tab_c[dinucleotide][1])
            liste_enfant.append(enfant_c)
    return liste_enfant

def croisement_uniforme(liste_indiv, default_individu):
    """Réalise le croisement de deux parents pour faire deux enfants qui hérite chacun autant de leur deux parents"""
    # On initialise la liste des enfants
    n = len(liste_indiv)
    liste_enfant = []
    # On mélange la liste des individus pour éviter tout biais de sélection
    liste_indiv = liste_indiv.copy()
    np.random.shuffle(liste_indiv)
    # On calcule chaque enfant à partir de deux parents choisis (deux parents donnent deux enfants)
    for i in range(0, n, 2):
        # On choisit les deux parents
        parent_a = liste_indiv[i]
        parent_b = liste_indiv[i+1]
        tab_a = parent_a.getTable()
        tab_b = parent_b.getTable()
        # On initialise les enfants
        tab_c = {}
        tab_d = {}
        # On calcule le chromosome de l'enfant en fonction du point de coupe eugéniste
        for key in tab_a:
            if np.random.rand() < 0.5:
                tab_c[key] = tab_a[key]
                tab_d[key] = tab_b[key]
            else:
                tab_c[key] = tab_b[key]
                tab_d[key] = tab_a[key]
        # On associe les chromosomes calculés à des instances d'individus enfants
        enfant_c = individu()
        enfant_d = individu()
        for dinucleotide in default_individu:
            enfant_c.setTwist(dinucleotide, tab_c[dinucleotide][0])
            enfant_d.setTwist(dinucleotide, tab_d[dinucleotide][0])
            enfant_c.setWedge(dinucleotide, tab_c[dinucleotide][1])
            enfant_d.setWedge(dinucleotide, tab_d[dinucleotide][1])
        liste_enfant.extend([enfant_c, enfant_d])
    return liste_enfant