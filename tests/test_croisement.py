import pytest
import numpy as np
from dna.croisement import (coupe_1, coupe_2, coupe_eugeniste, croisement_uniforme)
from dna.fitness import fitnessExp

# --- Fixtures pour les données de test ---

@pytest.fixture
def default_table():
    """Simule le dictionnaire chargé depuis table.json"""
    return {
        "AA": [35.0, 7.0, -150.0, 0.1, 0.5, 0],
        "AC": [34.0, 1.0, 140.0, 1.0, 5.0, 0],
        "AG": [28.0, 8.0, 0.0, 1.5, 3.0, 0],
        "AT": [31.0, 2.0, 0.0, 1.0, 2.0, 0]
    }

@pytest.fixture
def sequence():
    return "AAACATAG"

@pytest.fixture
def population(default_table):
    """Génère une population factice de 4 individus"""
    from dna.genese import individu
    pop = []
    for i in range(4):
        ind = individu()
        # On force des valeurs différentes pour vérifier l'héritage
        for key in default_table:
            ind.setTwist(key, 30.0 + i)
            ind.setWedge(key, 5.0 + i)
        pop.append(ind)
    return pop

# --- Tests des fonctions de croisement ---

def test_coupe_1(population, default_table):
    enfants = coupe_1(population, default_table)
    assert len(enfants) == len(population)
    assert isinstance(enfants[0].getTable(), dict)
    # Vérifie que les gènes Twist/Wedge ne sont pas nuls
    for e in enfants:
        assert e.getTwist("AA") != 0

def test_coupe_2(population, default_table):
    # On utilise une table avec assez de clés pour les points de coupe
    bases = ['A', 'C', 'G', 'T']
    full_table = {b1 + b2: [30, 5, 0, 0, 0, 0] for b1 in bases for b2 in bases}
    enfants = coupe_2(population, full_table)
    assert len(enfants) == len(population)
    assert enfants[0].getWedge("AA") is not None

def test_croisement_uniforme(population, default_table):
    enfants = croisement_uniforme(population, default_table)
    assert len(enfants) == len(population)
    # Vérifie qu'un gène provient bien de l'un des parents
    parents_twist = [p.getTwist("AA") for p in population]
    assert enfants[0].getTwist("AA") in parents_twist

def test_coupe_eugeniste(population, default_table, sequence):
    # On teste avec la fitness par défaut
    enfants = coupe_eugeniste(population, default_table, sequence, fitnessExp)
    # La fonction fait 2 boucles sur n/2 paires, donc renvoie n enfants
    assert len(enfants) == len(population)