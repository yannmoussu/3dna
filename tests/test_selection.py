import pytest
import numpy as np
from dna.genese import individu
from dna.selection import (
    selection_elite, 
    selection_rang_roulette, 
    selection_tournois, 
    selection_hybride, 
    selection_score_roulette
)

# --- Mock de la fonction fitness ---

def mock_fitness(sequence, ind):
    """
    On utilise un attribut '.test_score' que l'on va ajouter 
    manuellement à tes objets individu pour le test.
    """
    return (ind.test_score, "distance")

@pytest.fixture
def population_test():
    """
    Crée une population de 10 vrais individus.
    On leur affecte un score de 1 à 10 pour tester la logique de tri.
    """
    pop = []
    for i in range(1, 11):
        ind = individu()
        ind.test_score = i
        pop.append(ind)
    return pop

@pytest.fixture
def sequence_test():
    return "AAATTT"

# --- Tests ---

def test_selection_elite(population_test, sequence_test):
    selected = selection_elite(population_test, sequence_test, mock_fitness)
    assert len(selected) == 5
    # On vérifie que les scores injectés sont les meilleurs (6 à 10)
    scores = [ind.test_score for ind in selected]
    assert min(scores) >= 6

def test_selection_rang_roulette(population_test, sequence_test):
    selected = selection_rang_roulette(population_test, sequence_test, mock_fitness)
    assert len(selected) == 5
    assert isinstance(selected, list)

def test_selection_tournois(population_test, sequence_test):
    selected = selection_tournois(population_test, sequence_test, mock_fitness)
    assert len(selected) == 5

def test_selection_hybride(population_test, sequence_test):
    # Test 100% élite
    sel_pure_elite = selection_hybride(population_test, sequence_test, 1.0, mock_fitness)
    assert len(sel_pure_elite) == 5
    assert min([ind.test_score for ind in sel_pure_elite]) >= 6

    # Test 50% élite, 50% tournoi
    sel_mixte = selection_hybride(population_test, sequence_test, 0.5, mock_fitness)
    assert len(sel_mixte) == 5

def test_selection_score_roulette(population_test, sequence_test):
    selected = selection_score_roulette(population_test, sequence_test, mock_fitness)
    assert len(selected) == 5

def test_selection_tournois_egalite(sequence_test):
    """Vérifie le tirage au sort en cas d'égalité parfaite de fitness."""
    ind1, ind2 = individu(), individu()
    ind1.test_score, ind2.test_score = 10, 10
    selected = selection_tournois([ind1, ind2], sequence_test, mock_fitness)
    assert len(selected) == 1