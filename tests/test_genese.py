import pytest
from dna.genese import individu, genese

# --- La Fixture ---
# Elle permet de générer une population une seule fois pour tous les tests
@pytest.fixture
def population():
    n = 10
    return genese(n)

# --- Test 1 : La taille de la population ---
def test_taille_population(population):
    """Vérifie que la fonction genese crée le bon nombre d'individus."""
    n_attendu = 10
    assert len(population) == n_attendu, f"Erreur : La population devrait être de {n_attendu}"

# --- Test 2 : Le type des objets ---
def test_type_des_objets(population):
    """Vérifie que chaque élément de la liste est bien un objet 'individu'."""
    for indiv in population:
        assert isinstance(indiv, individu), "Erreur : Un objet n'est pas une instance de 'individu'"

# --- Test 3 : L'aléatoire (Diversité) ---
def test_diversite_aleatoire(population):
    """Vérifie que deux individus générés ne sont pas strictement identiques."""
    indiv1 = population[0]
    indiv2 = population[1]
    
    # On compare le Twist (index 0) du dinucléotide 'AA'
    val1 = indiv1.rot_table['AA'][0]
    val2 = indiv2.rot_table['AA'][0]
    
    assert val1 != val2, f"Erreur : Les individus sont identiques (Twist AA = {val1})"

# --- Test 4 : Valeurs valides ---
def test_valeurs_non_nulles(population):
    """S'assure que les données de rotation ne sont pas vides ou corrompues."""
    indiv = population[0]
    # On vérifie que la valeur du Twist pour 'AA' est bien définie
    assert indiv.rot_table['AA'][0] is not None, "Erreur : Valeur Twist 'AA' est None"
    assert not isinstance(indiv.rot_table['AA'][0], str), "Erreur : La valeur ne doit pas être une chaîne"