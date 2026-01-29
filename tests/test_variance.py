from dna.variance import *

class Individu:
    def __init__(self, donnees):
        self.donnees = donnees
        
    def getTable(self):
        return self.donnees

def test_variance1():
    ind1 = Individu({"cle1": [0, 0]})
    ind2 = Individu({"cle1": [2, 2]})
    
    population = [ind1, ind2]
    
    # Calcul manuel attendu :
    # Moyenne = [1, 1]
    # Variance dimension 1 (ddof=1) : ((0-1)^2 + (2-1)^2) / (2-1) = 2
    # Variance dimension 2 (ddof=1) : ((0-1)^2 + (2-1)^2) / (2-1) = 2
    # Variance totale attendue = 2 + 2 = 4.0
    
    resultat = variance(population)
    
    print(f"Résultat obtenu : {resultat}")
    print(f"Résultat attendu : 4.0")
    
    if resultat == 4.0:
        print("Test réussi")
    else:
        print("Test échoué")
        
        
def test_variance2():
    ind1 = Individu({"cle1": [4, 4]})
    ind2 = Individu({"cle1": [4, 4]})
    
    population = [ind1, ind2]
    
    resultat = variance(population)
    
    print(f"Résultat obtenu : {resultat}")
    print(f"Résultat attendu : 0.0")
    
    if resultat == 0:
        print("Test réussi")
    else:
        print("Test échoué")


test_variance1()
test_variance2()