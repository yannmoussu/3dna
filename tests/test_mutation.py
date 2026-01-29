from dna.mutation import *

# --- MOCK CLASSE INDIVIDU POUR LE TEST ---
class Individu:
    def __init__(self, table):
        self.table = table # Copie locale des données
    def getTable(self): return self.table
    def getTwist(self, d): return self.table[d][0]
    def setTwist(self, d, v): self.table[d][0] = v
    def getWedge(self, d): return self.table[d][1]
    def setWedge(self, d, v): self.table[d][1] = v
    def getTwistParam(self, d): return self.table[d][3]
    def setTwistParam(self, d, v): self.table[d][3] = v
    def getWedgeParam(self, d): return self.table[d][4]
    def setWedgeParam(self, d, v): self.table[d][4] = v


# --- DONNÉES DE TEST ---
bases = ['A', 'C', 'G', 'T']
mock_table_global = {
    b1 + b2: [30.0, 5.0, 0, 1.0, 1.0, 0] 
    for b1 in bases for b2 in bases
}


def test_mutation():
    # Initialisation de l'individu
    indiv = Individu({"AA": [35.62, 7.2], "GC": [40.0, 5.0]})
    
    print(f"{'ÉTAPE':<10} | {'AA Twist':<12} | {'AA Wedge':<12} | {'GC Twist':<12} | {'GC Wedge':<12}")
    print("-" * 70)
    print(f"{'Initial':<10} | {indiv.getTwist('AA'):<12.4f} | {indiv.getWedge('AA'):<12.4f} | {indiv.getTwist('GC'):<12.4f} | {indiv.getWedge('GC'):<12.4f}")

    # Application de 15 mutations successives
    for i in range(1, 16):
        mutation([indiv], default_individu=mock_table_global, proba_mutation=1.0, rapport_delta=1.0, mutation_nbr=1) # On force la mutation à 100% pour voir les changements
        
        print(f"Mut n°{i:02} | {indiv.getTwist('AA'):<12.4f} | {indiv.getWedge('AA'):<12.4f} | {indiv.getTwist('GC'):<12.4f} | {indiv.getWedge('GC'):<12.4f}")

if __name__ == "__main__":
    test_mutation()  
