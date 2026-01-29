import json
import random
from dna.RotTable import RotTable
from dna.Traj3D import Traj3D
import numpy as np

class individu(RotTable) :
    """ Classe des table de rotations aux paramètres par défaut aléatoires dans les bornes délimités"""
    def __init__(self) :
        super().__init__('dna/table.json')
        for dinucleotide in self.rot_table :
            self.rot_table[dinucleotide][0] += random.uniform(-self.rot_table[dinucleotide][3], self.rot_table[dinucleotide][3])
            self.rot_table[dinucleotide][1] += random.uniform(-self.rot_table[dinucleotide][4], self.rot_table[dinucleotide][4])
    
    # Méthodes pour écrire et lire les écarts-types des rotations
    def setTwistParam(self, dinucleotide: str, value: float):
        self.rot_table[dinucleotide][3] = value

    def setWedgeParam(self, dinucleotide: str, value: float):
        self.rot_table[dinucleotide][4] = value
        
    def getTwistParam(self, dinucleotide: str) -> float:
        return self.getTable()[dinucleotide][3]

    def getWedgeParam(self, dinucleotide: str) -> float:
        return self.getTable()[dinucleotide][4]

def genese(N) :
    """Génère une population de N individus aléatoires"""
    individus = []
    for _ in range(N) :
        indiv = individu()
        individus.append(indiv)
    return individus
