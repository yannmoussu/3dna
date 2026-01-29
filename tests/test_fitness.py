import pytest
import numpy as np
from dna.RotTable import RotTable
from dna.fitness import fitness

@pytest.fixture(scope="module")
def rot_table():
    return RotTable("dna/table.json")

def test_fitness_basic(rot_table):
    sequence = "ATCGATCG"
    score, _ = fitness(sequence, rot_table) 
    assert isinstance(score, float)
    assert score > 0

def test_fitness_short_sequence(rot_table):
    sequence = "AT"
    score, _ = fitness(sequence, rot_table)
    assert score > 0

@pytest.mark.parametrize("seq", ["AAAA", "TTTT", "CCCC", "GGGG"])
def test_fitness_homopolymer(seq, rot_table):
    score, _ = fitness(seq, rot_table)
    assert score > 0

def test_fitness_different_lengths(rot_table):
    sequences = ["ATCG", "ATCGATCG", "ATCGATCGATCGATCG"]
    for seq in sequences:
        score, _ = fitness(seq, rot_table)
        assert score > 0

def test_fitness_deterministic(rot_table):
    sequence = "ATCGATCGATCG"
    score1, _ = fitness(sequence, rot_table)
    score2, _ = fitness(sequence, rot_table)
    assert score1 == score2

@pytest.mark.parametrize("dinucl", [b1+b2 for b1 in "ATCG" for b2 in "ATCG"])
def test_fitness_all_dinucleotides(dinucl, rot_table):
    sequence = dinucl + "ATCG"
    score, _ = fitness(sequence, rot_table)
    assert score > 0

def test_fitness_comparison(rot_table):
    seq1, seq2 = "ATCGATCG", "AAAAAAAA"
    score1, _ = fitness(seq1, rot_table)
    score2, _ = fitness(seq2, rot_table)
    
    print(f"\n{seq1}: {score1:.6f}")
    assert score1 != score2