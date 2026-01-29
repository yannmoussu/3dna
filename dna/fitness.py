from dna.RotTable import RotTable
from dna.Traj3D import Traj3D
import numpy as np

def fitness(sequence, table: RotTable) -> float:
    """Calcule le score de fitness"""
    traj = Traj3D()
    traj.compute(sequence, table)
    coordinates = traj.getTraj()
    start = np.array(coordinates[0][:3])
    end = np.array(coordinates[-1][:3])
    distance = np.linalg.norm(end - start)
    score = 10**3 * 1 / distance # Score compris entre 0 et 1000, maximal pour une distance nulle
    return score, distance

def fitnessDistAndAngle(sequence, table: RotTable) -> float:
    """
    Calcule un score de fitness alliant distance et alignement angulaire.
    """
    traj = Traj3D()
    traj.compute(sequence, table)
    coords = traj.getTraj() # Liste de np.array([x, y, z, 1])
    
    # 1. Calcul de la distance euclidienne (L'aspect spatial)
    start_pos = np.array(coords[0][:3])
    end_pos = np.array(coords[-1][:3])
    distance = np.linalg.norm(end_pos - start_pos)
    
    # Sensibilité de l'exponentielle (sigma) : 
    # Plus sigma est petit, plus la sélection est sévère.
    sigma_dist = 100 
    score_distance = np.exp(-distance / sigma_dist)
    
    # 2. Calcul de l'alignement angulaire (L'aspect vectoriel)
    # Vecteur directionnel au début (entre nucléotide 0 et 1)
    v_start = np.array(coords[1][:3]) - np.array(coords[0][:3])
    # Vecteur directionnel à la fin (entre l'avant-dernier et le dernier)
    v_end = np.array(coords[-1][:3]) - np.array(coords[-2][:3])
    
    # Normalisation des vecteurs
    v_start_u = v_start / np.linalg.norm(v_start)
    v_end_u = v_end / np.linalg.norm(v_end)
    
    # Produit scalaire (donne le cosinus de l'angle)
    # Proche de 1 si alignés, -1 si opposés
    cos_theta = np.clip(np.dot(v_start_u, v_end_u), -1.0, 1.0)
    angle = np.arccos(cos_theta) * 180 / np.pi  # Conversion en degrés
    # On transforme le cosinus en un score entre 0 et 1
    # On veut que le début et la fin pointent dans la même direction pour boucler proprement
    score_angle = (1 + cos_theta) / 2
    angle = np.degrees(np.arccos(cos_theta))
    # 3. Fusion des deux informations
    if distance < 10:
        final_score = score_distance * score_angle * 1000
    else :
        final_score = score_distance * 1000
    
    return final_score, distance, angle

def fitnessExp(sequence, table: RotTable) -> float :
    """Calcule un score de fitness basée sur  une exponentielle décroissante et qui prend en compte parfaitement la condition de bouclage"""
    traj = Traj3D()
    traj.compute(sequence, table)
    coordinates = traj.getTraj() # Liste de np.array([x, y, z, 1])

    # Calcul des distances euclidiennes
    start0 = np.array(coordinates[0][:3])
    start1 = np.array(coordinates[1][:3])
    end0 = np.array(coordinates[-1][:3])
    end1= np.array(coordinates[-2][:3])
    distance = (np.linalg.norm(end0 - start1)+np.linalg.norm(end1 - start0))/2

    # Vecteurs finaux et initiaux
    v_start = np.array(coordinates[1][:3]) - np.array(coordinates[0][:3])
    v_end = np.array(coordinates[-1][:3]) - np.array(coordinates[-2][:3])
    # Normalisation des vecteurs
    v_start_u = v_start / np.linalg.norm(v_start)
    v_end_u = v_end / np.linalg.norm(v_end)
    # Produit scalaire
    cos_theta = np.clip(np.dot(v_start_u, v_end_u), -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_theta))
    
    # Sensibilité de l'exponentielle (sigma)
    # Plus sigma est petit, plus la sélection est sévère (la quantité de mutation diminue plus vite)
    sigma_dist = 100 
    score = np.exp(-distance / sigma_dist)
    return score, distance, angle
