"""Application du cadre WBHR (Algorithme 1) au jeu de donnees Office-Caltech.

Office-Caltech contient 4 domaines (amazon, caltech10, dslr, webcam) partageant
10 classes. Contrairement au notebook fourni (mono-source : 12 paires source->cible),
on exploite ici la nature multi-source : pour chaque domaine cible, les 3 autres
domaines servent simultanement de sources, agreges par WBHR.
"""
import os
import sys
import glob

import numpy as np
import scipy.io as sio
from sklearn.cluster import SpectralClustering

sys.path.append("..")          # acces aux modules algorithme1/2/3 a la racine du repo
from algorithme1 import wbhr

FEATURES = "GoogleNet1024"     # alternatives presentes : "CaffeNet4096", "surf"
N_CLASSES = 10
SEED = 0


def load_domains(feature_dir):
    """Charge chaque domaine .mat -> {nom: (X [n, d], y [n])}, labels en 0-based."""
    domains = {}
    for path in sorted(glob.glob(os.path.join(feature_dir, "*.mat"))):
        name = os.path.splitext(os.path.basename(path))[0]
        mat = sio.loadmat(path)
        X = mat["fts"].astype(float)
        y = mat["labels"].astype(int).ravel()
        if y.min() == 1:                       # certains .mat sont indexes 1..10
            y = y - 1
        domains[name] = (X, y)
    return domains


def spectral_clusterer():
    """Clustering spectral identique a celui du notebook OfficeCaltech."""
    return SpectralClustering(
        n_clusters=N_CLASSES, eigen_solver="arpack", assign_labels="kmeans",
        affinity="nearest_neighbors", n_neighbors=7, random_state=SEED)


def main():
    feature_dir = os.path.join("data", "features", FEATURES)
    domains = load_domains(feature_dir)
    names = list(domains.keys())

    print(f"Features : {FEATURES}")
    for name, (X, y) in domains.items():
        print(f"  {name:10s} X={X.shape}  classes={len(np.unique(y))}")
    print()

    accuracies = {}
    for target in names:
        X_t, y_t = domains[target]
        sources = [domains[s] for s in names if s != target]

        # OT exact (epsilon=None) : pas de reglage de regularisation, resultats deterministes.
        _, acc = wbhr(
            sources, X_t, y_target=y_t,
            clusterer=spectral_clusterer(),
            bary_max_iter=15, bary_reg=None,
            epsilon=None, epsilon_prime=None,
            random_state=SEED)

        src = "+".join(s[:3] for s in names if s != target)
        accuracies[target] = acc
        print(f"{src:18s} -> {target:10s} : {acc:.4f}")

    mean_acc = np.mean(list(accuracies.values()))
    print(f"\nMoyenne WBHR multi-source ({FEATURES}) : {mean_acc:.4f}")


if __name__ == "__main__":
    main()
