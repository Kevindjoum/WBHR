"""Algorithme 2 : Barycentre de Wasserstein rho_h^aux d'une classe.

Agrege les occurrences d'une meme classe h a travers les N domaines sources en un
unique support auxiliaire, par descente de barycentre de Wasserstein (projections
barycentriques iterees). Brique appelee par l'Algorithme 1 (WBHR).
"""
import numpy as np

from optimal_transport import uniform, cost_matrix, ot_plan, barycentric_mapping


def wasserstein_barycenter(class_supports, t=0.2, max_iter=100, tol=1e-4,
                           reg=None, random_state=None):
    """
    Calcule le barycentre de Wasserstein d'une classe a travers N sources.

    Parameters
    ----------
    class_supports : list of np.ndarray
        Supports [r_i, d] de la classe h dans chaque domaine source i (C_h^i).
    t : float
        Pas de mise a jour adaptatif du support (0 < t <= 1), ligne 7.
    max_iter : int
        Nombre maximum d'iterations de la boucle while (ligne 3).
    tol : float
        Seuil de convergence sur le deplacement du support entre deux iterations.
    reg : float or None
        Regularisation entropique du transport (Sinkhorn). None => OT exact (EMD).
    random_state : int or None
        Graine pour l'initialisation aleatoire du support.

    Returns
    -------
    np.ndarray
        Support du barycentre C_h^aux de taille [s, d] (ligne 9).
    """
    rng = np.random.default_rng(random_state)
    N = len(class_supports)

    # Ligne 2 : taille du support cible s = moyenne des tailles |C_h^i|
    s = int(round(np.mean([C.shape[0] for C in class_supports])))

    # Lignes 1-2 : support initial echantillonne dans les donnees sources
    # (robuste a l'echelle et a la dimension, contrairement a un tirage gaussien)
    pooled = np.vstack(class_supports)
    idx = rng.choice(pooled.shape[0], size=s, replace=pooled.shape[0] < s)
    C_aux = pooled[idx].astype(float).copy()
    a = uniform(s)
    b = [uniform(C.shape[0]) for C in class_supports]

    # Ligne 3 : boucle d'optimisation
    for _ in range(max_iter):
        C_prev = C_aux.copy()

        # Lignes 4-6 + somme de la ligne 7 : projection barycentrique de chaque source
        update = np.zeros_like(C_aux)
        for i in range(N):
            plan = ot_plan(a, b[i], cost_matrix(C_aux, class_supports[i]), reg)
            update += barycentric_mapping(plan, class_supports[i])

        # Ligne 7 : mise a jour adaptative C_aux <- (1-t) C_aux + t * moyenne
        C_aux = (1 - t) * C_aux + t * (update / N)

        # Ligne 3 : test de convergence
        if np.linalg.norm(C_aux - C_prev) < tol:
            break

    return C_aux  # Ligne 9


if __name__ == "__main__":
    # Smoke test : barycentre de deux nuages gaussiens proches.
    rng = np.random.default_rng(0)
    supports = [rng.normal(size=(30, 2)), rng.normal(size=(25, 2)) + 0.2]
    bary = wasserstein_barycenter(supports, t=0.3, max_iter=50, reg=5e-2)
    print(f"Algorithme 2 -- support du barycentre : {bary.shape}")
