"""Algorithme 1 : WBHR (Wasserstein Barycenter for Hierarchical Representation).

Orchestrateur de l'adaptation de domaine multi-sources. Il agrege les N domaines
sources en un unique domaine auxiliaire (representation hierarchique + barycentres
de Wasserstein, Algorithme 2), puis ramene le probleme a une adaptation
mono-source resolue par HOT-DA (Algorithme 3).

Couche haute de l'architecture :
    algorithme1 (WBHR) -> algorithme2 (barycentre) / algorithme3 (HOT-DA) -> optimal_transport
"""
import numpy as np
from sklearn.cluster import KMeans

from algorithme2 import wasserstein_barycenter
from algorithme3 import hot_da


def _group_by_class(X, y, classes):
    """Regroupe les points de X par label (eq. 7) : dict {h: support C_h}."""
    return {h: X[y == h] for h in classes}


def build_auxiliary_domain(sources, bary_t=0.2, bary_max_iter=100, bary_reg=None,
                           random_state=None):
    """Construit le domaine source auxiliaire phi_S^aux (Algo 1, lignes 1-4 ; Algo 2).

    Pour chaque classe h partagee par les sources, calcule le barycentre de
    Wasserstein rho_h^aux a travers les N domaines. Chaque structure herite du label h.

    Returns
    -------
    phi_S_aux : list of np.ndarray   Les structures (barycentres) {rho_h^aux}.
    y_S_aux   : np.ndarray           Le label de classe de chaque structure.
    """
    classes = np.unique(np.concatenate([y for _, y in sources]))
    source_classes = [_group_by_class(X, y, classes) for X, y in sources]

    phi_S_aux, y_S_aux = [], []
    for h in classes:
        supports = [sc[h] for sc in source_classes if sc[h].shape[0] > 0]
        if not supports:
            continue
        rho_h_aux = wasserstein_barycenter(
            supports, t=bary_t, max_iter=bary_max_iter,
            reg=bary_reg, random_state=random_state)
        phi_S_aux.append(rho_h_aux)
        y_S_aux.append(h)
    return phi_S_aux, np.asarray(y_S_aux)


def wbhr(sources, X_target, n_clusters=None, clusterer=None,
         bary_t=0.2, bary_max_iter=100, bary_reg=None,
         epsilon=1e-1, epsilon_prime=1e-1, clf=None,
         y_target=None, random_state=None):
    """
    Adaptation de domaine multi-sources par representation hierarchique (WBHR).

    Parameters
    ----------
    sources : list of (X_i, y_i)
        N domaines sources etiquetes. X_i : [n_i, d], y_i : [n_i].
    X_target : np.ndarray, shape [m, d]
        Donnees cible non etiquetees.
    n_clusters : int, optional
        Nombre de clusters cible (defaut : nombre de classes sources k).
    clusterer : estimateur sklearn, optional
        Algorithme de clustering deja parametre, expose `fit_predict` (ex.
        SpectralClustering). Defaut : KMeans(n_clusters).
    bary_t, bary_max_iter, bary_reg :
        Hyperparametres transmis a l'Algorithme 2 (barycentre de Wasserstein).
    epsilon, epsilon_prime :
        Regularisations (eps, eps') transmises a l'Algorithme 3 (HOT-DA).
    clf : estimateur sklearn, optional
        Classifieur final entraine sur le domaine transporte.
    y_target : array-like, optional
        Verite terrain cible, pour reporter l'accuracy.
    random_state : int or None
        Graine commune (KMeans + initialisation des barycentres).

    Returns
    -------
    y_pred : np.ndarray            Labels predits de la cible.
    accuracy : float               Retourne seulement si y_target est fourni.
    """
    # --- Ligne 1 (cible) : clusters varrho_l via un algorithme de clustering (eq. 7) ---
    classes = np.unique(np.concatenate([y for _, y in sources]))
    n_clusters = len(classes) if n_clusters is None else n_clusters

    if clusterer is None:
        clusterer = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    target_labels = clusterer.fit_predict(X_target)
    phi_T = [X_target[target_labels == l] for l in np.unique(target_labels)]

    # --- Lignes 1-4 (sources) : domaine auxiliaire phi_S^aux (eq. 7-10, via Algo 2) ---
    phi_S_aux, y_S_aux = build_auxiliary_domain(
        sources, bary_t=bary_t, bary_max_iter=bary_max_iter,
        bary_reg=bary_reg, random_state=random_state)

    # --- Ligne 5 : HOT-DA entre le domaine auxiliaire phi_S^aux et la cible phi_T (Algo 3) ---
    return hot_da(phi_S_aux, y_S_aux, phi_T,
                  X_target=X_target, y_target=y_target,
                  epsilon=epsilon, epsilon_prime=epsilon_prime, clf=clf)


if __name__ == "__main__":
    # Demo end-to-end : 2 domaines sources -> 1 cible fortement translatee, 3 classes.
    d, n = 2, 60
    centers = np.array([[0.0, 0.0], [6.0, 0.0], [3.0, 6.0]])

    def make_domain(offset, scale, seed):
        r = np.random.default_rng(seed)
        X = np.vstack([centers[h] + offset + r.normal(scale=scale, size=(n, d))
                       for h in range(3)])
        y = np.repeat([0, 1, 2], n)
        return X, y

    sources = [make_domain(np.array([0.0, 0.0]), 0.6, 1),
               make_domain(np.array([1.0, -1.0]), 0.8, 2)]
    X_t, y_t = make_domain(np.array([12.0, 12.0]), 0.6, 3)

    _, acc = wbhr(sources, X_t, y_target=y_t,
                  epsilon=5e-2, epsilon_prime=5e-2, random_state=0)
    print(f"Algorithme 1 (WBHR) -- accuracy cible : {acc:.3f}")
