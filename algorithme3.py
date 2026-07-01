"""Algorithme 3 : HOT-DA (Hierarchical Optimal Transport for Domain Adaptation).

Resout l'adaptation mono-source entre le domaine auxiliaire phi_S^aux et la cible
phi_T : appariement hierarchique des structures (classes <-> clusters), transport
des structures, puis entrainement d'un classifieur transfere vers la cible.
Brique finale appelee par l'Algorithme 1 (WBHR). Voir [11] El Hamri et al.
"""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from optimal_transport import uniform, cost_matrix, ot_plan, ot_cost, barycentric_mapping


def _structure_cost_matrix(phi_S, phi_T, reg):
    """Matrice de cout W de l'eq. (11) : W[h, l] = W_2(rho_h^aux, varrho_l)."""
    W = np.zeros((len(phi_S), len(phi_T)))
    for h, Ch in enumerate(phi_S):
        a = uniform(Ch.shape[0])
        for l, Cl in enumerate(phi_T):
            W[h, l] = ot_cost(a, uniform(Cl.shape[0]), cost_matrix(Ch, Cl), reg)
    return W


def hot_da(phi_S_aux, y_S_aux, phi_T, X_target=None, y_target=None,
           epsilon=1e-1, epsilon_prime=1e-1, clf=None):
    """
    Adaptation de domaine par transport optimal hierarchique (HOT-DA).

    Parameters
    ----------
    phi_S_aux : list of np.ndarray
        Les k structures source [n_h, d] (supports C_h^aux), typiquement les
        barycentres produits par l'Algorithme 2.
    y_S_aux : array-like, shape [k]
        Label de classe h attache a chaque structure phi_S_aux[h].
    phi_T : list of np.ndarray
        Les k clusters cible [m_l, d] (Cl_l), issus d'un clustering de la cible.
    X_target : np.ndarray, optional
        Points cible bruts [m, d] a etiqueter (ligne 5). Defaut : empilement de phi_T.
    y_target : array-like, optional
        Verite terrain de la cible, utilisee uniquement pour reporter l'accuracy.
    epsilon : float or None
        Regularisation (eps) du plan HOT (eq. 11) et des distances W_2 formant W.
    epsilon_prime : float or None
        Regularisation (eps') du transport barycentrique (eq. 13).
    clf : estimateur sklearn, optional
        Classifieur eta entraine ligne 4 (defaut : plus proche voisin, 1-NN).

    Returns
    -------
    y_pred : np.ndarray
        Labels predits {y_j} des donnees cible (ligne 5).
    accuracy : float
        Retourne seulement si y_target est fourni.
    """
    phi_S_aux = [np.asarray(C, dtype=float) for C in phi_S_aux]
    phi_T = [np.asarray(C, dtype=float) for C in phi_T]
    y_S_aux = np.asarray(y_S_aux)

    # --- Ligne 1 : resoudre le probleme HOT-DA entre phi_S^aux et phi_T (eq. 11) ---
    W = _structure_cost_matrix(phi_S_aux, phi_T, epsilon)
    Gamma = ot_plan(uniform(len(phi_S_aux)), uniform(len(phi_T)), W, epsilon)

    # --- Ligne 2 : appariement one-to-one des structures (eq. 12) ---
    matched = np.argmax(Gamma, axis=1)            # classe h -> cluster l

    # --- Ligne 3 : transport des structures source vers la cible (eq. 13) ---
    S_bar, y_bar = [], []                         # \bar{S} et ses labels
    for h, Ch in enumerate(phi_S_aux):
        Cl = phi_T[matched[h]]
        plan = ot_plan(uniform(Ch.shape[0]), uniform(Cl.shape[0]),
                       cost_matrix(Ch, Cl), epsilon_prime)
        S_bar.append(barycentric_mapping(plan, Cl))
        y_bar += [y_S_aux[h]] * Ch.shape[0]       # le label de classe est herite
    S_bar = np.vstack(S_bar)
    y_bar = np.asarray(y_bar)

    # --- Ligne 4 : entrainer un classifieur eta sur \bar{S} ---
    if clf is None:
        clf = KNeighborsClassifier(n_neighbors=1)
    clf.fit(S_bar, y_bar)

    # --- Ligne 5 : predire et retourner les labels de la cible ---
    if X_target is None:
        X_target = np.vstack(phi_T)
    y_pred = clf.predict(X_target)

    if y_target is not None:
        return y_pred, accuracy_score(y_target, y_pred)
    return y_pred


if __name__ == "__main__":
    # Smoke test : 3 classes translatees entre source auxiliaire et cible.
    rng = np.random.default_rng(0)
    centers = np.array([[0.0, 0.0], [6.0, 0.0], [3.0, 6.0]])
    shift = np.array([10.0, 10.0])

    phi_S_aux = [centers[h] + rng.normal(scale=0.6, size=(40, 2)) for h in range(3)]
    X_target = np.vstack([centers[h] + shift + rng.normal(scale=0.6, size=(50, 2))
                          for h in range(3)])
    y_target = np.repeat([0, 1, 2], 50)
    phi_T = [X_target[y_target == h] for h in range(3)]

    _, acc = hot_da(phi_S_aux, [0, 1, 2], phi_T,
                    X_target=X_target, y_target=y_target,
                    epsilon=5e-2, epsilon_prime=5e-2)
    print(f"Algorithme 3 -- accuracy cible : {acc:.3f}")
