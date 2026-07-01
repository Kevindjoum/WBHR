"""Visualisation t-SNE du cadre WBHR sur Office-Caltech.

Deux figures sont produites pour un domaine cible donne (les 3 autres = sources) :
  1. Domaines sources  vs  domaine auxiliaire phi_S^aux (barycentres, Algo 2).
  2. Domaines sources  vs  domaine cible.

t-SNE projette les features (1024-dim) en 2D ; la couleur encode la classe et le
marqueur encode le role du point (source / auxiliaire / cible).
"""
import os
import sys
import glob

import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")          # backend non interactif : on enregistre des PNG
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE

sys.path.append("..")          # acces aux modules a la racine du repo
from algorithme1 import build_auxiliary_domain

FEATURES = "GoogleNet1024"
TARGET = "webcam"              # domaine cible ; les 3 autres servent de sources
N_CLASSES = 10
SEED = 0
CMAP = plt.get_cmap("tab10")


def load_domains(feature_dir):
    """Charge chaque domaine .mat -> {nom: (X, y)}, labels ramenes en 0-based."""
    domains = {}
    for path in sorted(glob.glob(os.path.join(feature_dir, "*.mat"))):
        name = os.path.splitext(os.path.basename(path))[0]
        mat = sio.loadmat(path)
        X = mat["fts"].astype(float)
        y = mat["labels"].astype(int).ravel()
        if y.min() == 1:
            y = y - 1
        domains[name] = (X, y)
    return domains


def tsne_2d(X):
    """Projection t-SNE en 2D (init PCA pour la reproductibilite)."""
    return TSNE(n_components=2, perplexity=30, init="pca",
                random_state=SEED).fit_transform(X)


def _scatter(ax, emb, labels, marker, s, alpha, edge=None):
    """Nuage colore par classe pour un role (marqueur) donne."""
    for h in np.unique(labels):
        m = labels == h
        ax.scatter(emb[m, 0], emb[m, 1], color=CMAP(int(h) % 10), marker=marker,
                   s=s, alpha=alpha, edgecolors=edge, linewidths=0.4)


def _finish(ax, title, roles):
    """Titre + double legende (classes / roles)."""
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    class_handles = [Line2D([0], [0], marker="o", ls="", color=CMAP(h),
                            label=f"classe {h}", markersize=7)
                     for h in range(N_CLASSES)]
    leg = ax.legend(handles=class_handles, title="Classe", fontsize=8,
                    loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.add_artist(leg)

    role_handles = [Line2D([0], [0], marker=mk, ls="", color="gray", label=name,
                           markersize=11, markeredgecolor="black")
                    for name, mk in roles]
    ax.legend(handles=role_handles, title="Domaine", fontsize=9,
              loc="lower left", bbox_to_anchor=(1.01, 0.0))


def main():
    domains = load_domains(os.path.join("data", "features", FEATURES))
    source_names = [n for n in domains if n != TARGET]
    sources = [domains[n] for n in source_names]
    X_t, y_t = domains[TARGET]

    print(f"Sources : {', '.join(source_names)}  |  Cible : {TARGET}")

    # Sources concatenees
    X_src = np.vstack([X for X, _ in sources])
    y_src = np.concatenate([y for _, y in sources])

    # Domaine auxiliaire phi_S^aux = barycentres par classe (Algo 1 lignes 1-4 / Algo 2)
    phi_S_aux, y_aux = build_auxiliary_domain(
        sources, bary_max_iter=15, bary_reg=None, random_state=SEED)
    X_aux = np.vstack(phi_S_aux)
    y_aux_pts = np.concatenate([np.full(C.shape[0], h)
                                for h, C in zip(y_aux, phi_S_aux)])

    # --- Figure 1 : Sources vs domaine auxiliaire ---
    print("t-SNE (sources + auxiliaire)...")
    emb1 = tsne_2d(np.vstack([X_src, X_aux]))
    n = X_src.shape[0]
    fig1, ax1 = plt.subplots(figsize=(11, 8))
    _scatter(ax1, emb1[:n], y_src, marker="o", s=14, alpha=0.30)
    _scatter(ax1, emb1[n:], y_aux_pts, marker="*", s=260, alpha=0.95, edge="black")
    _finish(ax1, "Sources (o)  vs  Domaine auxiliaire $\\varphi_S^{aux}$ (*)",
            roles=[("Sources", "o"), ("Auxiliaire", "*")])
    fig1.savefig("tsne_sources_vs_auxiliaire.png", dpi=150, bbox_inches="tight")
    plt.close(fig1)

    # --- Figure 2 : Sources vs cible ---
    print("t-SNE (sources + cible)...")
    emb2 = tsne_2d(np.vstack([X_src, X_t]))
    fig2, ax2 = plt.subplots(figsize=(11, 8))
    _scatter(ax2, emb2[:n], y_src, marker="o", s=14, alpha=0.30)
    _scatter(ax2, emb2[n:], y_t, marker="^", s=34, alpha=0.55, edge="black")
    _finish(ax2, f"Sources (o)  vs  Cible {TARGET} (^)",
            roles=[("Sources", "o"), (f"Cible ({TARGET})", "^")])
    fig2.savefig("tsne_sources_vs_cible.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)

    print("Figures enregistrees :")
    print("  - tsne_sources_vs_auxiliaire.png")
    print("  - tsne_sources_vs_cible.png")


if __name__ == "__main__":
    main()
