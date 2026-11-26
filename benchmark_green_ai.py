# %% [markdown]
# # Benchmark Green AI : modèles « Cloud » vs modèles « Edge »
#
# Objectif : comparer des modèles de classification de tailles différentes sur la précision,
# le temps de calcul, la taille du modèle et une **estimation** de l'énergie consommée,
# afin d'identifier le meilleur compromis précision / sobriété.
#
# - **Cloud** : modèles volumineux, pensés pour des serveurs (forêts de 300 arbres, réseau de neurones profond, SVM, boosting).
# - **Edge** : modèles compacts, pensés pour des appareils contraints (régression logistique, petit arbre, petit réseau…).
#
# Méthode d'estimation de l'énergie : énergie (J) = temps CPU mesuré (s) × puissance supposée (W).
# C'est un indicateur de comparaison relatif, pas une mesure au wattmètre.

# %%
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# %% [markdown]
# ## 1. Paramètres de l'expérience

# %%
PUISSANCE_CPU_W = 15.0      # hypothèse de puissance moyenne du processeur en charge (à adapter)
NB_REPETITIONS = 5          # nombre de découpages train/test différents
NB_PASSES_INFERENCE = 30    # répétitions de la prédiction pour obtenir un temps mesurable
SEUIL_PERTE_PRECISION = 2.0 # perte de précision tolérée (en points) pour le « compromis optimal »
DOSSIER = Path("resultats")
DOSSIER.mkdir(exist_ok=True)

X, y = load_digits(return_X_y=True)   # 1 797 images de chiffres manuscrits 8x8
print("Jeu de données :", X.shape, "-", len(np.unique(y)), "classes")

# %% [markdown]
# ## 2. Modèles comparés

# %%
def modeles(seed):
    return {
        # --- Cloud : modèles volumineux ---
        "Cloud - Random Forest (300 arbres)": ("Cloud", RandomForestClassifier(n_estimators=300, random_state=seed)),
        "Cloud - Gradient Boosting (200 it.)": ("Cloud", HistGradientBoostingClassifier(max_iter=200, random_state=seed)),
        "Cloud - MLP (256-128)": ("Cloud", make_pipeline(StandardScaler(), MLPClassifier((256, 128), max_iter=300, random_state=seed))),
        "Cloud - SVM RBF": ("Cloud", make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10))),
        # --- Edge : modèles compacts ---
        "Edge - Régression logistique": ("Edge", make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))),
        "Edge - Arbre de décision (prof. 10)": ("Edge", DecisionTreeClassifier(max_depth=10, random_state=seed)),
        "Edge - Random Forest (20 arbres)": ("Edge", RandomForestClassifier(n_estimators=20, max_depth=10, random_state=seed)),
        "Edge - MLP (32)": ("Edge", make_pipeline(StandardScaler(), MLPClassifier((32,), max_iter=300, random_state=seed))),
    }

# %% [markdown]
# ## 3. Mesures : précision, temps, taille, énergie estimée

# %%
lignes = []
for seed in range(NB_REPETITIONS):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    for nom, (famille, modele) in modeles(seed).items():
        t0 = time.process_time()
        modele.fit(X_tr, y_tr)
        t_entrainement = time.process_time() - t0

        modele.predict(X_te)  # échauffement
        t0 = time.process_time()
        for _ in range(NB_PASSES_INFERENCE):
            predictions = modele.predict(X_te)
        t_inference = (time.process_time() - t0) / NB_PASSES_INFERENCE   # secondes pour tout le jeu de test

        lignes.append({
            "Modèle": nom,
            "Famille": famille,
            "Précision (%)": accuracy_score(y_te, predictions) * 100,
            "Entraînement (s)": t_entrainement,
            "Énergie entraînement (J)": t_entrainement * PUISSANCE_CPU_W,
            "Énergie / 1000 prédictions (mJ)": t_inference / len(X_te) * 1000 * PUISSANCE_CPU_W * 1000,
            "Taille (Ko)": len(pickle.dumps(modele)) / 1024,
        })

mesures = pd.DataFrame(lignes)
resultats = (mesures.groupby(["Modèle", "Famille"], as_index=False).mean(numeric_only=True)
             .sort_values("Précision (%)", ascending=False).reset_index(drop=True))
resultats["Écart-type précision"] = mesures.groupby("Modèle")["Précision (%)"].std().reindex(resultats["Modèle"]).values
resultats.round(3).to_csv(DOSSIER / "resultats.csv", index=False)
print(resultats.round(2).to_string(index=False))

# %% [markdown]
# ## 4. Compromis optimal
# Parmi les modèles dont la précision reste à moins de 2 points du meilleur, on retient le moins énergivore à l'inférence.

# %%
meilleur = resultats.iloc[0]
eligibles = resultats[resultats["Précision (%)"] >= meilleur["Précision (%)"] - SEUIL_PERTE_PRECISION]
compromis = eligibles.sort_values("Énergie / 1000 prédictions (mJ)").iloc[0]

gain_energie = (1 - compromis["Énergie / 1000 prédictions (mJ)"] / meilleur["Énergie / 1000 prédictions (mJ)"]) * 100
gain_entrainement = (1 - compromis["Énergie entraînement (J)"] / meilleur["Énergie entraînement (J)"]) * 100
perte = meilleur["Précision (%)"] - compromis["Précision (%)"]

print(f"Meilleure précision : {meilleur['Modèle']} ({meilleur['Précision (%)']:.2f} %)")
print(f"Compromis retenu    : {compromis['Modèle']} ({compromis['Précision (%)']:.2f} %)")
print(f"Perte de précision  : {perte:.2f} point(s)")
print(f"Énergie d'inférence : -{gain_energie:.1f} % ; énergie d'entraînement : -{gain_entrainement:.1f} %")

# %% [markdown]
# ## 5. Visualisation : précision vs énergie

# %%
couleurs = {"Cloud": "#d9534f", "Edge": "#1d7fd6"}
fig, ax = plt.subplots(figsize=(9, 5.5))
for _, r in resultats.iterrows():
    ax.scatter(r["Énergie / 1000 prédictions (mJ)"], r["Précision (%)"], s=90, color=couleurs[r["Famille"]],
               edgecolor="black" if r["Modèle"] == compromis["Modèle"] else "none", linewidth=2)
    court = r["Modèle"].split(" - ")[1]
    decalage, alignement = {"Gradient Boosting (200 it.)": ((-6, -16), "right"),
                            "Random Forest (300 arbres)": ((-8, 8), "right")}.get(court, ((6, 5), "left"))
    ax.annotate(court, (r["Énergie / 1000 prédictions (mJ)"], r["Précision (%)"]),
                textcoords="offset points", xytext=decalage, ha=alignement, fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("Énergie estimée pour 1 000 prédictions (mJ, échelle log)")
ax.set_ylabel("Précision sur le jeu de test (%)")
ax.set_title("Compromis précision / énergie (contour noir : modèle retenu)")
ax.scatter([], [], color=couleurs["Cloud"], label="Cloud")
ax.scatter([], [], color=couleurs["Edge"], label="Edge")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(DOSSIER / "precision_vs_energie.png", dpi=150)
print("Graphique enregistré :", DOSSIER / "precision_vs_energie.png")
