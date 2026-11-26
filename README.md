# Benchmark Green AI : modèles « Cloud » vs « Edge »

Projet d'évaluation comparative de modèles de classification selon un critère souvent oublié : leur **sobriété énergétique**. L'objectif est d'identifier le meilleur compromis entre précision et consommation estimée, en opposant des modèles volumineux (type serveur) à des modèles compacts (type appareil embarqué).

## Résultats

Jeu de données : `load_digits` de scikit-learn (1 797 images 8×8 de chiffres manuscrits, 10 classes). Moyenne de 5 découpages train/test différents (70 % / 30 %, stratifiés).

| Modèle | Précision (%) | Énergie / 1 000 prédictions (mJ) | Taille (Ko) |
|---|---|---|---|
| Cloud - SVM RBF | 98,22 | 477,8 | 379 |
| Cloud - MLP (256-128) | 97,70 | 48,1 | 1 599 |
| Edge - MLP (32) | 97,48 | 13,9 | 89 |
| Cloud - Gradient Boosting (200 it.) | 97,30 | 929,3 | 2 538 |
| Cloud - Random Forest (300 arbres) | 97,22 | 618,3 | 13 389 |
| **Edge - Régression logistique** | **96,81** | **8,6** | **8** |
| Edge - Random Forest (20 arbres) | 96,00 | 46,0 | 802 |
| Edge - Arbre de décision (prof. 10) | 84,22 | 2,7 | 32 |

**Compromis retenu : la régression logistique.** Par rapport au meilleur modèle (SVM RBF, 98,22 %), elle perd 1,4 point de précision (sous le seuil de 2 points fixé) pour une énergie d'inférence réduite d'environ 98 % et un modèle près de 50 fois plus léger. L'énergie d'entraînement baisse aussi (environ 35 à 40 % selon les exécutions, cette mesure étant très courte et donc variable).

![Précision vs énergie](resultats/precision_vs_energie.png)

## Méthode

1. Huit modèles répartis en deux familles : **Cloud** (Random Forest 300 arbres, Gradient Boosting, MLP 256-128, SVM RBF) et **Edge** (régression logistique, arbre de décision, Random Forest 20 arbres, MLP 32).
2. Pour chaque modèle et chaque découpage : précision, temps CPU d'entraînement, temps CPU d'inférence (moyenne sur 30 passes), taille du modèle sérialisé.
3. **Énergie estimée = temps CPU mesuré × puissance supposée** (15 W, paramètre `PUISSANCE_CPU_W`).
4. **Compromis optimal** : parmi les modèles à moins de 2 points de précision du meilleur, celui qui consomme le moins à l'inférence.

## Limites

- L'énergie est une **estimation** à partir du temps CPU, pas une mesure au wattmètre. Les valeurs absolues dépendent de la machine ; ce sont surtout les comparaisons relatives qui comptent. Pour une mesure plus proche de la réalité, la bibliothèque [CodeCarbon](https://github.com/mlco2/codecarbon) peut être branchée sur le même protocole.
- « Cloud » et « Edge » désignent ici des **familles de modèles** exécutées sur la même machine, pas du matériel réellement distinct.
- Le jeu de données (chiffres 8×8) est petit et facile : sur des données plus complexes, l'écart de précision entre modèles compacts et volumineux serait probablement plus grand.
- Les temps d'entraînement sont de l'ordre de la centaine de millisecondes : les gains en énergie d'entraînement sont donc bruités d'une exécution à l'autre.

## Lancer le projet

```bash
pip install -r requirements.txt
python benchmark_green_ai.py
```

Le script peut aussi s'ouvrir cellule par cellule dans VS Code, Jupyter ou Google Colab (les marqueurs `# %%` délimitent les cellules). Les résultats sont écrits dans le dossier `resultats/` (`resultats.csv` et le graphique).

## Outils

Python · scikit-learn · pandas · NumPy · matplotlib

## Auteure

Olivia Quenum : [GitHub](https://github.com/oliqnm)
