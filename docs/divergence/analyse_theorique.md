# Analyse Théorique et Modélisation : Divergence de Wavefront (SIMT)

**Auteur :** Kocouvi Klaus KOUDRI  
**Goulot ciblé :** Divergence de flux de contrôle (*Control Flow Divergence*)  
**Architecture cible :** AMD Instinct (CDNA — largeur de front d'onde $W = 64$)

---

## 1. Cadre Épistémologique et Méthodologie

L'objectif de ce banc d'essai est d'**auditer la sensibilité et la fidélité des outils de profilage** (`rocprof`, `rocprofiler-compute`) face à une pathologie matérielle contrôlée (*Ground Truth*).

Le protocole suit strictement cinq étapes chronologiques :

1. **Hypothèse de base (Prédiction quantitative *a priori*) :** Conception d'une version dégradée (cause connue) et établissement d'un modèle mathématique prédisant les compteurs matériels (branches divergentes, efficience SIMT) avant toute exécution.
2. **Exécution dégradée et vérification numérique :** Validation de l'exactitude des résultats GPU par rapport à une référence séquentielle CPU (`PASS`) avant la collecte des métriques.
3. **Profiling et Hypothèse causale (Analyse d'écarts *a posteriori*) :** Confrontation des mesures du profiler aux prédictions théoriques. Tout écart significatif déclenche une analyse causale (optimisations du compilateur `hipcc` / LLVM, biais d'échantillonnage de l'outil).
4. **Amélioration (Correction architecturale) :** Écriture d'une version optimisée en réponse au diagnostic pour éliminer le goulot d'étranglement.
5. **Re-profiling et validation des gains :** Mesure finale des compteurs après optimisation pour vérifier la suppression du défaut et quantifier l'accélération réelle.


---

## 2. Modèle Physique de la Divergence sur Architecture Wave64

Sur une unité de calcul (CU) AMD CDNA, les threads sont regroupés par fronts d'onde (*Wavefronts*) de $W = 64$ threads partageant une **unique unité de contrôle** (modèle SIMT).

Lorsqu'un embranchement conditionnel $C(x)$ partitionne les $64$ indices d'un Wavefront en deux sous-ensembles disjoints non vides $I_A$ et $I_B$ ($I_A \cup I_B = \{0, \dots, 63\}$), l'unité de contrôle sérialise l'exécution en modifiant le registre de masque d'exécution (`EXEC`) :
1. Exécution de la branche vraie pour $I_A$ (les $|I_B|$ *lanes* restent inactives).
2. Inversion du masque `EXEC` et exécution de la branche fausse pour $I_B$ (les $|I_A|$ *lanes* restent inactives).

On définit l'**efficience SIMT** ($\eta_{\text{SIMT}}$) comme le rapport entre le travail utile effectif (*thread-instructions*) et la capacité matérielle mobilisée :

$$\eta_{\text{SIMT}} = \frac{\text{Thread-Instructions utiles}}{W \times \text{Wave-Instructions émises}} \in \left[\frac{1}{W}, 1\right]$$

Dans le cas d'une bifurcation symétrique ($|I_A| = |I_B| = 32$) à branches de coût identique, le temps de calcul du flux est doublé et $\eta_{\text{SIMT}} = 50\,\%$. Dans le cas limite d'une divergence asymétrique à $k$ chemins (ou d'une branche rare très coûteuse isolant $1$ thread sur $64$), $\eta_{\text{SIMT}} \to \frac{1}{64} \approx 1,56\,\%$.


---

## 3. Prédictions Quantitatives par Mini-App ($N = 262\,144$, Bloc $= 256$)

La grille déploie $G = \frac{262\,144}{256} = 1\,024$ blocs, soit $N_{\text{waves}} = \frac{262\,144}{64} = 4\,096$ Wavefronts.

### Mini-App 1 : Transformation Polynomiale Affine (`divPoly` — Version dégradée)
* **Mécanisme injecté (`naive`) :** Branchement `if (idx % 2 == 0)` sur une boucle de $K = 32$ FMA. Chaque Wavefront se scinde en $32$ threads pairs et $32$ impairs.

### Mini-App 2 : Filtrage par Seuil / Divergence Asymétrique (`divThreshold` — Version dégradée)
* **Mécanisme injecté (`naive`) :** Tableau entrelacé ($50\,\%$ valeurs positives exécutant $K = 40$ racines carrées, $50\,\%$ valeurs négatives nulles). Tous les Wavefronts subissent la boucle lourde à demi-capacité.

| Mini-App | Variante | Wavefronts divergents prédits | Branches divergentes | Efficience SIMT ($\eta_{\text{SIMT}}$) |
| :--- | :--- | :---: | :---: | :---: |
| **1. `divPoly`** | Dégradée (`if/else`) | $4\,096 / 4\,096$ ($100\,\%$) | $4\,096$ | $50\,\%$ |
| **2. `divThreshold`** | Dégradée (Entrelacé) | $4\,096 / 4\,096$ ($100\,\%$) | $4\,096$ | $50\,\%$ |

---

## 4. Journal de Bord (Cahier de Laboratoire)

* **[Phase 1 — Théorie] :** Formalisation du protocole d'audit des profilers, modélisation physique de la divergence Wave64 et établissement des prédictions quantitatives.
* **[Phase 2 — Implémentation Dégradée] :** Écriture des noyaux `naive` en HIP (`divPoly` et `divThreshold`) avec validation numérique CPU. *(En cours)*
* **[Phase 3 — Profiling Cluster] :** Exécution sous `rocprof` sur GPU AMD et analyse causale des écarts. *(À venir)*
