# Analyse Théorique et Modélisation : Divergence de Wavefront (SIMT)

**Auteur :** Kocouvi Klaüs KOUDRI  
**Goulot ciblé :** Divergence de flux de contrôle (*Control Flow Divergence*)  
**Architecture cible :** AMD Instinct MI210 (`gfx90a`, CDNA 2 — taille de *wavefront* $W = 64$)

---

## 1. Hypothèses et Méthodologie

L'objectif de ce banc d'essai est d'**évaluer la sensibilité et la fiabilité des profilers** (`rocprofv3`, `RATELProf`, `rocprof-compute`, `rocprof-sys-run`) face à un bottleneck contrôlé.

Le protocole suit cinq étapes :

1. **Modèle théorique (*a priori*) :** Conception d'une version naïve à cause connue et calcul des métriques attendues (branches divergentes, efficience SIMT) avant toute exécution.
2. **Exécution et vérification numérique :** Contrôle de l'exactitude des résultats GPU par rapport à une référence séquentielle CPU (`PASS`) avant la collecte des compteurs.
3. **Profiling et analyse des écarts (*a posteriori*) :** Confrontation des mesures du profiler aux prédictions théoriques, complétée par une inspection du binaire généré (`hipcc` / LLVM) pour isoler l'effet des optimisations du compilateur.
4. **Conception de variantes ciblées :** Adaptation des noyaux de test lorsque le compilateur neutralise la pathologie initiale (ex. : passage vers une divergence asymétrique non fusionnable).
5. **Comparaison et validation :** Mesure finale des compteurs et des temps d'exécution pour quantifier l'impact réel sur le matériel.

---

## 2. Modèle Physique de la Divergence sur Architecture Wave64

Sur une unité de calcul (CU) AMD CDNA, les threads sont regroupés par *wavefronts* de $W = 64$ *lanes* partageant une **unique unité de contrôle** (modèle SIMT).

Lorsqu'un embranchement conditionnel $C(x)$ partitionne les $64$ indices d'un *wavefront* en deux sous-ensembles disjoints non vides $I_A$ et $I_B$ ($I_A \cup I_B = \{0, \dots, 63\}$), l'unité de contrôle sérialise l'exécution en modifiant le registre de masque d'exécution (`EXEC`) :
1. Exécution de la branche vraie pour $I_A$ (les $|I_B|$ *lanes* restent inactives).
2. Inversion du masque `EXEC` et exécution de la branche fausse pour $I_B$ (les $|I_A|$ *lanes* restent inactives).

On définit l'**efficience SIMT** ($\eta_{\text{SIMT}}$) comme le rapport entre les instructions utiles par thread et la capacité matérielle mobilisée :

$$\eta_{\text{SIMT}} = \frac{\text{Thread-Instructions utiles}}{W \times \text{Wave-Instructions émises}} \in \left[\frac{1}{W}, 1\right]$$

Dans le cas d'un embranchement où les deux sous-ensembles ont une même charge de travail ($|I_A| = |I_B| = 32$) et un coût identique, le temps de calcul du flux double et $\eta_{\text{SIMT}} = 50$ %. Dans le cas limite d'une divergence à $64$ chemins distincts, $\eta_{\text{SIMT}} = \frac{1}{64} \approx 1,56$ %.

---

## 3. Prédictions Quantitatives par Mini-App ($N = 262\,144$, Bloc $= 256$)

La grille mobilise $G = \frac{262\,144}{256} = 1\,024$ blocs, soit $N_{\text{waves}} = \frac{262\,144}{64} = 4\,096$ *wavefronts*.

### Mini-App 1 : Transformation Polynomiale Affine (`div_poly_naive` — Version dégradée)
* **Mécanisme injecté :** Branchement `if (idx % 2 == 0)` sur une boucle de $K = 32$ opérations `FMA`. Chaque *wavefront* se scinde théoriquement en $32$ threads pairs et $32$ impairs.

| Mini-App | Variante | *Wavefronts* divergents prédits | Branches divergentes | Efficience SIMT ($\eta_{\text{SIMT}}$) |
| :--- | :--- | :---: | :---: | :---: |
| **1. `div_poly_naive`** | Dégradée (`if/else`) | $4\,096 / 4\,096$ (100 %) | $4\,096$ | (50 %) |

---

## Journal de Bord (Cahier de Laboratoire)

* **[Phase 1 — Théorie] :** Formalisation du protocole d'audit des profilers, modélisation physique de la divergence Wave64 et calcul des prédictions quantitatives. *(Terminé)*
* **[Phase 2 — Implémentation Mini-App 1] :** Écriture de `div_poly_naive.cpp` et factorisation de l'en-tête `include/divergenceWavefront.h` (validation numérique CPU `PASS` et chronométrage `hipEvent_t`). *(Terminé)*
* **[Phase 3 — Profiling Cluster & Analyse ISA] :** Exécution sur MI210 (`gfx90a`) sous `rocprofv3` et `RATELProf` (`pre-release`), mise en évidence de l'*if-conversion* LLVM (`-O1` vs `-O3`) et rédaction du bilan dans le fichier de résultats dédié. *(Terminé)*
* **[Phase 4 — Mini-App 2 (`div_asym_naive`)] :** Conception d'une variante à divergence asymétrique non fusionnable par prédication vectorielle (`sinf` vs `sqrtf`). *(À venir)*