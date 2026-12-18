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
4. **Conception de variantes ciblées :** Adaptation des noyaux de test lorsque le compilateur élimine le bottleneck initial (ex. : passage vers une divergence asymétrique).
5. **Comparaison et validation :** Mesure finale des compteurs et des temps d'exécution pour quantifier l'impact réel sur le matériel.

---

## 2. Modèle Physique de la Divergence sur Architecture Wave64

Sur une unité de calcul (CU) AMD CDNA, les threads sont regroupés par *wavefronts* de $W = 64$ *lanes* partageant une **unique unité de contrôle** (modèle SIMT).

Lorsqu'un embranchement conditionnel $C(x)$ partitionne les $64$ indices d'un *wavefront* en deux sous-ensembles disjoints non vides $I_A$ et $I_B$ ($I_A \cup I_B = \{0, \dots, 63\}$), l'unité de contrôle sérialise l'exécution en modifiant le registre de masque d'exécution (`EXEC`) :
1. Exécution de la branche vraie pour $I_A$ (les $|I_B|$ *lanes* restent inactives).
2. Inversion du masque `EXEC` et exécution de la branche fausse pour $I_B$ (les $|I_A|$ *lanes* restent inactives).

On définit l'**efficience SIMT** ($\eta_{\text{SIMT}}$) comme le rapport entre les instructions utiles par thread et la capacité matérielle mobilisée :

$$\eta_{\text{SIMT}} = \frac{\text{Thread-Instructions utiles}}{W \times \text{Wave-Instructions émises}} \in \left[\frac{1}{W}, 1\right]$$

Dans le cas d'un embranchement où les deux sous-ensembles comptent chacun $32$ *lanes* ($|I_A| = |I_B| = 32$) et ont des coûts respectifs $c_A$ et $c_B$ quelconques, l'efficience SIMT vaut :

$$\eta_{\text{SIMT}} = \frac{32\,c_A + 32\,c_B}{64\,(c_A + c_B)} = \frac{1}{2} = 50\,\%$$

L'efficience vaut donc **$50\,\%$ dès que les deux sous-ensembles comptent $32$ *lanes*, quels que soient les coûts $c_A$ et $c_B$** ; seul le temps d'exécution total dépend de $c_A + c_B$. Dans le cas limite d'une divergence à $64$ chemins distincts de même coût, $\eta_{\text{SIMT}} = \frac{1}{64} \approx 1,56\,\%$.

---

## 3. Formulation du Problème et Prédictions Quantitatives ($N = 262\,144$, Bloc $= 256$)

La grille mobilise $G = \frac{262\,144}{256} = 1\,024$ blocs, soit $N_{\text{waves}} = \frac{262\,144}{64} = 4\,096$ *wavefronts*.

### Spécification du problème algorithmique
L'objectif est de traiter un tableau d'entrée `in` de taille $N = 262\,144$ et de stocker les résultats dans un tableau `out` de même taille, en appliquant :
* **Une première opération $A$** (boucle de $32$ itérations) sur exactement **$N / 2$ éléments** ;
* **Une seconde opération $B$** (boucle de $32$ itérations) sur les **$N / 2$ éléments restants**.

### Choix de conception : provoquer la divergence puis la corriger
Pour répartir ces deux moitiés de travail sur la grille GPU tout en conservant des accès mémoire contigus (`in[idx]` $\to$ `out[idx]`), deux stratégies s'opposent :
1. **Approche naïve (partitionnement par parité de *lane*) :**  
   Chaque thread teste la parité de son indice global (`if (idx % 2 == 0)`) pour choisir entre l'opération $A$ et l'opération $B$. Bien que cette répartition assure exactement $N / 2$ opérations de chaque type, elle entrelace les deux chemins d'exécution à l'intérieur de chaque *wavefront* de $64$ *lanes* ($32$ *lanes* paires et $32$ *lanes* impaires), provoquant une divergence systématique et une sérialisation des calculs ($\eta_{\text{SIMT}} = 50$ %).
2. **Approche optimisée (partitionnement contigu par blocs de *wavefronts*) :**  
   On attribue la première moitié de la grille (`idx < N / 2`, soit $2\,048$ *wavefronts*) exclusivement à l'opération $A$ et la seconde moitié (`idx >= N / 2`, soit $2\,048$ *wavefronts*) exclusivement à l'opération $B$. Comme la frontière $N / 2 = 131\,072$ est un multiple de $W = 64$, toutes les *lanes* d'un même *wavefront* exécutent la même branche ($\eta_{\text{SIMT}} = 100$ %) tout en préservant des accès mémoire coalescés (*stride-1*).

Dans un premier temps, nous implémentons volontairement la **première approche (naïve)** afin de provoquer ce *bottleneck* de divergence et d'évaluer la réaction des profilers face à ce défaut contrôlé.

| Variante | Mécanisme de répartition | *Wavefronts* divergents prédits | Branches divergentes | Efficience SIMT ($\eta_{\text{SIMT}}$) |
| :--- | :--- | :---: | :---: | :---: |
| **1. Naïve (`div_poly_naive`)** | Parité de *lane* (`idx % 2 == 0`) | $4\,096 / 4\,096$ (100 %) | $4\,096$ | 50 % |
| **2. Optimisée** | Partitionnement contigu (`idx < N / 2`) | $0 / 4\,096$ (0 %) | $0$ | 100 % |

*(Note : La valeur `4 096` dans la colonne « Branches divergentes » désigne un embranchement divergent par wavefront ; ce nombre ne correspond pas au compteur matériel `SQ_INSTS_BRANCH`, qui comptabilise toutes les instructions de branchement exécutées, divergentes ou non.)*

---

## Journal de Bord (Cahier de Laboratoire)

* **[Phase 1 — Théorie] :** Formalisation du protocole d'audit des profilers, modélisation physique de la divergence Wave64 et calcul des prédictions quantitatives. *(Terminé)*
* **[Phase 2 — Implémentation Mini-App 1] :** Écriture de `div_poly_naive.cpp` et factorisation de l'en-tête `include/divergenceWavefront.h` (validation numérique CPU `PASS` et chronométrage `hipEvent_t`). *(Terminé)*
* **[Phase 3 — Profiling Cluster & Analyse ISA] :** Exécution sur MI210 (`gfx90a`) sous `rocprofv3` et `RATELProf` (`pre-release`), mise en évidence de l'*if-conversion* LLVM (`-O1` vs `-O3`) et rédaction du bilan dans le fichier de résultats dédié. *(Terminé)*
* **[Phase 4 — Mini-App 2 (`div_asym_naive`) & Profiling] :** Implémentation de la variante asymétrique (`sinf` vs `sqrtf`), exécution sur MI210 (`45,89 µs`, `132` branches/wave) et rédaction des résultats dans `reports/`. *(Terminé)*
* **[Phase 5 — Version optimisée (`div_asym_opt`) & Re-profiling] :** Implémentation du partitionnement contigu (`idx < N / 2`), re-profilage sur MI210 (`23,49 µs`, gain $\times 1,95$) et rédaction du bilan dans `reports/resultats_divergence_asym.md`. *(Terminé)*
