# Programmation GPU AMD, benchmark et analyse de performances
## Rapport de première période — PPN M1 CHPS 2026-2027
Mehdi Abdennour, Fredy Ponturat, Kocouvi Klaüs Koudri — Encadrant : Lucas Neto

## 1. Introduction

### Objectif du projet
Le projet dont nous avons la charge s'intitule *Programmation GPU AMD, benchmark et analyse de performances*. Il vise à étudier la programmation HPC sur GPU AMD ainsi que les méthodes d'analyse de performances associées. Cette étude s'appuie sur le développement de benchmarks synthétiques ciblant différentes pratiques de programmation GPU afin d'en mesurer l'impact matériel et d'évaluer la pertinence des outils de profilage.

### Environnement matériel et logiciel
Pour mener ces expérimentations, le cluster **Vesta** a été mis à notre disposition avec une allocation de $10\,000$ heures de calcul (à raison de $5\,000\text{ h}$ par semestre). Les exécutions sont réalisées sur des nœuds équipés de GPU **AMD Instinct MI210** (architecture CDNA 2, `gfx90a`) sous l'environnement logiciel **ROCm 7.2.3** (compilateur `hipcc` et outils de profilage associés).

### Démarche méthodologique
La méthodologie commune du groupe consiste à concevoir des mini-applications synthétiques ciblant des goulots d'étranglement matériels identifiés, à formuler des prédictions théoriques *a priori*, puis à confronter ces prédictions aux mesures matérielles et au code généré :

1. **Modélisation et implémentation naïve :** Formaliser un modèle théorique *a priori* et implémenter une version naïve reproduisant le goulot ciblé, en vérifiant systématiquement l'exactitude numérique des résultats par rapport à une référence CPU.
2. **Profiling et analyse des écarts (*a posteriori*) :** Confronter les relevés des profilers aux prédictions théoriques et examiner le code machine généré afin de distinguer le comportement matériel des optimisations du compilateur.
3. **Correction architecturale :** Concevoir une variante optimisée corrigeant le goulot identifié sans modifier le résultat mathématique attendu.
4. **Validation des gains :** Re-profiler la version optimisée afin de quantifier sur le matériel l'impact réel de la correction apportée.




## 2. Organisation du groupe

Chaque membre conduit un thème de benchmark sur le dépôt commun :

* **Kocouvi Klaüs Koudri** : divergence de *wavefront* (section 3.1) et retour d'expérience sur les profilers (section 4) ;
* **Fredy Ponturat** : micro-benchmark de copie 2D en HIP (section 3.2) ;
* **Mehdi Abdennour** : section 3.3.

Emma Chakma a quitté la formation en cours de période.

## 3. Travaux réalisés
### 3.1 Divergence de wavefront

#### 3.1.1 Modèle théorique

**Hypothèses et méthodologie.**

L'objectif de ce banc d'essai est d'**évaluer la sensibilité et la fiabilité des profilers** (`rocprofv3`, `RATELProf`, `rocprof-compute`, `rocprof-sys-run`) face à un bottleneck contrôlé.

Le protocole suit cinq étapes :

1. **Modèle théorique (*a priori*) :** Conception d'une version naïve à cause connue et calcul des métriques attendues (branches divergentes, efficience SIMT) avant toute exécution.
2. **Exécution et vérification numérique :** Contrôle de l'exactitude des résultats GPU par rapport à une référence séquentielle CPU (`PASS`) avant la collecte des compteurs.
3. **Profiling et analyse des écarts (*a posteriori*) :** Confrontation des mesures du profiler aux prédictions théoriques, complétée par une inspection du binaire généré (`hipcc` / LLVM) pour isoler l'effet des optimisations du compilateur.
4. **Conception de variantes ciblées :** Adaptation des noyaux de test lorsque le compilateur élimine le bottleneck initial (ex. : passage vers une divergence asymétrique).
5. **Comparaison et validation :** Mesure finale des compteurs et des temps d'exécution pour quantifier l'impact réel sur le matériel.


**Modèle physique de la divergence sur architecture Wave64.**

Sur une unité de calcul (CU) AMD CDNA, les threads sont regroupés par *wavefronts* de $W = 64$ *lanes* partageant une **unique unité de contrôle** (modèle SIMT).

Lorsqu'un embranchement conditionnel $C(x)$ partitionne les $64$ indices d'un *wavefront* en deux sous-ensembles disjoints non vides $I_A$ et $I_B$ ($I_A \cup I_B = \{0, \dots, 63\}$), l'unité de contrôle sérialise l'exécution en modifiant le registre de masque d'exécution (`EXEC`) :

1. Exécution de la branche vraie pour $I_A$ (les $|I_B|$ *lanes* restent inactives).
2. Inversion du masque `EXEC` et exécution de la branche fausse pour $I_B$ (les $|I_A|$ *lanes* restent inactives).

On définit l'**efficience SIMT** ($\eta_{\text{SIMT}}$) comme le rapport entre les instructions utiles par thread et la capacité matérielle mobilisée :

$$\eta_{\text{SIMT}} = \frac{\text{Thread-Instructions utiles}}{W \times \text{Wave-Instructions émises}} \in \left[\frac{1}{W}, 1\right]$$

Dans le cas d'un embranchement où les deux sous-ensembles comptent chacun $32$ *lanes* ($|I_A| = |I_B| = 32$) et ont des coûts respectifs $c_A$ et $c_B$ quelconques, l'efficience SIMT vaut :

$$\eta_{\text{SIMT}} = \frac{32\,c_A + 32\,c_B}{64\,(c_A + c_B)} = \frac{1}{2} = 50\,\%$$

L'efficience vaut donc **$50\,\%$ dès que les deux sous-ensembles comptent $32$ *lanes*, quels que soient les coûts $c_A$ et $c_B$** ; seul le temps d'exécution total dépend de $c_A + c_B$. Dans le cas limite d'une divergence à $64$ chemins distincts de même coût, $\eta_{\text{SIMT}} = \frac{1}{64} \approx 1,56\,\%$.


**Formulation du problème et prédictions ($N = 262\,144$, blocs de $256$).**

La grille mobilise $G = \frac{262\,144}{256} = 1\,024$ blocs, soit $N_{\text{waves}} = \frac{262\,144}{64} = 4\,096$ *wavefronts*.

*Spécification du problème.*
L'objectif est de traiter un tableau d'entrée `in` de taille $N = 262\,144$ et de stocker les résultats dans un tableau `out` de même taille, en appliquant :

* **Une première opération $A$** (boucle de $32$ itérations) sur exactement **$N / 2$ éléments** ;
* **Une seconde opération $B$** (boucle de $32$ itérations) sur les **$N / 2$ éléments restants**.

*Choix de conception : provoquer la divergence puis la corriger.*
Pour répartir ces deux moitiés de travail sur la grille GPU tout en conservant des accès mémoire contigus (`in[idx]` $\to$ `out[idx]`), deux stratégies s'opposent :

1. **Approche naïve (partitionnement par parité de *lane*) :**  
   Chaque thread teste la parité de son indice global (`if (idx % 2 == 0)`) pour choisir entre l'opération $A$ et l'opération $B$. Bien que cette répartition assure exactement $N / 2$ opérations de chaque type, elle entrelace les deux chemins d'exécution à l'intérieur de chaque *wavefront* de $64$ *lanes* ($32$ *lanes* paires et $32$ *lanes* impaires), provoquant une divergence systématique et une sérialisation des calculs ($\eta_{\text{SIMT}} = 50$ %).
2. **Approche optimisée (partitionnement contigu par blocs de *wavefronts*) :**  
   On attribue la première moitié de la grille (`idx < N / 2`, soit $2\,048$ *wavefronts*) exclusivement à l'opération $A$ et la seconde moitié (`idx >= N / 2`, soit $2\,048$ *wavefronts*) exclusivement à l'opération $B$. Comme la frontière $N / 2 = 131\,072$ est un multiple de $W = 64$, toutes les *lanes* d'un même *wavefront* exécutent la même branche ($\eta_{\text{SIMT}} = 100$ %) tout en préservant des accès mémoire coalescés (*stride-1*).

Dans un premier temps, nous implémentons volontairement la **première approche (naïve)** afin de provoquer ce *bottleneck* de divergence et d'évaluer la réaction des profilers face à ce défaut contrôlé.

| Variante | Mécanisme de répartition | *Wavefronts* divergents prédits | Branches divergentes | Efficience SIMT ($\eta_{\text{SIMT}}$) |
|:-------------------------|:-------------------------------------|:-----------------------------:|:--------------------:|:--------------------------:|
| **1. Naïve (`div_poly_naive`)** | Parité de *lane* (`idx % 2 == 0`) | $4\,096 / 4\,096$ (100 %) | $4\,096$ | 50 % |
| **2. Optimisée** | Partitionnement contigu (`idx < N / 2`) | $0 / 4\,096$ (0 %) | $0$ | 100 % |

*(Note : La valeur `4 096` dans la colonne « Branches divergentes » désigne un embranchement divergent par wavefront ; ce nombre ne correspond pas au compteur matériel `SQ_INSTS_BRANCH`, qui comptabilise toutes les instructions de branchement exécutées, divergentes ou non.)*

#### 3.1.2 Résultats de `div_poly_naive`


**Conditions expérimentales.**

Les mesures ont été réalisées sur un GPU **AMD Instinct MI210 (`gfx90a`)** sous **ROCm 7.2.3** (version installée sur le cluster Vesta).

Le binaire a été compilé et profilé avec les commandes suivantes :

```bash
# Compilation
hipcc -O3 -Iinclude --offload-arch=gfx90a \
      src/divergenceWavefront/div_poly_naive.cpp -o div_poly_naive

# Profilage matériel avec rocprofv3
rocprofv3 --pmc SQ_WAVES SQ_INSTS_BRANCH SQ_INSTS_VALU \
          -- ./div_poly_naive 1
```

*(Note : Le choix de retenir uniquement `rocprofv3` pour cette analyse intra-kernel, ainsi que les limites rencontrées avec les autres profilers de l'environnement ROCm 7.2.3, est présenté en section 4.)*


**Validation numérique et mesures matérielles avec `rocprofv3`.**

Conformément à notre protocole, les résultats calculés sur le GPU ont été d'abord validés par rapport à la référence séquentielle CPU (`Validation : PASS` pour $N = 262\,144$).

Le noyau `polyDivergentKernel` a été exécuté sur une grille de $262\,144$ threads (soit $4\,096$ *wavefronts* de $64$ *lanes*). Les compteurs matériels relevés par `rocprofv3` sont les suivants :

| **Métrique / Compteur matériel (`rocprofv3`)** | **Valeur mesurée (`-O3`)** | **Ratio par *wavefront*** |
|-----------------------------------------------------|--------------------|-------------------|
| `SQ_WAVES` (*wavefronts* exécutés) | `4 096` | `1,0` |
| `SQ_INSTS_BRANCH` (instructions de branchement totales) | `4 096` | `1,0` |
| `SQ_INSTS_VALU` (instructions vectorielles) | `196 608` | `48,0` |
| Registres (`VGPR` / `SGPR` / `Scratch`) | `8` / `16` / `0 B` | — |


Ces mesures contredisent le modèle théorique établi au départ. Si les $4\,096$ *wavefronts* avaient divergé et sérialisé les deux boucles de $32$ itérations exécutées l'une après l'autre (avec au moins une instruction vectorielle par itération), le compteur `SQ_INSTS_BRANCH` aurait dépassé `4 096` (cumulant la garde de bornes et les branchements de boucle) et `SQ_INSTS_VALU` aurait dépassé $64$ instructions par *wavefront*. Or, on relève seulement `48,0` instructions vectorielles et `1,0` branchement uniforme par *wavefront*.


**Inspection du code assembleur (ISA `gfx90a`).**

Avant de conclure sur le comportement du profiler, nous avons inspecté le code assembleur (ISA `gfx90a`) généré par `hipcc --save-temps` aux niveaux d'optimisation `-O1` et `-O3` :

| **Niveau d'optimisation (`hipcc`)** | **`s_cbranch` (sauts)** | **`s_and_saveexec` (masque `EXEC`)** | **`v_cndmask` (sélection)** | **`v_fma` (FMA déroulés)** | **Comportement déduit de l'assembleur** |
|-----------------------------|-----------------|----------------------------|---------------------|--------------------|------------------------------------------------------------|
| **`-O1`** | `5` | `2` | `0` | `2` | **Divergence SIMT (déduite du code) :** sérialisation des deux boucles et manipulation du masque `EXEC`. |
| **`-O3`** | `1` | `1` | `2` | `32` | **Exécution linéaire :** sélection des coefficients par prédication (`v_cndmask_b32`) et déroulage des $32$ `FMA`. |

L'absence de divergence à `-O3` **se déduit de l'assembleur généré** : le code exécuté sur le GPU ne contient aucun saut conditionnel autre que celui du `if(idx < N)`.

À `-O1`, le code machine généré présente les instructions caractéristiques d'une divergence SIMT (`s_and_saveexec_b64` et `s_cbranch`), bien que cette configuration n'ait pas fait l'objet d'une mesure dynamique sur le GPU. À l'inverse, à `-O3`, le code produit est **compatible avec une optimisation de type *if-conversion*** : les deux branches effectuant la même opération affine `x = x * a + b` avec des coefficients dépendant de la parité de `idx`, le compilateur sélectionne `a` et `b` en amont via `v_cndmask_b32`, puis déroule le calcul en une passe linéaire de $32$ instructions `v_fma_f32`.

Cette observation suggère qu'un diagnostic de divergence gagnerait à s'appuyer sur le code généré, croisé avec une mesure du taux de *lanes* actives, plutôt que sur le code source seul.

Enfin, cette explication n'est que partielle, car rien ne garantit pour le moment que `rocprofv3` saura traquer la divergence si celle-ci subsiste effectivement dans le code assembleur à `-O3`. Cela motive notre prochaine mini-app (`div_asym_naive`), qui reposera sur une asymétrie des opérations entre les deux branches (appels à des fonctions distinctes telles que `sinf` et `sqrtf`), afin de rendre la prédication moins avantageuse pour le compilateur , et l'assembleur généré sera de nouveau inspecté pour le vérifier.



#### 3.1.3 Résultats de `div_asym_naive` et `div_asym_opt`

**Conditions expérimentales.**

Les mesures ont été réalisées sur un GPU **AMD Instinct MI210 (`gfx90a`)** sous **ROCm 7.2.3** pour une grille de $262\,144$ threads ($4\,096$ *wavefronts* de $64$ *lanes*).

Les deux binaires ont été compilés et profilés avec les commandes suivantes :

```bash
# Compilation
hipcc -O3 -Iinclude --offload-arch=gfx90a \
      src/divergenceWavefront/div_asym_naive.cpp -o div_asym_naive
hipcc -O3 -Iinclude --offload-arch=gfx90a \
      src/divergenceWavefront/div_asym_opt.cpp -o div_asym_opt

# Profilage matériel avec rocprofv3
rocprofv3 --kernel-trace \
          --pmc SQ_WAVES SQ_INSTS_BRANCH SQ_INSTS_VALU SQ_INSTS_SALU \
          -- ./div_asym_naive 1

rocprofv3 --kernel-trace \
          --pmc SQ_WAVES SQ_INSTS_BRANCH SQ_INSTS_VALU SQ_INSTS_SALU \
          -- ./div_asym_opt 1
```

**Inspection du code assembleur (ISA `gfx90a`) à `-O3`.**

Afin de vérifier que la variante asymétrique (`sinf` pour les indices pairs, `sqrtf` pour les indices impairs) contourne la prédication observée sur `polyDivergentKernel`, nous avons inspecté le code assembleur généré par `hipcc --save-temps` à **`-O3`** :

| **Noyau (`-O3`, `gfx90a`)** | **`s_cbranch` (sauts)** | **`s_and_saveexec` (masque `EXEC`)** | **Comportement déduit de l'assembleur** |
|------------------------------------|-----------------|----------------------------|------------------------------------------------------------|
| **`polyDivergentKernel` (`div_poly_naive`)** | `1` | `1` | **Exécution linéaire :** sélection des coefficients par `v_cndmask_b32`. |
| **`asymDivergentKernel` (`div_asym_naive`)** | **`6`** | **`3`** | **Divergence SIMT (déduite de l'assembleur) :** sérialisation des deux boucles et bascules du masque `EXEC`. |


**Mesures matérielles et comparaison (`div_asym_naive` vs `div_asym_opt`).**

Les deux noyaux ont été validés par rapport à la référence séquentielle CPU (`Validation : PASS` pour $N = 262\,144$). Le temps d'exécution GPU a été moyenné sur $500$ exécutions via `hipEvent_t` (après $10$ exécutions de *warm-up*), et les compteurs matériels relevés avec `rocprofv3` :

| **Métrique / Compteur (`-O3`, MI210)** | **`div_asym_naive` (`asymDivergentKernel`)** | **`div_asym_opt` (`asymConvergentKernel`)** | **Variation / Gain** |
|---------------------------------------|------------------------------------|-----------------------------------|------------------|
| **Temps moyen GPU (`hipEvent_t`, 500 runs)** | **`45,89 µs`** | **`23,49 µs`** | **`-48,8 %` ($\times 1,95$)** |
| **`SQ_WAVES` (total grille)** | `4 096` | `4 096` | Identique |
| **`SQ_INSTS_BRANCH` (total / par *wavefront*)** | `540 672` (`132,0` / wave) | **`276 480` (`67,5` / wave)** | **`-48,9 %` ($\div 1,96$)** |
| **`SQ_INSTS_VALU` (total / par *wavefront*)** | `6 373 376` (`1 556,0` / wave) | **`3 207 168` (`783,0` / wave)** | **`-49,7 %` ($\div 1,99$)** |
| **`SQ_INSTS_SALU` (total / par *wavefront*)** | `876 544` (`214,0` / wave) | **`464 896` (`113,5` / wave)** | **`-47,0 %` ($\div 1,89$)** |
| **Registres (`VGPR` / `SGPR` / `Scratch`)** | `28` / `32` / `0 B` | `28` / `32` / `0 B` | Identique |


**Confrontation au modèle théorique.**

**Modèle de décomposition.** Pour un compteur donné, on note $c_0$ le nombre d'instructions communes aux deux chemins par *wavefront* (chargement, garde de bornes, test, écriture), et $c_A, c_B$ celles des chemins `sinf` et `sqrtf`. Si chaque *wavefront* de `div_asym_naive` exécute les deux chemins, sa valeur vaut $c_0 + c_A + c_B$. Dans `div_asym_opt`, la moitié des *wavefronts* exécute $A$ et l'autre moitié $B$, d'où une valeur moyenne de $c_0 + \frac{c_A + c_B}{2}$. Les deux mesures donnent un système de deux équations dont on tire $c_0$ et $c_A + c_B$. Le même raisonnement, appliqué aux temps, prédit un rapport de $2$ quels que soient les coûts relatifs de $A$ et $B$, sous l'hypothèse que le temps d'exécution est dominé par le calcul.

| **Compteur** | **$c_0$** | **$c_A + c_B$** |
|-----------------------------------------|--------|--------|
| Branchements (`SQ_INSTS_BRANCH`) | `3` | `129` |
| Instructions vectorielles (`SQ_INSTS_VALU`) | `10` | `1 546` |
| Instructions scalaires (`SQ_INSTS_SALU`) | `13` | `201` |

1. **Sérialisation des deux branches :**  
   D'après le modèle ci-dessus, la comparaison des compteurs matériels entre `div_asym_naive` et `div_asym_opt` est compatible avec l'exécution en série des deux chemins dans la version naïve : les valeurs de $c_0$ obtenues (`3`, `10` et `13`) sont petites et positives, ce qui est cohérent avec le coût fixe des instructions communes aux branches.

2. **Compatibilité avec le modèle SIMT :**  
   En alignant la frontière du test sur la taille du *wavefront* (`idx < N / 2`), toutes les *lanes* d'un même *wavefront* suivent le même chemin d'exécution ($\eta_{\text{SIMT}} = 100$ % déduit du découpage et de l'assembleur, contre $\eta_{\text{SIMT}} = 50$ % pour la version naïve) tout en conservant des accès mémoire coalescés (*stride-1*). Le gain mesuré sur le temps d'exécution ($\frac{45,89}{23,49} = 1,95$, soit un rapport proche de $2$) est conforme à la prédiction du modèle ci-dessus.




#### 3.1.4 Mini-app en cours : transferts PCIe et recouvrement asynchrone


**Modèle physique des transferts Hôte $\leftrightarrow$ GPU.**

Sur un nœud équipé d'une carte **AMD Instinct MI210**, les données résidant en mémoire centrale (RAM CPU) transitent vers la mémoire globale du GPU (HBM2e) via le bus **PCIe Gen4 x16**, dont la bande passante crête théorique est de $31,5\text{ Go/s}$ par sens, contre $1\,638\text{ Go/s}$ pour la mémoire HBM interne (source : fiche technique AMD Instinct MI210).

Deux mécanismes limitent les performances lors des échanges CPU–GPU :

1. **Mémoire paginable vs mémoire verrouillée (*Pinned Memory*) :**  
   Le contrôleur DMA (*Direct Memory Access*) du GPU requiert des adresses physiques fixes en mémoire centrale. Or, une allocation standard (`malloc`, `std::vector`) repose sur de la mémoire paginable (*pageable*), pour laquelle le système d'exploitation ne garantit pas la fixité des pages physiques. Le *runtime* ROCm doit donc copier les données vers un tampon interne verrouillé (*staging buffer*) avant de déclencher le transfert DMA. L'hypothèse retenue est que cette copie intermédiaire dégrade sensiblement le débit effectif par rapport à une allocation verrouillée directement via `hipHostMalloc`, ce que nos mesures permettront de quantifier.
2. **Exécution synchrone vs recouvrement par *streams* :**  
   L'appel `hipMemcpy` bloque le thread CPU jusqu'à la fin du transfert. Enchaîner séquentiellement transfert entrant (H2D), calcul (*kernel*) et transfert sortant (D2H) sur $M$ tronçons empêche tout recouvrement :
   $$T_{\text{sync}} = \sum_{i=1}^{M} \left( T_{\text{H2D}, i} + T_{\text{kernel}, i} + T_{\text{D2H}, i} \right) = T_{\text{H2D}} + T_{\text{kernel}} + T_{\text{D2H}}$$
   En répartissant les $M$ tronçons sur plusieurs files d'exécution (`hipStream_t`) avec `hipMemcpyAsync`, les transferts et le calcul peuvent se superposer (*pipelining*), à l'exception du premier transfert entrant ($T_{\text{H2D}, 1}$) et du dernier transfert sortant ($T_{\text{D2H}, M}$) qui bornent le remplissage et la vidange du pipeline :
   * **Avec un seul moteur de copie actif** (les transferts H2D et D2H se succèdent sur le bus, soit $T_{\text{PCIe}} = T_{\text{H2D}} + T_{\text{D2H}}$) :
     $$T_{\text{async, 1 moteur}} \gtrsim \max(T_{\text{PCIe}},\; T_{\text{kernel}}) + T_{\text{H2D}, 1} + T_{\text{D2H}, M}$$
   * **Avec deux moteurs de copie indépendants** (exécution simultanée H2D et D2H en *full-duplex*) :
     $$T_{\text{async, 2 moteurs}} \gtrsim \max(T_{\text{H2D}},\; T_{\text{kernel}},\; T_{\text{D2H}}) + T_{\text{H2D}, 1} + T_{\text{D2H}, M}$$


**Formulation du Problème et Protocole d'Isolation des Variables.**

*Spécification du problème algorithmique et calibrage.*
On traite un vecteur de $N = 16\,777\,216$ flottants simple précision ($64\text{ Mo}$) découpé en **$M = 16$ tronçons (*chunks*)** de $1\,048\,576$ éléments ($4\text{ Mo}$ chacun), en appliquant sur chaque élément une boucle de calcul (`sinf(x * 1.001f) + 0.5f`).

En négligeant le remplissage et la vidange du pipeline, le gain maximal du recouvrement seul (à allocation verrouillée fixée) est borné selon le nombre de moteurs de copie actifs :

* **Avec un seul moteur de copie actif** ($T_{\text{PCIe}} = T_{\text{H2D}} + T_{\text{D2H}}$) :
  $$\text{Gain}_{\text{1 moteur}} = \frac{T_{\text{PCIe}} + T_{\text{kernel}}}{\max(T_{\text{PCIe}},\; T_{\text{kernel}})} \le 2$$
  avec égalité uniquement lorsque $T_{\text{PCIe}} = T_{\text{kernel}}$.

* **Avec deux moteurs de copie indépendants** (exécution simultanée H2D et D2H) :
  $$\text{Gain}_{\text{2 moteurs}} = \frac{T_{\text{H2D}} + T_{\text{kernel}} + T_{\text{D2H}}}{\max(T_{\text{H2D}},\; T_{\text{kernel}},\; T_{\text{D2H}})} \le 3$$
  avec égalité uniquement lorsque $T_{\text{H2D}} = T_{\text{kernel}} = T_{\text{D2H}}$.
Par conséquent, le nombre d'itérations de `sinf` dans le noyau sera calibré après une mesure préalable séparée de $T_{\text{PCIe}}$ et $T_{\text{kernel}}$ sur la MI210, afin d'équilibrer les deux durées et de rendre l'effet du recouvrement mesurable.

*Les trois variantes prévues (isolation des facteurs).*
Pour ne pas modifier simultanément l'allocation mémoire et le mode d'exécution, trois variantes sont définies :

1. **`pcie_sync_naive` (référence naïve) :**  
   Allocation paginable (`std::vector<float>`) et boucle séquentielle sur les $16$ tronçons avec `hipMemcpy` synchrone (H2D $\to$ noyau $\to$ D2H).
2. **`pcie_pinned_sync` (variante intermédiaire) :**  
   Allocation verrouillée (`hipHostMalloc`) conservant l'exécution séquentielle synchrone (`hipMemcpy`). La comparaison `pcie_sync_naive` $\to$ `pcie_pinned_sync` isole uniquement le gain de la mémoire verrouillée.
3. **`pcie_async_opt` (variante optimisée) :**  
   Allocation verrouillée (`hipHostMalloc`) combinée à une distribution circulaire sur **$S = 4$ *streams* HIP** (`hipMemcpyAsync` + lancement asynchrone du noyau). La comparaison `pcie_pinned_sync` $\to$ `pcie_async_opt` isole uniquement le gain du recouvrement.

| Variante | Allocation Hôte | Mode d'exécution | Facteur isolé | Borne théorique du temps total |
| :---------------------- | :----------------: | :----------------: | :------------: | :------------------------------: |
| `pcie_sync_naive` | Paginable (`std::vector`) | `hipMemcpy` (synchrone) | Référence | $T_{\text{PCIe, paginable}} + T_{\text{kernel}}$ |
| `pcie_pinned_sync` | Verrouillée (`hipHostMalloc`) | `hipMemcpy` (synchrone) | Effet mémoire *pinned* seul | $T_{\text{PCIe, pinned}} + T_{\text{kernel}}$ |
| `pcie_async_opt` | Verrouillée (`hipHostMalloc`) | `hipMemcpyAsync` ($4$ *streams*) | Effet recouvrement seul | $\gtrsim \max(T_{\text{PCIe, pinned}}, T_{\text{kernel}}) + T_{\text{H2D},1} + T_{\text{D2H},M}$ |


**Méthode de Validation Expérimentale Prévue.**

Outre la mesure du temps total par événements matériels (`hipEvent_t`), le recouvrement effectif entre les transferts et le calcul sera vérifié directement sur la chronologie d'exécution générée par :

```bash
rocprofv3 --kernel-trace --memory-copy-trace -- ./pcie_async_opt
```

Cette trace permet d'observer le chevauchement temporel des intervalles `[Start, End]` des copies H2D/D2H et des exécutions du noyau sur les différents *streams*.




### 3.2 Copy2D en HIP (F. Ponturat)

Micro-benchmark de copie de tableau 2D implémenté en HIP, décliné en plusieurs variantes, avec des scripts d'exécution et de profilage ; ces variantes ont été profilées sur la MI210.

### 3.3 (M. Abdennour)

*À compléter.*

## 4. Analyse critique des profilers

### 4.1 `RATELProf` : déploiement et exécution sur `ROCm 7.2.3`

**Commandes exécutées et erreurs rencontrées.**
Lors de la tentative d'installation depuis le dépôt GitHub sur le nœud frontal de Vesta (`module load rocm/7.2.3 cmake/4.3.3 openmpi/5.0.11.rocm-7.2.3`), deux blocages sont survenus :

1. **Incompatibilité de version Lua :**  
   La fonction C `luaL_register` ayant été supprimée de l'API Lua à partir de la version 5.2, l'exécution du script de configuration (`lua sett_install.lua`) avec l'interpréteur système (`Lua 5.4`) a échoué avec l'erreur :
   ```text
   undefined symbol: luaL_register
   ```
2. **Incompatibilité de la branche `main` avec `ROCm 7.2.3` :**  
   La compilation C++ (`make -j4`) sur la branche par défaut a échoué avec l'erreur :
   ```text
   fatal error: hsa/hsa_ven_amd_aqlprofile.h: No such file or directory
   ```

**Contournement appliqué et commandes validées.**
Le déploiement a abouti en compilant localement **Lua 5.1.5** (`INSTALL_TOP=$HOME/.local/lua51`) et en basculant sur la branche **`pre-release`** de `RATELProf` (commit `cfcd872`). L'outil a ensuite été exécuté sur `div_poly_naive` via Slurm :

```bash
ratelprof profile -o rapport.rprof-rep -- ./div_poly_naive
ratelprof summarize rank_0_rapport.rprof-rep
ratelprof analyze rank_0_rapport.rprof-rep
```

**Constat expérimental.**

* `ratelprof summarize` rapporte uniquement les appels d'API côté hôte (`hipMalloc`, `hipMemcpy`, `hipLaunchKernelGGL`, `hipDeviceSynchronize`).
* `ratelprof analyze` signale l'utilisation de copies synchrones (`hipMemcpy`) et suggère le recours aux transferts asynchrones.
* Dans notre utilisation avec ces options, aucun compteur interne au noyau n'a été rapporté ; nous n'avons pas déterminé si l'outil permet d'en collecter via d'autres options.


### 4.2 `Omniperf` / `rocprof-compute`

**Vérification sur Vesta.**
Sous `module load rocm/7.2.3`, l'exécution de `rocprof-compute --version` a échoué dès le lancement avec l'erreur :
```text
No module named 'pandas'
[ERROR] The 'astunparse==1.6.2' package was not found in the current execution environment.
[...]
Please verify all of the python dependencies called out in the requirements file
are installed locally prior to running rocprofiler-compute.
See: /opt/rocm-7.2.3/libexec/rocprofiler-compute/requirements.txt
```
Il s'agit d'une limite liée à l'environnement Python du cluster et non d'un défaut de l'outil lui-même. En perspective, l'installation des dépendances listées dans `/opt/rocm-7.2.3/libexec/rocprofiler-compute/requirements.txt` au sein d'un environnement virtuel utilisateur (`venv`) permettrait d'exécuter `rocprof-compute` sur nos noyaux, notamment pour relever la métrique *VALU Active Threads* utile à la quantification directe de la divergence SIMT.


### 4.3 `rocprofv3` (`ROCm 7.2.3`)

**Commandes exécutées.**
```bash
rocprofv3 --kernel-trace \
          --pmc SQ_WAVES SQ_INSTS_BRANCH SQ_INSTS_VALU SQ_INSTS_SALU \
          -- ./div_asym_naive 1
```

**Particularités observées à l'usage.**

1. **Durée relevée pendant la collecte de compteurs :**  
   Sous `rocprofv3` avec collecte de compteurs, la durée relevée dans la trace (48,64 à 50,40 µs) est supérieure à la moyenne mesurée sans profiler via `hipEvent_t` (45,89 µs). Cet écart peut provenir de la collecte elle-même et du fait que les lancements tracés incluent les premiers du programme ; les mesures de durée sont donc effectuées séparément, sans collecte de compteurs.
2. **Format de sortie par défaut (`rocpd` SQLite) :**  
   Par défaut (que l'on indique un répertoire de sortie avec `-d` ou non), `rocprofv3` génère une base SQLite (`*_results.db` au format `rocpd`) dans laquelle chaque compteur matériel est réparti sur $8$ entrées par *dispatch* (par exemple `SQ_WAVES = 512.0` sur chacune des $8$ entrées, nécessitant une agrégation `SUM(counter_value)` sur la vue `pmc_events` pour obtenir le total de `4 096` *wavefronts*).
3. **Export CSV (`--output-format csv`) :**  
   En activant explicitement `--output-format csv`, les compteurs dans `*_counter_collection.csv` sont déjà agrégés sur l'ensemble du GPU et accompagnés des métadonnées d'allocation du noyau (`VGPR`, `SGPR`, `Scratch`, `LDS`) dans `*_kernel_trace.csv`.
4. **Interprétation des compteurs :**  
   `rocprofv3` fournit des compteurs matériels bruts sans diagnostic automatique de divergence. L'identification d'un goulot interne nécessite de croiser ces relevés avec l'inspection de l'assembleur (`hipcc --save-temps`) ou de les comparer à une variante optimisée.



### 4.4 Synthèse comparative

| **Outil** | **Ce qu'il a permis de mesurer** | **Limite observée** | **Origine de la limite** |
|--------------------------------|------------------------------------------------------------|------------------------------------------------------------|------------------------------------------------------------|
| **`rocprofv3`** | Compteurs matériels internes (`SQ_WAVES`, `SQ_INSTS_*`) et allocation de registres (`VGPR`, `SGPR`, `Scratch`). | Compteurs bruts sans diagnostic automatique de divergence ; durée plus élevée sous collecte `--pmc` (cause non isolée) ; sortie SQLite fragmentée en $8$ entrées par défaut. | **Outil** (conception de bas niveau et format par défaut) |
| **`RATELProf`** (`pre-release`, `cfcd872`) | Appels d'API hôte (`hipMalloc`, `hipMemcpy`, `hipLaunchKernelGGL`) et détection des copies synchrones. | Incompatibilité avec Lua 5.4 et la branche `main` sous ROCm 7.2.3 ; aucun compteur intra-kernel relevé avec les options utilisées. | **Outil** (dépendances, branche `main` non à jour) / **Non déterminée** (compteurs) |
| **`rocprof-compute`** (`Omniperf`) | Non exécuté à ce stade. | Échec au lancement par absence des bibliothèques Python requises (`pandas`, `astunparse`, etc.). | **Environnement** (dépendances Python absentes sur le cluster) |


*Le profileur système `rocprof-sys-run` n'a pas encore été évalué ; il est prévu pour la suite, notamment pour la chronologie des transferts et des noyaux de la mini-app PCIe.*

## 5. Suite envisagée

* Mini-app PCIe (section 3.1.4) : calibrage, implémentation des trois variantes et vérification du recouvrement sur la chronologie `rocprofv3`.
* Mesure directe de l'efficience SIMT par la métrique *VALU Active Threads* de `rocprof-compute`, après installation de ses dépendances Python.
* Évaluation de `rocprof-sys-run`.
* Nouvelle mesure de la durée de `div_poly_naive` dans les mêmes conditions que les autres variantes (chauffe et moyenne sur plusieurs exécutions).
* Nouvelles mini-apps ciblant d'autres goulots, et compléments des autres benchmarks du groupe (variantes OpenMP de Copy2D, convolution 2D, SpMV).


## 6. Conclusion

Cette première période a permis de mettre en place l'environnement de travail sur la MI210 et une démarche commune : prédire, valider, mesurer, puis confronter les mesures au modèle et au code généré. Sur la divergence de *wavefront*, cette démarche a montré qu'une divergence présente dans le code source peut disparaître du binaire, et que les compteurs de `rocprofv3` ne la signalent pas directement : il a fallu l'assembleur et la comparaison de deux variantes pour l'établir. L'évaluation des autres profilers reste à compléter, en partie à cause de contraintes d'environnement.

## Usage de l'IA

**Kocouvi Klaüs Koudri :** j'ai utilisé des assistants d'IA (Gemini et Claude) pour mes parties (sections 1, 3.1 et 4) et pour l'assemblage de ce rapport : relecture critique, explication de notions, mise en forme du document final, aide au choix de mini-apps et de goulots pertinents, susceptibles de mettre un profiler en défaut. Voici quelques-uns des prompts que j'ai utilisés :

* « Ne plus dire que les types d'opérations doivent être classés selon la parité des indices de tableaux, mais dire qu'on veut juste faire N/2 opérations d'un type et N/2 d'un autre type. » (reformulation du problème algorithmique pour éliminer l'accès mémoire de pas 2).
* « Je dois bien comprendre ce truc, commence par me l'expliquer plus en profondeur : cela me donne les outils de critique vis-à-vis de ce que tu me proposes. » (appropriation du modèle PCIe et de l'isolation des variables avant toute rédaction).
* « Déjà, est-ce que ce temps sert à quelque chose actuellement, vu qu'il n'est comparé à rien ? » (retrait d'une durée mesurée à froid, non comparable aux autres mesures).