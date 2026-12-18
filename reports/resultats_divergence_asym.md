# Résultats et confrontation au modèle théorique : Mini-App 2 (`div_asym_naive` et `div_asym_opt`)

**Auteur :** Kocouvi Klaüs KOUDRI

## 1. Conditions expérimentales

Les mesures ont été réalisées sur un GPU **AMD Instinct MI210 (`gfx90a`)** sous **ROCm 7.2.3** pour une grille de $262\,144$ threads ($4\,096$ *wavefronts* de $64$ *lanes*).

Les deux binaires ont été compilés et profilés avec les commandes suivantes :

```bash
# Compilation
hipcc -O3 -Iinclude --offload-arch=gfx90a src/divergenceWavefront/div_asym_naive.cpp -o div_asym_naive
hipcc -O3 -Iinclude --offload-arch=gfx90a src/divergenceWavefront/div_asym_opt.cpp -o div_asym_opt

# Profilage matériel avec rocprofv3
rocprofv3 --kernel-trace \
          --pmc SQ_WAVES SQ_INSTS_BRANCH SQ_INSTS_VALU SQ_INSTS_SALU \
          -- ./div_asym_naive 1

rocprofv3 --kernel-trace \
          --pmc SQ_WAVES SQ_INSTS_BRANCH SQ_INSTS_VALU SQ_INSTS_SALU \
          -- ./div_asym_opt 1
```
---

## 2. Inspection du code assembleur (ISA `gfx90a`) à `-O3`

Afin de vérifier que la variante asymétrique (`sinf` pour les indices pairs, `sqrtf` pour les indices impairs) contourne la prédication observée sur `polyDivergentKernel`, nous avons inspecté le code assembleur généré par `hipcc --save-temps` à **`-O3`** :

| **Noyau (`-O3`, `gfx90a`)** | **`s_cbranch` (sauts)** | **`s_and_saveexec` (masque `EXEC`)** | **Comportement déduit de l'assembleur** |
|---|---|---|---|
| **`polyDivergentKernel` (`div_poly_naive`)** | `1` | `1` | **Exécution linéaire :** sélection des coefficients par `v_cndmask_b32`. |
| **`asymDivergentKernel` (`div_asym_naive`)** | **`6`** | **`3`** | **Divergence SIMT (déduite de l'assembleur) :** sérialisation des deux boucles et bascules du masque `EXEC`. |

---

## 3. Mesures matérielles et comparaison (`div_asym_naive` vs `div_asym_opt`)

Les deux noyaux ont été validés par rapport à la référence séquentielle CPU (`Validation : PASS` pour $N = 262\,144$). Le temps d'exécution GPU a été moyenné sur $500$ exécutions via `hipEvent_t` (après $10$ exécutions de *warm-up*), et les compteurs matériels relevés avec `rocprofv3` :

| **Métrique / Compteur (`-O3`, MI210)** | **`div_asym_naive` (`asymDivergentKernel`)** | **`div_asym_opt` (`asymConvergentKernel`)** | **Variation / Gain** |
|---|---|---|---|
| **Temps moyen GPU (`hipEvent_t`, 500 runs)** | **`45,89 µs`** | **`23,49 µs`** | **`-48,8 %` ($\times 1,95$)** |
| **`SQ_WAVES` (total grille)** | `4 096` | `4 096` | Identique |
| **`SQ_INSTS_BRANCH` (total / par *wavefront*)** | `540 672` (`132,0` / wave) | **`276 480` (`67,5` / wave)** | **`-48,9 %` ($\div 1,96$)** |
| **`SQ_INSTS_VALU` (total / par *wavefront*)** | `6 373 376` (`1 556,0` / wave) | **`3 207 168` (`783,0` / wave)** | **`-49,7 %` ($\div 1,99$)** |
| **`SQ_INSTS_SALU` (total / par *wavefront*)** | `876 544` (`214,0` / wave) | **`464 896` (`113,5` / wave)** | **`-47,0 %` ($\div 1,89$)** |
| **Registres (`VGPR` / `SGPR` / `Scratch`)** | `28` / `32` / `0 B` | `28` / `32` / `0 B` | Identique |

---

## 4. Confrontation au modèle théorique

**Modèle de décomposition.** Pour un compteur donné, on note $c_0$ le nombre d'instructions communes aux deux chemins par *wavefront* (chargement, garde de bornes, test, écriture), et $c_A, c_B$ celles des chemins `sinf` et `sqrtf`. Si chaque *wavefront* de `div_asym_naive` exécute les deux chemins, sa valeur vaut $c_0 + c_A + c_B$. Dans `div_asym_opt`, la moitié des *wavefronts* exécute $A$ et l'autre moitié $B$, d'où une valeur moyenne de $c_0 + \frac{c_A + c_B}{2}$. Les deux mesures donnent un système de deux équations dont on tire $c_0$ et $c_A + c_B$. Le même raisonnement, appliqué aux temps, prédit un rapport de $2$ quels que soient les coûts relatifs de $A$ et $B$, sous l'hypothèse que le temps d'exécution est dominé par le calcul.

| **Compteur** | **$c_0$** | **$c_A + c_B$** |
|---|---|---|
| Branchements (`SQ_INSTS_BRANCH`) | `3` | `129` |
| Instructions vectorielles (`SQ_INSTS_VALU`) | `10` | `1 546` |
| Instructions scalaires (`SQ_INSTS_SALU`) | `13` | `201` |

1. **Sérialisation des deux branches :**  
   D'après le modèle ci-dessus, la comparaison des compteurs matériels entre `div_asym_naive` et `div_asym_opt` est compatible avec l'exécution en série des deux chemins dans la version naïve : les valeurs de $c_0$ obtenues (`3`, `10` et `13`) sont petites et positives, ce qui est cohérent avec le coût fixe du prologue et de l'épilogue communs aux deux branches.

2. **Compatibilité avec le modèle SIMT :**  
   En alignant la frontière du `if` sur la taille du *wavefront* (`idx < N / 2`), toutes les *lanes* d'un même *wavefront* suivent le même chemin d'exécution ($\eta_{\text{SIMT}} = 100$ % déduit du découpage et de l'assembleur, contre $\eta_{\text{SIMT}} = 50$ % pour la version naïve) tout en conservant des accès mémoire coalescés (*stride-1*). Le gain mesuré sur le temps d'exécution ($\frac{45,89}{23,49} = 1,95$, soit un rapport proche de $2$) est conforme à la prédiction du modèle ci-dessus.
