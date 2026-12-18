# Résultats et confrontation au modèle théorique (`div_poly_naive`)

**Auteur :** Kocouvi Klaüs KOUDRI  

## 1. Conditions expérimentales

Les mesures ont été réalisées sur un GPU **AMD Instinct MI210 (`gfx90a`)** sous **ROCm 7.2.3** (version installée sur le cluster Vesta).

Le binaire a été compilé et profilé avec les commandes suivantes :

```bash
# Compilation
hipcc -O3 -Iinclude --offload-arch=gfx90a src/divergenceWavefront/div_poly_naive.cpp -o div_poly_naive

# Profilage matériel avec rocprofv3
rocprofv3 --pmc SQ_WAVES SQ_INSTS_BRANCH SQ_INSTS_VALU \
          ./div_poly_naive 1
```

*(Note : Le choix de retenir uniquement `rocprofv3` pour cette analyse intra-kernel, ainsi que les limites rencontrées avec les autres profilers de l'environnement ROCm 7.2.3, fera l'objet d'une section ultérieure.)*

---

## 2. Validation numérique et mesures matérielles avec `rocprofv3`

Conformément à notre protocole, les résultats calculés sur le GPU ont été d'abord validés par rapport à la référence séquentielle CPU (`Validation : PASS` pour $N = 262\,144$).

Le noyau `polyDivergentKernel` a été exécuté sur une grille de $262\,144$ threads (soit $4\,096$ *wavefronts* de $64$ *lanes*). Les compteurs matériels relevés par `rocprofv3` sont les suivants :

| **Métrique / Compteur matériel (`rocprofv3`)** | **Valeur mesurée (`-O3`)** | **Ratio par *wavefront*** |
|---|---|---|
| `SQ_WAVES` (*wavefronts* exécutés) | `4 096` | `1,0` |
| `SQ_INSTS_BRANCH` (instructions de branchement totales) | `4 096` | `1,0` |
| `SQ_INSTS_VALU` (instructions vectorielles) | `196 608` | `48,0` |
| Registres (`VGPR` / `SGPR` / `Scratch`) | `8` / `16` / `0 B` | — |


Ces mesures contredisent le modèle théorique établi au départ. Si les $4\,096$ *wavefronts* avaient divergé et sérialisé les deux boucles de $32$ itérations exécutées l'une après l'autre (avec au moins une instruction vectorielle par itération), le compteur `SQ_INSTS_BRANCH` aurait dépassé `4 096` (cumulant la garde de bornes et les branchements de boucle) et `SQ_INSTS_VALU` aurait dépassé $64$ instructions par *wavefront*. Or, on relève seulement `48,0` instructions vectorielles et `1,0` branchement uniforme par *wavefront*.

---

## 3. Inspection du code assembleur (ISA `gfx90a`)

Avant de conclure sur le comportement du profiler, nous avons inspecté le code assembleur (ISA `gfx90a`) généré par `hipcc --save-temps` aux niveaux d'optimisation `-O1` et `-O3` :

| **Niveau d'optimisation (`hipcc`)** | **`s_cbranch` (sauts)** | **`s_and_saveexec` (masque `EXEC`)** | **`v_cndmask` (sélection)** | **`v_fma` (FMA déroulés)** | **Comportement déduit de l'assembleur** |
|---|---|---|---|---|---|
| **`-O1`** | `5` | `2` | `0` | `2` | **Divergence SIMT (déduite du code) :** sérialisation des deux boucles et manipulation du masque `EXEC`. |
| **`-O3`** | `1` | `1` | `2` | `32` | **Exécution linéaire :** sélection des coefficients par prédication (`v_cndmask_b32`) et déroulage des $32$ `FMA`. |

L'absence de divergence à `-O3` **se déduit de l'assembleur généré** : le code exécuté sur le GPU ne contient aucun saut conditionnel autre que celui du `if(idx < N)`.

À `-O1`, le code machine généré présente les instructions caractéristiques d'une divergence SIMT (`s_and_saveexec_b64` et `s_cbranch`), bien que cette configuration n'ait pas fait l'objet d'une mesure dynamique sur le GPU. À l'inverse, à `-O3`, le code produit est **compatible avec une optimisation de type *if-conversion*** : les deux branches effectuant la même opération affine `x = x * a + b` avec des coefficients dépendant de la parité de `idx`, le compilateur sélectionne `a` et `b` en amont via `v_cndmask_b32`, puis déroule le calcul en une passe linéaire de $32$ instructions `v_fma_f32`.

---
Cette observation suggère qu'un diagnostic de divergence gagnerait à s'appuyer sur le code généré, croisé avec une mesure du taux de `lanes` actives, plutôt que sur le code source seul.

Enfin, cette explication n'est que partielle, car rien ne garantit pour le moment que rocprofv3 saura traquer la divergence si celle-ci subsiste effectivement dans le code assembleur à `-O3`. Cela motive notre prochaine mini-app (`div_asym_naive`), qui reposera sur une asymétrie des opérations entre les deux branches (appels à des fonctions distinctes telles que `sinf` et `sqrtf`), afin de rendre la prédication moins avantageuse pour le compilateur ;l'assembleur généré sera de nouveau inspecté pour le vérifier.