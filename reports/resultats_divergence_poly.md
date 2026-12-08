
# Résultats et confrontation au modèle théorique (`div_poly_naive`)

**Auteur :** Kocouvi Klaüs KOUDRI  

---

## Résultats du profiling avec Rocprof v3

Notre mini-app (`div_poly_naive`) a été profilée sur un GPU AMD Instinct MI210 (`gfx90a`) avec **Rocprof v3** pour une grille de 262 144 threads (soit 4 096 *wavefronts* de 64 *lanes*).

| **Métrique / Compteur matériel (`rocprofv3`)** | **Valeur mesurée (`-O3`)** | **Ratio par *wavefront*** |
|---|---|---|
| Temps d'exécution GPU (`End - Start`) | **`7,84 µs`** | — |
| `SQ_WAVES` (*wavefronts* exécutés) | **`4 096`** | `1,0` |
| `SQ_INSTS_BRANCH` (instructions de branchement) | **`4 096`** | **`1,0`** |
| `SQ_INSTS_VALU` (instructions vectorielles) | **`196 608`** | **`48,0`** |
| Registres (`VGPR` / `SGPR` / `Scratch`) | `8` / `16` / `0 B` | — |

*(Note : Le choix de retenir uniquement Rocprof v3 pour cette analyse intra-kernel, ainsi que les limites rencontrées avec les autres profilers de l'environnement ROCm 7.2.3, seront justifiés dans une section dédiée.)*

Cependant, les résultats obtenus ne suivent pas le modèle théorique établi au départ. Le code source implémente bien un embranchement conditionnel `if/else` avec deux boucles de 32 itérations, et l'on s'attendait à voir diverger les 4 096 *wavefronts* au sein d'un même bloc, avec une sérialisation des deux chemins de calcul. Or, Rocprof v3 relève une exécution en **`7,84 µs`** et seulement **`1,0` instruction de branchement par *wavefront*** (`SQ_INSTS_BRANCH = 4 096`), qui correspond uniquement à la garde de bornes `if (idx < N)`. Rocprof v3 aurait-il manqué cette divergence ?

---

## Échec du profiler ou mécanisme inexpliqué ?

En l'état, nous ne pouvons rien conclure sur la fiabilité du profiler, du moins pas avant d'avoir vérifié si le code exécuté par le GPU contient réellement un embranchement. Si l'on s'en tient au rôle d'un profiler, ce dernier ne traque pas les goulots présents dans le code source, mais bien ceux du binaire réellement exécuté par le GPU. Avant toute conclusion, nous avons donc inspecté le code assembleur (ISA `gfx90a`) généré par `hipcc` selon le niveau d'optimisation :

| **Niveau d'optimisation (`hipcc`)** | **`s_cbranch` (sauts)** | **`s_and_saveexec` (masque `EXEC`)** | **`v_cndmask` (prédication)** | **`v_fma` (FMA déroulés)** | **Comportement réel sur le matériel** |
|---|---|---|---|---|---|
| **`-O1`** | **5** | **2** | **0** | **2** | **Vraie divergence :** sérialisation des deux boucles et manipulation du masque `EXEC`. |
| **`-O2` / `-O3`** | **1** | **1** | **2** | **32** | **Convergence par *if-conversion* :** sélection des coefficients par prédication et déroulage linéaire. |

Après analyse du code assembleur, le verdict est clair : Rocprof v3 n'a pas manqué de goulot d'étranglement. Le binaire généré à `-O3` ne contenait aucun embranchement divergent dans la boucle de calcul. Ce phénomène s'explique par le comportement du compilateur : avec l'option `-O3` activée par défaut, LLVM applique une passe d'***if-conversion*** lorsque la structure du code le permet. L'opération effectuée par notre noyau s'écrit globalement sous la forme `x = x * a + b`, où seules les valeurs de `a` et `b` (qui sont des variables constantes) dépendent de la parité de l'indice du thread.

Le compilateur identifie cette parité et sélectionne les coefficients `a` et `b` en amont dans les registres grâce à des instructions de prédication (`v_cndmask_b32`). Ainsi, toutes les *lanes* du *wavefront* exécutent en parallèle et en une seule passe linéaire les 32 instructions `v_fma_f32` déroulées. C'est un mécanisme connu, qui explique en partie pourquoi le profiler affiche un taux de divergence nul.

Sur le plan méthodologique, cette observation montre aussi que l'avertissement le plus utile d'un profiler porterait sur le code généré (ISA), croisé avec une mesure du taux d'*active lanes*, et non sur le code source seul qui produirait ici une fausse alerte.

Enfin, cette explication n'est que partielle, car rien ne garantit pour le moment que Rocprof v3 saura traquer la divergence si celle-ci subsiste effectivement dans le code assembleur à `-O3`. Cela motive directement notre prochaine mini-app (`div_asym_naive`), qui reposera sur une asymétrie structurelle des opérations entre les deux branches (appels à des fonctions distinctes telles que `sinf` et `sqrtf`), afin d'empêcher toute prédication par le compilateur et de forcer l'émission d'un véritable branchement divergent.