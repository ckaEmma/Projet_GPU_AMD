# Retour d'Expérience sur les Profilers de l'Écosystème ROCm (7.2.3)

**Auteur :** Kocouvi Klaüs KOUDRI  
**Environnement matériel :** Cluster Vesta — AMD Instinct MI210 (`gfx90a`)

---

## 1. `RATELProf` : déploiement et exécution sur `ROCm 7.2.3`

### Commandes exécutées et erreurs rencontrées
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

### Contournement appliqué et commandes validées
Le déploiement a abouti en compilant localement **Lua 5.1.5** (`INSTALL_TOP=$HOME/.local/lua51`) et en basculant sur la branche **`pre-release`** de `RATELProf` (commit `cfcd872`). L'outil a ensuite été exécuté sur `div_poly_naive` via Slurm :

```bash
ratelprof profile -o rapport.rprof-rep -- ./div_poly_naive
ratelprof summarize rank_0_rapport.rprof-rep
ratelprof analyze rank_0_rapport.rprof-rep
```

### Constat expérimental
* `ratelprof summarize` rapporte uniquement les appels d'API côté hôte (`hipMalloc`, `hipMemcpy`, `hipLaunchKernelGGL`, `hipDeviceSynchronize`).
* `ratelprof analyze` signale l'utilisation de copies synchrones (`hipMemcpy`) et suggère le recours aux transferts asynchrones.
* Dans notre utilisation avec ces options, aucun compteur interne au noyau n'a été rapporté ; nous n'avons pas déterminé si l'outil permet d'en collecter via d'autres options.

---

## 2. `Omniperf` / `rocprof-compute`

### Vérification sur Vesta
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

---

## 3. `rocprofv3` (`ROCm 7.2.3`)

### Commandes exécutées
```bash
rocprofv3 --kernel-trace \
          --pmc SQ_WAVES SQ_INSTS_BRANCH SQ_INSTS_VALU SQ_INSTS_SALU \
          -- ./div_asym_naive 1
```

### Particularités observées à l'usage
1. **Perturbation de la durée lors de la collecte de compteurs :**  
   Sous `rocprofv3` avec collecte de compteurs, la durée relevée dans la trace (48,64 à 50,40 µs) est supérieure à la moyenne mesurée sans profiler via `hipEvent_t` (45,89 µs). Cet écart peut provenir de la collecte elle-même et du fait que les lancements tracés incluent les premiers du programme ; les mesures de durée sont donc effectuées séparément, sans collecte de compteurs.
2. **Format de sortie par défaut (`rocpd` SQLite) :**  
   Par défaut (que l'on indique un répertoire de sortie avec `-d` ou non), `rocprofv3` génère une base SQLite (`*_results.db` au format `rocpd`) dans laquelle chaque compteur matériel est réparti sur $8$ entrées par *dispatch* (par exemple `SQ_WAVES = 512.0` sur chacune des $8$ entrées, nécessitant une agrégation `SUM(counter_value)` sur la vue `pmc_events` pour obtenir le total de `4 096` *wavefronts*).
3. **Export CSV (`--output-format csv`) :**  
   En activant explicitement `--output-format csv`, les compteurs dans `*_counter_collection.csv` sont déjà agrégés sur l'ensemble du GPU et accompagnés des métadonnées d'allocation du noyau (`VGPR`, `SGPR`, `Scratch`, `LDS`) dans `*_kernel_trace.csv`.
4. **Interprétation des compteurs :**  
   `rocprofv3` fournit des compteurs matériels bruts sans diagnostic automatique de divergence. L'identification d'un goulot interne nécessite de croiser ces relevés avec l'inspection de l'assembleur (`hipcc --save-temps`) ou de les comparer à une variante optimisée.


---

## 4. Synthèse comparative

| **Outil** | **Ce qu'il a permis de mesurer** | **Limite observée** | **Origine de la limite** |
|---|---|---|---|
| **`rocprofv3`** | Compteurs matériels internes (`SQ_WAVES`, `SQ_INSTS_*`) et allocation de registres (`VGPR`, `SGPR`, `Scratch`). | Compteurs bruts sans diagnostic automatique de divergence ; durée plus élevée sous collecte `--pmc` (cause non isolée) ; sortie SQLite fragmentée en $8$ entrées par défaut. | **Outil** (conception de bas niveau et format par défaut) |
| **`RATELProf`** (`pre-release`, `cfcd872`) | Appels d'API hôte (`hipMalloc`, `hipMemcpy`, `hipLaunchKernelGGL`) et détection des copies synchrones. | Incompatibilité avec Lua 5.4 et la branche `main` sous ROCm 7.2.3 ; aucun compteur intra-kernel relevé avec les options utilisées. | **Outil** (dépendances, branche `main` non à jour) / **Non déterminée** (compteurs) |
| **`rocprof-compute`** (`Omniperf`) | Non exécuté à ce stade. | Échec au lancement par absence des bibliothèques Python requises (`pandas`, `astunparse`, etc.). | **Environnement** (dépendances Python absentes sur le cluster) |

*(Note : Le profileur système **`rocprof-sys-run`** n'a pas encore été évalué ; il est prévu pour la suite de l'étude, notamment pour visualiser la chronologie des transferts et des noyaux de la mini-app PCIe.)*

