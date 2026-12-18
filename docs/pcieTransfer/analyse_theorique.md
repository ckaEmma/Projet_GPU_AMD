# Analyse Théorique : Surcoût des Transferts PCIe et Recouvrement Asynchrone

**Auteur :** Kocouvi Klaüs KOUDRI  
**Matériel cible :** AMD Instinct MI210 (`gfx90a`, bus PCIe Gen4 x16)

---

## 1. Modèle physique des transferts Hôte $\leftrightarrow$ GPU

Sur un nœud équipé d'une carte **AMD Instinct MI210**, les données résidant en mémoire centrale (RAM CPU) transitent vers la mémoire globale du GPU (HBM2e) via le bus **PCIe Gen4 x16** (débit théorique unidirectionnel de $31,5\text{ Go/s}$, bien inférieur aux $1\,638\text{ Go/s}$ de la bande passante HBM interne).

Deux mécanismes dégradent les performances lors des échanges CPU–GPU :
1. **Mémoire paginable vs mémoire verrouillée (*Pinned Memory*) :**  
   Lorsque les données hôtes sont allouées via `malloc` ou `std::vector`, le système d'exploitation peut déplacer les pages mémoire à tout moment. Le contrôleur DMA du GPU ne pouvant pas y accéder directement, le *runtime* ROCm doit d'abord copier les données vers un tampon interne verrouillé (*staging buffer*) sur le CPU avant de déclencher le transfert PCIe, ce qui divise par deux le débit effectif. À l'inverse, `hipHostMalloc` verrouille les pages physiques et autorise un transfert DMA direct.
2. **Exécution synchrone vs recouvrement par *streams* :**  
   L'appel `hipMemcpy` bloque le thread CPU jusqu'à la fin complète du transfert. Enchaîner séquentiellement transfert entrant (H2D), calcul (*kernel*) et transfert sortant (D2H) laisse les *Compute Units* du GPU inactifs pendant toute la durée des communications PCIe :
   $$T_{\text{naïf}} = \sum_{i=1}^{M} \left( T_{\text{H2D}, i} + T_{\text{kernel}, i} + T_{\text{D2H}, i} \right)$$
   En découpant le travail en $M$ tronçons indépendants répartis sur plusieurs files d'exécution (`hipStream_t`) avec `hipMemcpyAsync`, le moteur DMA et les *Compute Units* travaillent en parallèle (*pipelining*), bornant le temps total par l'étape dominante :
   $$T_{\text{opt}} \approx \max\left( \sum_{i=1}^{M} T_{\text{H2D}, i},\; \sum_{i=1}^{M} T_{\text{kernel}, i},\; \sum_{i=1}^{M} T_{\text{D2H}, i} \right)$$

---

## 2. Formulation du Problème et Prédictions Quantitatives

### Spécification du problème algorithmique
On souhaite traiter un vecteur de $N = 16\,777\,216$ flottants simple précision ($64\text{ Mo}$) découpé en **$M = 16$ tronçons (*chunks*)** de $1\,048\,576$ éléments ($4\text{ Mo}$ chacun), en appliquant sur chaque élément une transformation non linéaire de $32$ itérations (`sinf(x * 1.001f) + 0.5f`).

### Choix de conception : provoquer l'attente PCIe puis la masquer
1. **Approche naïve (`pcie_sync_naive`) :**  
   Allocation paginable (`std::vector<float>`) et boucle séquentielle sur les $16$ tronçons avec `hipMemcpy` synchrone (H2D $\to$ noyau $\to$ D2H). Le GPU subit $32$ barrières de synchronisation et reste inactif durant l'intégralité des transferts PCIe.
2. **Approche optimisée (`pcie_async_opt`) :**  
   Allocation *pinned* (`hipHostMalloc`) et distribution circulaire (*round-robin*) des $16$ tronçons sur **$S = 4$ *streams* HIP** (`hipMemcpyAsync` + lancement asynchrone du noyau), permettant de superposer les copies H2D/D2H et le calcul sur le GPU.

| Variante | Allocation Hôte | Mode de transfert | Recouvrement PCIe / Calcul | Temps total attendu |
| :--- | :---: | :---: | :---: | :---: |
| **1. Naïve (`pcie_sync_naive`)** | Paginable (`std::vector`) | `hipMemcpy` (synchrone) | Aucun ($0$ %) | $T_{\text{PCIe}} + T_{\text{kernel}}$ |
| **2. Optimisée (`pcie_async_opt`)** | Verrouillée (`hipHostMalloc`) | `hipMemcpyAsync` ($4$ *streams*) | Oui (pipeliné) | $\approx \max(T_{\text{PCIe}}, T_{\text{kernel}})$ |

---

## Journal de Bord (Cahier de Laboratoire — Thème 2)

* **[Phase 1 — Théorie] :** Modélisation du bus PCIe Gen4 x16, du coût de la mémoire paginable et du recouvrement par *streams* HIP. *(Terminé)*
* **[Phase 2 — Implémentation & Profiling Naïf (`pcie_sync_naive`)] :** *(À venir)*
* **[Phase 3 — Optimisation & Re-profiling (`pcie_async_opt`)] :** *(À venir)*
