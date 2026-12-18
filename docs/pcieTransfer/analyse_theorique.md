# Analyse Théorique : Surcoût des Transferts PCIe et Recouvrement Asynchrone

**Auteur :** Kocouvi Klaüs KOUDRI  
**Matériel cible :** AMD Instinct MI210 (`gfx90a`, bus PCIe Gen4 x16)

---

## 1. Modèle physique des transferts Hôte $\leftrightarrow$ GPU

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

---

## 2. Formulation du Problème et Protocole d'Isolation des Variables

### Spécification du problème algorithmique et calibrage
On traite un vecteur de $N = 16\,777\,216$ flottants simple précision ($64\text{ Mo}$) découpé en **$M = 16$ tronçons (*chunks*)** de $1\,048\,576$ éléments ($4\text{ Mo}$ chacun), en appliquant sur chaque élément une boucle de calcul (`sinf(x * 1.001f) + 0.5f`).

En négligeant le remplissage et la vidange du pipeline, le gain maximal du recouvrement seul (à allocation verrouillée fixée) est borné selon le nombre de moteurs de copie actifs :
* **Avec un seul moteur de copie actif** ($T_{\text{PCIe}} = T_{\text{H2D}} + T_{\text{D2H}}$) :
  $$\text{Gain}_{\text{1 moteur}} = \frac{T_{\text{PCIe}} + T_{\text{kernel}}}{\max(T_{\text{PCIe}},\; T_{\text{kernel}})} \le 2$$
  avec égalité uniquement lorsque $T_{\text{PCIe}} = T_{\text{kernel}}$.
* **Avec deux moteurs de copie indépendants** (exécution simultanée H2D et D2H) :
  $$\text{Gain}_{\text{2 moteurs}} = \frac{T_{\text{H2D}} + T_{\text{kernel}} + T_{\text{D2H}}}{\max(T_{\text{H2D}},\; T_{\text{kernel}},\; T_{\text{D2H}})} \le 3$$
  avec égalité uniquement lorsque $T_{\text{H2D}} = T_{\text{kernel}} = T_{\text{D2H}}$.
Par conséquent, le nombre d'itérations de `sinf` dans le noyau sera calibré après une mesure préalable séparée de $T_{\text{PCIe}}$ et $T_{\text{kernel}}$ sur la MI210, afin d'équilibrer les deux durées et de rendre l'effet du recouvrement mesurable.

### Les trois variantes prévues (isolation des facteurs)
Pour ne pas modifier simultanément l'allocation mémoire et le mode d'exécution, trois variantes sont définies :

1. **`pcie_sync_naive` (référence naïve) :**  
   Allocation paginable (`std::vector<float>`) et boucle séquentielle sur les $16$ tronçons avec `hipMemcpy` synchrone (H2D $\to$ noyau $\to$ D2H).
2. **`pcie_pinned_sync` (variante intermédiaire) :**  
   Allocation verrouillée (`hipHostMalloc`) conservant l'exécution séquentielle synchrone (`hipMemcpy`). La comparaison `pcie_sync_naive` $\to$ `pcie_pinned_sync` isole uniquement le gain de la mémoire verrouillée.
3. **`pcie_async_opt` (variante optimisée) :**  
   Allocation verrouillée (`hipHostMalloc`) combinée à une distribution circulaire sur **$S = 4$ *streams* HIP** (`hipMemcpyAsync` + lancement asynchrone du noyau). La comparaison `pcie_pinned_sync` $\to$ `pcie_async_opt` isole uniquement le gain du recouvrement.

| Variante | Allocation Hôte | Mode d'exécution | Facteur isolé | Borne théorique du temps total |
| :--- | :---: | :---: | :---: | :---: |
| **1. `pcie_sync_naive`** | Paginable (`std::vector`) | `hipMemcpy` (synchrone) | Référence | $T_{\text{PCIe, paginable}} + T_{\text{kernel}}$ |
| **2. `pcie_pinned_sync`** | Verrouillée (`hipHostMalloc`) | `hipMemcpy` (synchrone) | Effet mémoire *pinned* seul | $T_{\text{PCIe, pinned}} + T_{\text{kernel}}$ |
| **3. `pcie_async_opt`** | Verrouillée (`hipHostMalloc`) | `hipMemcpyAsync` ($4$ *streams*) | Effet recouvrement seul | $\gtrsim \max(T_{\text{PCIe, pinned}}, T_{\text{kernel}}) + T_{\text{H2D},1} + T_{\text{D2H},M}$ |

---

## 3. Méthode de Validation Expérimentale Prévue

Outre la mesure du temps total par événements matériels (`hipEvent_t`), le recouvrement effectif entre les transferts et le calcul sera vérifié directement sur la chronologie d'exécution générée par :

```bash
rocprofv3 --kernel-trace --memory-copy-trace -- ./pcie_async_opt
```

Cette trace permet d'observer le chevauchement temporel des intervalles `[Start, End]` des copies H2D/D2H et des exécutions du noyau sur les différents *streams*.

---

## Journal de Bord (Cahier de Laboratoire — Thème 2)

* **[Phase 1 — Théorie] :** Modélisation du bus PCIe Gen4 x16, définition des trois variantes pour isoler allocation *pinned* et recouvrement par *streams*, et calcul des bornes théoriques. *(Terminé)*
* **[Phase 2 — Calibrage & Implémentation (`pcie_sync_naive`, `pcie_pinned_sync`, `pcie_async_opt`)] :** *(À venir)*
* **[Phase 3 — Profiling chronologique (`rocprofv3 --kernel-trace --memory-copy-trace`) & Analyse] :** *(À venir )*
