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
(qui travaille sur quoi)

## 3. Travaux réalisés
### 3.1 Divergence de wavefront (K. K. Koudri)
### 3.2 Copy2D, convolution 2D et SpMV (F. Ponturat)
### 3.3 (M. Abdennour — à compléter)
### 3.4 Addition de vecteurs et transposition (E. Chakma, avant son départ)

## 4. Analyse critique des profilers   

## 5. Suite envisagée


## 6. Conclusion

## Usage de l'IA