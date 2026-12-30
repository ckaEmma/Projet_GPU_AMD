import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

os.makedirs('reports/figures', exist_ok=True)

# Mesures indépendantes par tronçon de 4 Mo (T_PCIe_pin = 320.48 us)
iters = np.array([8, 16, 32, 64, 96, 128, 256, 512])
t_kern_us = np.array([30.19, 55.80, 107.27, 209.85, 314.0, 415.14, 825.65, 1646.91])
t_pcie_us = 320.48
r_vals = t_kern_us / t_pcie_us

# Temps totaux moyens sur 50 runs (64 Mo = 16 tronçons)
t_naive = np.array([6.055, 6.453, 7.286, 8.989, 10.712, 12.278, 18.837, 31.977])
t_pinned = np.array([5.914, 6.314, 7.138, 8.832, 10.449, 12.100, 18.615, 31.663])
t_async = np.array([4.312, 4.460, 4.601, 5.504, 6.981, 8.730, 14.144, 26.658])

gain_meas = t_pinned / t_async

# Modèles théoriques exacts pour M = 16 tronçons (incluant remplissage/vidange)
M = 16
r_dense = np.logspace(-1.1, 0.75, 250)
gain_1m = (M * (1.0 + r_dense)) / ((M - 1) * np.maximum(1.0, r_dense) + 1.0 + r_dense)
gain_2m = (M * (1.0 + r_dense)) / ((M - 1) * np.maximum(0.5, r_dense) + 1.0 + r_dense)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

ax1.plot(r_vals, t_naive, 'o--', color='#d95f02', label='pcie_sync_naive (Paginable + Sync)')
ax1.plot(r_vals, t_pinned, 's-.', color='#7570b3', label='pcie_pinned_sync (Pinned + Sync)')
ax1.plot(r_vals, t_async, '^-', color='#1b9e77', linewidth=2, label='pcie_async_opt (Pinned + 4 Streams)')
ax1.set_xscale('log')
ax1.set_xlabel('Ratio r = T_kernel / T_PCIe (avec T_PCIe = 320,5 µs/tronçon)')
ax1.set_ylabel('Temps total moyen (ms)')
ax1.set_title('Temps d\'exécution (64 Mo, M = 16 tronçons)')
ax1.grid(True, which='both', linestyle=':', alpha=0.6)
ax1.legend(fontsize=8.5)

ax2.plot(r_dense, gain_2m, ':', color='#2b5c8f', linewidth=1.6, label='Modèle 2 moteurs (M=16, max = 2,67)')
ax2.plot(r_dense, gain_1m, '--', color='#333333', linewidth=1.6, label='Modèle 1 moteur (M=16, max = 1,88)')
ax2.plot(r_vals, gain_meas, '^-', color='#1b9e77', linewidth=2.2, markersize=7, label='Gain mesuré (T_pinned_sync / T_async_opt)')
ax2.axvline(1.0, color='gray', linestyle=':', alpha=0.6)
ax2.set_xscale('log')
ax2.set_ylim(0.9, 2.85)
ax2.set_xlabel('Ratio r = T_kernel / T_PCIe (avec T_PCIe = 320,5 µs/tronçon)')
ax2.set_ylabel('Facteur d\'accélération (Gain)')
ax2.set_title('Confrontation aux modèles théoriques (M = 16)')
ax2.grid(True, which='both', linestyle=':', alpha=0.6)
ax2.legend(fontsize=8.2, loc='upper right')

plt.tight_layout()
plt.savefig('reports/figures/fig_pcie_gain_curve.png', dpi=200)
plt.close()
print("fig_pcie_gain_curve.png mise a jour avec succes !")
