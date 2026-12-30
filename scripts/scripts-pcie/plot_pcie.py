import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

os.makedirs('reports/figures', exist_ok=True)

r_vals = np.array([0.09, 0.17, 0.33, 0.65, 0.98, 1.30, 2.58, 5.14])

t_naive = np.array([6.055, 6.453, 7.286, 8.989, 10.712, 12.278, 18.837, 31.977])
t_pinned = np.array([5.914, 6.314, 7.138, 8.832, 10.449, 12.100, 18.615, 31.663])
t_async = np.array([4.312, 4.460, 4.601, 5.504, 6.981, 8.730, 14.144, 26.658])

gain_meas = t_pinned / t_async
r_dense = np.logspace(-1.1, 0.75, 200)
gain_theo_1m = 1.0 + np.minimum(r_dense, 1.0 / r_dense)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

ax1.plot(r_vals, t_naive, 'o--', color='#d95f02', label='pcie_sync_naive (Paginable + Sync)')
ax1.plot(r_vals, t_pinned, 's-.', color='#7570b3', label='pcie_pinned_sync (Pinned + Sync)')
ax1.plot(r_vals, t_async, '^-', color='#1b9e77', linewidth=2, label='pcie_async_opt (Pinned + 4 Streams)')
ax1.set_xscale('log')
ax1.set_xlabel('Ratio r = T_kernel / T_PCIe (échelle log)')
ax1.set_ylabel('Temps total moyen (ms)')
ax1.set_title('Temps d\'exécution (64 Mo, M=16 tronçons)')
ax1.grid(True, which='both', linestyle=':', alpha=0.6)
ax1.legend(fontsize=8.5)

ax2.plot(r_dense, gain_theo_1m, '--', color='#333333', label='Modèle 1 moteur G(r) = 1 + min(r, 1/r)')
ax2.plot(r_vals, gain_meas, '^-', color='#1b9e77', linewidth=2, markersize=7, label='Gain mesuré (T_pinned_sync / T_async_opt)')
ax2.axvline(1.0, color='gray', linestyle=':', alpha=0.7)
ax2.set_xscale('log')
ax2.set_ylim(0.9, 2.2)
ax2.set_xlabel('Ratio r = T_kernel / T_PCIe (échelle log)')
ax2.set_ylabel('Facteur d\'accélération (Gain)')
ax2.set_title('Confrontation au modèle théorique G(r)')
ax2.grid(True, which='both', linestyle=':', alpha=0.6)
ax2.legend(fontsize=8.5)

plt.tight_layout()
plt.savefig('reports/figures/fig_pcie_gain_curve.png', dpi=200)
plt.close()
