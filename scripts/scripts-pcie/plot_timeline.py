import glob, csv, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.makedirs('reports/figures', exist_ok=True)

def load_events(folder):
    m_files = sorted(glob.glob(f'{folder}/*/*_memory_copy_trace.csv'))
    k_files = sorted(glob.glob(f'{folder}/*/*_kernel_trace.csv'))
    events = []
    for mf, kf in zip(m_files, k_files):
        m_rows = list(csv.DictReader(open(mf)))
        k_rows = list(csv.DictReader(open(kf)))
        if len(k_rows) >= 16:
            k_last = k_rows[-16:]
            target_copy_cids = set()
            for r in k_last:
                cid = int(r['Correlation_Id'])
                target_copy_cids.add(cid - 1)
                target_copy_cids.add(cid + 1)
                events.append((int(r['Stream_Id']), int(r['Start_Timestamp']), int(r['End_Timestamp']), 'Kernel'))
            for r in m_rows:
                if int(r['Correlation_Id']) in target_copy_cids:
                    kind = 'H2D' if 'HOST_TO_DEVICE' in r['Direction'] else 'D2H'
                    events.append((int(r['Stream_Id']), int(r['Start_Timestamp']), int(r['End_Timestamp']), kind))
            break
    t0 = min(e[1] for e in events)
    return [(st, (s - t0)/1e6, (e - s)/1e6, k) for st, s, e, k in events]

ev_naive = load_events('trace_pcie_naive')
ev_async = load_events('trace_pcie_opt')

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True)
colors = {'H2D': '#377eb8', 'Kernel': '#4daf4a', 'D2H': '#e41a1c'}

for ax, evs, title in [(ax1, ev_naive, 'pcie_sync_naive (1 stream synchrone — exécution séquentielle)'),
                       (ax2, ev_async, 'pcie_async_opt (4 streams asynchrones — recouvrement pipeline)')]:
    streams = sorted(list(set(e[0] for e in evs)))
    st_map = {s: i for i, s in enumerate(streams)}
    for st, start_ms, dur_ms, kind in evs:
        ax.broken_barh([(start_ms, dur_ms)], (st_map[st] - 0.35, 0.7), facecolors=colors[kind], edgecolor='none')
    ax.set_yticks(range(len(streams)))
    ax.set_yticklabels([f'Stream {s}' for s in streams])
    ax.set_title(title, fontsize=10.5)
    ax.grid(True, axis='x', linestyle=':', alpha=0.6)

ax2.set_xlabel('Temps écoulé depuis le début du passage (ms)')
handles = [plt.Rectangle((0,0),1,1, color=colors[k]) for k in ['H2D', 'Kernel', 'D2H']]
ax1.legend(handles, ['Copie H2D', 'Calcul Kernel', 'Copie D2H'], loc='upper right', ncol=3, fontsize=8.5)

plt.tight_layout()
plt.savefig('reports/figures/fig_pcie_timeline.png', dpi=200)
plt.close()
print("Chronologie exacte par Correlation_Id generee avec succes !")
