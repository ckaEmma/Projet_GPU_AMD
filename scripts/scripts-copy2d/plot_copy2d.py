#!/usr/bin/env python3
"""Génère 4 figures scientifiques (300 dpi) depuis results/summary_all.csv."""

import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

CSV_PATH = "results/summary_all.csv"
OUT_DIR = "reports/figures"

VARIANTS = ["hip_v1_baseline", "hip_v2_uncoalesced", "hip_v3_vec4"]

VAR_STYLE = {
    "hip_v1_baseline":    {"label": "v1 baseline (coalescée)", "color": "#0072B2", "marker": "o", "ls": "-"},
    "hip_v2_uncoalesced": {"label": "v2 non coalescée",        "color": "#D55E00", "marker": "^", "ls": "--"},
    "hip_v3_vec4":        {"label": "v3 vectorisée (float4)",  "color": "#009E73", "marker": "s", "ls": "-."},
}

PROF_SERIES = [
    ("base_wall_ms", "Sans profileur (référence)",          "#4D4D4D", ""),
    ("rp_app_ms",    "RATELProf — App Time (interne)",      "#E69F00", ""),
    ("rp_wall_ms",   "RATELProf — Temps mural CLI (total)", "#7B4EA3", "//"),
]

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.fontsize": 9,
})


def val(idx, v, s, key):
    raw = idx.get((v, s), {}).get(key)
    if raw is None or str(raw).strip() == "":
        return float("nan")
    try:
        return float(raw)
    except ValueError:
        return float("nan")


def size_tick(size_str):
    m, n = map(int, size_str.split("x"))
    mib = (2 * m * n * 4) / (1024 ** 2)  # src + dst en float32 (4 o)
    vol = f"{mib / 1024:.0f} Gio" if mib >= 1024 else f"{mib:.0f} Mio"
    return f"{m}²\n({vol})"


def save(fig, fname, note, note_y):
    fig.text(0.5, note_y, note, ha="center", va="top", fontsize=8, color="#555555", style="italic")
    path = os.path.join(OUT_DIR, fname)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.18)
    plt.close(fig)
    print(f"OK : {path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(CSV_PATH, newline="", encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))

    ignored = sorted({r["variant"] for r in all_rows if r.get("variant") not in VARIANTS})
    if ignored:
        print(f"INFO : variante(s) ignorée(s) : {', '.join(ignored)}")

    rows = [r for r in all_rows if r.get("variant") in VARIANTS]
    if not rows:
        raise SystemExit(f"Aucune des variantes {VARIANTS} trouvée dans {CSV_PATH}")

    present = [v for v in VARIANTS if any(r["variant"] == v for r in rows)]
    sizes = sorted({r["size"] for r in rows}, key=lambda s: int(s.split("x")[0]))
    idx = {(r["variant"], r["size"]): r for r in rows}
    x = list(range(len(sizes)))
    x_lbls = [size_tick(s) for s in sizes]
    x_short = [f"{s.split('x')[0]}²" for s in sizes]
    x_title = "Taille de la matrice M = N (volume total src + dst, float32)"

    fig, ax = plt.subplots(figsize=(7.8, 4.7))
    for v in present:
        st = VAR_STYLE[v]
        ax.plot(x, [val(idx, v, s, "r3_kernel_med_us") for s in sizes],
                label=st["label"], color=st["color"], marker=st["marker"],
                linestyle=st["ls"], linewidth=2.1, markersize=6.5,
                markeredgecolor="white", markeredgewidth=0.6)
    ax.set_yscale("log")
    ax.set_xticks(x, x_lbls)
    ax.set_xlabel(x_title, labelpad=6)
    ax.set_ylabel("Temps médian du noyau (µs, échelle log)")
    ax.set_title("Copy2d HIP — Temps d'exécution du noyau GPU (rocprofv3)", pad=32)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="#DDDDDD")
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, color="#EAEAEA")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    save(fig, "fig1_kernel_time.png",
         "Médiane des exécutions tracées (rocprofv3, AMD MI210 gfx90a). Échelle verticale logarithmique.", -0.09)

    fig, ax = plt.subplots(figsize=(7.8, 4.7))
    ymax = 0.0
    for v in present:
        st = VAR_STYLE[v]
        ys = [val(idx, v, s, "r3_bw_gbs") for s in sizes]
        ymax = max([ymax] + [y for y in ys if y == y])
        ax.plot(x, ys, label=st["label"], color=st["color"], marker=st["marker"],
                linestyle=st["ls"], linewidth=2.1, markersize=6.5,
                markeredgecolor="white", markeredgewidth=0.6)
    ax.set_xticks(x, x_lbls)
    ax.set_ylim(0, ymax * 1.15 if ymax else 1)
    ax.set_xlabel(x_title, labelpad=6)
    ax.set_ylabel("Bande passante effective (Go/s, 10⁹ o/s)")
    ax.set_title("Copy2d HIP — Bande passante effective du noyau (rocprofv3)", pad=32)
    ax.grid(True, axis="y", linestyle="-", linewidth=0.6, color="#DDDDDD")
    ax.grid(True, axis="x", linestyle=":", linewidth=0.5, color="#E5E5E5")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    save(fig, "fig2_bandwidth.png",
         "Calculée sur 2 × M × N × 4 octets (1 lecture + 1 écriture) / temps médian du noyau.", -0.09)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), sharey=True)
    bw, gap, ymax_m = 0.24, 0.02, 1.0
    for ax, col, title in zip(
        axes,
        ("fetch_ratio", "write_ratio"),
        ("Lecture : FETCH_SIZE / taille matrice", "Écriture : WRITE_SIZE / taille matrice"),
    ):
        for i, v in enumerate(present):
            st = VAR_STYLE[v]
            ys = [val(idx, v, s, col) for s in sizes]
            off = (i - (len(present) - 1) / 2) * (bw + gap)
            bars = ax.bar([k + off for k in x], [0 if y != y else y for y in ys],
                          width=bw, color=st["color"], edgecolor="white", linewidth=0.6, label=st["label"])
            for b, y in zip(bars, ys):
                if y == y:
                    ymax_m = max(ymax_m, y)
                    if y > 1.015:
                        ax.text(b.get_x() + b.get_width() / 2, y + 0.02, f"{y:.2f}",
                                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=st["color"])
        ax.axhline(1.0, linestyle="--", linewidth=1.1, color="#222222", label="Idéal (1,00 × matrice)")
        ax.set_xticks(x, x_short)
        ax.set_xlabel("Taille de la matrice M = N", labelpad=5)
        ax.set_title(title, pad=8)
        ax.grid(True, axis="y", linestyle="-", linewidth=0.6, color="#DDDDDD")
    axes[0].set_ylabel("Volume transféré / taille d'une matrice")
    axes[0].set_ylim(0, ymax_m * 1.18)
    fig.suptitle("Copy2d HIP — Trafic mémoire normalisé (compteurs PMC rocprofv3)",
                 fontweight="bold", fontsize=12, y=1.03)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.96), ncol=4, frameon=False)
    fig.subplots_adjust(wspace=0.08, top=0.80)
    save(fig, "fig3_memory_traffic.png",
         "1,00 = trafic minimal théorique (1 lecture ou 1 écriture par élément). Sur-trafic > 1,015 annoté.", -0.05)

    fig, axes = plt.subplots(1, len(present), figsize=(4.3 * len(present), 4.5), sharey=True, squeeze=False)
    wb, gap_p, ymax_t = 0.25, 0.02, 0.0
    for ax, v in zip(axes[0], present):
        for i, (col, lbl, color, hatch) in enumerate(PROF_SERIES):
            ys = [val(idx, v, s, col) for s in sizes]
            ymax_t = max([ymax_t] + [y for y in ys if y == y])
            off = (i - 1) * (wb + gap_p)
            ax.bar([k + off for k in x], [0 if y != y else y for y in ys],
                   width=wb, color=color, edgecolor="white", linewidth=0.6, hatch=hatch, label=lbl)
        ax.set_xticks(x, x_short)
        ax.set_xlabel("Taille de la matrice M = N", labelpad=5)
        ax.set_title(VAR_STYLE[v]["label"], pad=8)
        ax.grid(True, axis="y", linestyle="-", linewidth=0.6, color="#DDDDDD")
    axes[0][0].set_ylabel("Temps médian total (ms)")
    axes[0][0].set_ylim(0, ymax_t * 1.15 if ymax_t else 1)
    fig.suptitle("Copy2d HIP — Surcoût de RATELProf par rapport à l'exécution sans profileur",
                 fontweight="bold", fontsize=12, y=1.03)
    handles_p = [Patch(facecolor=c, edgecolor="white", hatch=h, label=l) for _, l, c, h in PROF_SERIES]
    fig.legend(handles=handles_p, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=3, frameon=False)
    fig.subplots_adjust(wspace=0.08, top=0.80)
    save(fig, "fig4_overhead.png",
         "Temps mural médian : exécution nue vs App Time interne RATELProf vs temps total CLI (LD_PRELOAD + I/O).", -0.05)


if __name__ == "__main__":
    main()