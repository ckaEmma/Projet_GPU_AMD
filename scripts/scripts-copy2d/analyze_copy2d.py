#!/usr/bin/env python3
import csv, glob, os, re, statistics as st

R3, RP = "results/copy2d", "results_ratelprof/copy2d"
OUT = "results/summary_all.csv"

def med(x):
    return st.median(x) if x else None

def ints(path):
    return [int(v) for v in open(path).read().split()] if os.path.exists(path) else []

def to_ms(s):
    m = re.match(r"\s*([\d.]+)\s*(ns|us|µs|ms|s)\b", s or "")
    if not m:
        return None
    return float(m.group(1)) * {"ns": 1e-6, "us": 1e-3, "µs": 1e-3, "ms": 1.0, "s": 1e3}[m.group(2)]

def num(s):
    m = re.match(r"\s*([\d.]+)", s or "")
    return float(m.group(1)) if m else None

def rp(text, name):
    m = re.search(rf"^\s*{re.escape(name)}\s*:\s*(.+?)\s*$", text, re.M)
    return m.group(1) if m else None

rows = []
for vdir in sorted(glob.glob(f"{R3}/*")):
    variant = os.path.basename(vdir)
    for sdir in sorted(glob.glob(f"{vdir}/*x*"), key=lambda p: int(os.path.basename(p).split("x")[0])):
        size = os.path.basename(sdir)
        M, N = map(int, size.split("x"))
        mat = M * N * 4
        row = {"variant": variant, "size": size}

        # rocprofv3 : durée du kernel (une mesure par exécution profilée)
        kd = []
        for f in glob.glob(f"{sdir}/trace/run_*/trace_kernel_trace.csv"):
            with open(f, newline="") as fh:
                for r in csv.DictReader(fh):
                    if "copy2d" in r["Kernel_Name"]:
                        kd.append(int(r["End_Timestamp"]) - int(r["Start_Timestamp"]))
        if kd:
            m_ = med(kd)
            row.update(r3_n=len(kd), r3_kernel_med_us=round(m_ / 1e3, 1),
                       r3_spread_pct=round(100 * (max(kd) - min(kd)) / m_, 1),
                       r3_bw_gbs=round(2 * mat / m_, 1))

        # rocprofv3 : compteurs (FETCH_SIZE et WRITE_SIZE supposés en Kio)
        cnt = {}
        for f in glob.glob(f"{sdir}/counters/pmc_*/pmc_counter_collection.csv"):
            with open(f, newline="") as fh:
                for r in csv.DictReader(fh):
                    if "copy2d" in r["Kernel_Name"]:
                        cnt.setdefault(r["Counter_Name"], []).append(float(r["Counter_Value"]))
        for name, vals in cnt.items():
            row["cnt_" + name] = med(vals)
        for name, key in (("FETCH_SIZE", "fetch_ratio"), ("WRITE_SIZE", "write_ratio")):
            if name in cnt:
                row[key] = round(med(cnt[name]) * 1024 / mat, 3)   # 1.0 = une matrice

        # temps mur baseline
        base = ints(f"{sdir}/baseline/wall_ns.txt")
        if base:
            row["base_wall_ms"] = round(med(base) / 1e6, 1)

        # RATELProf
        rdir = f"{RP}/{variant}/{size}"
        rw = ints(f"{rdir}/ratelprof_wall_ns.txt")
        if rw:
            row["rp_wall_ms"] = round(med(rw) / 1e6, 1)
        apps, comp, mem, kc = [], [], [], []
        for f in sorted(glob.glob(f"{rdir}/run_*/summarize.txt")):
            t = open(f, errors="ignore").read()
            apps.append(to_ms(rp(t, "App Time")))
            comp.append(num(rp(t, "Max GPU Compute Time (%)")))
            mem.append(num(rp(t, "Max GPU MemOp Time (%)")))
            kc.append(num(rp(t, "Kernel Coalescing")))
        for key, vals in (("rp_app_ms", apps), ("rp_gpu_compute_pct", comp),
                          ("rp_memop_pct", mem), ("rp_kernel_coalescing_x", kc)):
            vals = [v for v in vals if v is not None]
            if vals:
                row[key] = round(med(vals), 3)
        if "base_wall_ms" in row and "rp_wall_ms" in row:
            row["rp_wall_over_base"] = round(row["rp_wall_ms"] / row["base_wall_ms"], 2)
        rows.append(row)

keys = []
for r in rows:
    for k in r:
        if k not in keys:
            keys.append(k)
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)

for r in rows:
    print(r["variant"], r["size"], "| kernel us:", r.get("r3_kernel_med_us"),
          "| Go/s:", r.get("r3_bw_gbs"), "| lu/écrit (matrices):", r.get("fetch_ratio"), r.get("write_ratio"),
          "| base ms:", r.get("base_wall_ms"), "| RATELProf ms:", r.get("rp_wall_ms"),
          "| coalescing:", r.get("rp_kernel_coalescing_x"))