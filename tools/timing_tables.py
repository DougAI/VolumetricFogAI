"""Bench logs (data/bench, from tools/bench_fog.ps1) -> <out>/timings_4080.csv + .md.

    python tools/timing_tables.py eval
Expects tags cmp_base_1/2, cmp_new_1/2 (pass totals, no layer timers) and cmpl_base / cmpl_new (-LayerTimers)."""
import csv
import re
import sys
from pathlib import Path

bench = Path(__file__).resolve().parents[1] / "data" / "bench"
out = Path(sys.argv[1])


def read(tag, res, mode):
    line = [l for l in (bench / f"{tag}_{res}_{mode}.txt").read_text(errors="ignore").splitlines() if l.startswith("[GpuTimer]")][-1]
    vals = {}
    for name, ms in re.findall(r"([a-z0-9 +()]+?)=([0-9.]+)ms", line.replace("[GpuTimer] ", "")):
        vals[name.strip()] = float(ms)
    return vals


def avg(tags, res, mode):
    runs = [read(t, res, mode) for t in tags]
    return {k: sum(r[k] for r in runs) / len(runs) for k in runs[0]}


RES = ["1920x1080", "1280x720"]
MODES = ["coopmat", "scalar"]
rows = []
totals = {}
for build, tags in (("before", ["cmp_base_1", "cmp_base_2"]), ("after", ["cmp_new_1", "cmp_new_2"])):
    for res in RES:
        for mode in MODES:
            v = avg(tags, res, mode)
            net = v[f"fog net ({mode})"] + v.get("fog kpcn", 0.0)
            t = {"1-spp ray march": v["fog 1spp"], "reproject (Pass 2)": v["fog reproject"], "U-Net + KPCN": net,
                 "composite (bilateral 2x + blend)": v["composite"]}
            t["fog total"] = sum(t.values())
            totals[(build, res, mode)] = t
            for k, ms in t.items():
                rows.append({"table": "passes", "build": build, "resolution": res, "path": mode, "scope": k, "ms": round(ms, 4)})
layers = {}
for build, tag in (("before", "cmpl_base"), ("after", "cmpl_new")):
    for res in RES:
        for mode in MODES:
            v = read(tag, res, mode)
            l = {k.strip(): ms for k, ms in v.items() if k.startswith("net ")}
            if build == "before":
                l["net d1+head+kpcn"] = l.pop("net d1") + l.pop("net head") + v["fog kpcn"]
            layers[(build, res, mode)] = l
            for k, ms in l.items():
                rows.append({"table": "layers", "build": build, "resolution": res, "path": mode, "scope": k.replace("net ", ""), "ms": ms})

with open(out / "timings_4080.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

md = ["# RTX 4080 GPU timings (Release, neural mode)", "",
      "GPU timestamp queries, running averages over ~20 s of the interactive scene. \"before\" = commit b36f89a, "
      "\"after\" = current fog-denoiser; both builds benchmarked interleaved in the same session (pass table: mean of 2 rounds "
      "per build; layer table: 1 round with per-layer timers, which add ~2-5 us of barrier/timestamp overhead).", ""]
for res in RES:
    md += [f"## {res} (network at {int(res.split('x')[0]) // 2}x{int(res.split('x')[1]) // 2})", "",
           "| pass | CoopMat before | CoopMat after | scalar before | scalar after |", "|---|---|---|---|---|"]
    for k in totals[("before", res, "coopmat")]:
        cells = [f"{totals[(b, res, m)][k]:.3f}" for m in MODES for b in ("before", "after")]
        name = f"**{k}**" if k == "fog total" else k
        md.append(f"| {name} | " + " | ".join(f"**{c}**" if k == "fog total" else c for c in cells) + " |")
    md += ["", "| layer | CoopMat before | CoopMat after | scalar before | scalar after |", "|---|---|---|---|---|"]
    for k in layers[("after", res, "coopmat")]:
        md.append(f"| {k.replace('net ', '')} | " + " | ".join(f"{layers[(b, res, m)][k]:.4f}" for m in MODES for b in ("before", "after")) + " |")
    md.append("")
md += ["Before, d1 + head + KPCN were three dispatches (their sum is shown); after, they are one fused dispatch.",
       "Changes: register epilogue on cooperative matrices with 16-pixel row tiles, groupshared depthwise halo, fused tail, "
       "fp16 depthwise arithmetic, 16 x 8 tiles on the cooperative-matrix path (see git log)."]
(out / "timings_4080.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
