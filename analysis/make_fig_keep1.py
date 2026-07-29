#!/usr/bin/env python
"""keep-1% extension figure (CPU only). Single panel: LongBench macro vs budget.
(2026-07-27: removed the (b) margin panel; renamed 'keep-1% cliff' to 'sharp performance
drop' and moved the arrow to the collapsing baseline cluster.)
30/20/10/5 = audited paper numbers (Table 6 DSC/SnapKV, Table 3 margin); 1% = 2026-07-25 clean 4-shard run.
keep-1 derived absolute values verified to match direct per-shard computation
(Snap 20.34 / Pyr 20.45 / Chunk 14.74 / H2O 25.84)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BUD = [30, 20, 10, 5, 1]
x = list(range(len(BUD)))                    # categorical, evenly spaced

# --- absolute macro (21-task, Qwen3-8B, validated band) ---
FULL = 49.37                                 # Table 2 (constant reference)
DSC    = [49.13, 48.77, 47.36, 43.50, 32.09]
SNAP   = [48.96, 47.89, 46.34, 42.36, 20.34]
PYR    = [47.76, 47.04, 45.64, 42.20, 20.45]
CHUNK  = [49.04, 48.00, 43.92, 35.76, 14.74]
H2O    = [43.09, 39.71, 35.37, 31.48, 25.84]

C = {"DSC": "#1f4e79", "SnapKV": "#e07b39", "PyramidKV": "#6aa84f",
     "ChunkKV": "#a64d9a", "H2O": "#c0392b", "Full": "#888888"}

fig, axA = plt.subplots(figsize=(5.8, 4.2))

# ================= macro vs budget =================
axA.axhline(FULL, ls=":", c=C["Full"], lw=1.6, label="Full cache", zorder=1)
for name, y, mk in [("DSC", DSC, "o"), ("SnapKV", SNAP, "s"),
                    ("PyramidKV", PYR, "^"), ("ChunkKV", CHUNK, "D"), ("H2O", H2O, "v")]:
    lw = 2.6 if name == "DSC" else 1.5
    ls = "-" if name == "DSC" else "--"
    z = 5 if name == "DSC" else 3
    axA.plot(x, y, ls=ls, marker=mk, ms=6 if name == "DSC" else 4.5,
             lw=lw, c=C[name], label=name, zorder=z)
axA.axvspan(2.5, 4.4, color="#d6e4f0", alpha=0.45, zorder=0)  # aggressive region 5,1
axA.text(3.5, 15.5, "aggressive\ncompression", ha="center", va="bottom",
         fontsize=8.5, color="#33648f")
axA.annotate("sharp performance\ndrop", xy=(4, SNAP[-1]), xytext=(2.05, 23.5),
             fontsize=8.5, color="#c0392b",
             arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2))
axA.set_xticks(x); axA.set_xticklabels([f"{b}%" for b in BUD])
axA.set_xlabel("KV retention ratio"); axA.set_ylabel("LongBench macro (21 tasks)")
axA.set_ylim(10, 52)
axA.set_title("Macro degrades slowest for DSC", fontsize=10.5)
axA.legend(fontsize=8, ncol=2, loc="lower left", framealpha=0.9)
axA.grid(axis="y", ls=":", alpha=0.4)

fig.tight_layout()
FIGS = Path(__file__).resolve().parents[1] / "figs"
outs = [FIGS / "fig_keep1_margin.pdf", FIGS / "fig_keep1_margin.png"]
for o in outs:
    o.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(o, dpi=170, bbox_inches="tight")
    print("[saved]", o.resolve())
