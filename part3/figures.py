"""Part 3 figures (needs matplotlib): exploratory layer sweep and confirmatory per-fact shifts."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze

OUT = analyze.OUT
FIG = OUT.parents[1] / "results/figures"
cfg = json.loads((OUT / "chosen_config.json").read_text())
split = {r["fact_id"]: r["split"] for r in analyze.read("pair_selection.csv")}

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

# A: exploratory layer sweep (10 facts), mean recovery by layer for three sites
cells = analyze.summarise(analyze.per_fact(analyze.read("explore_effects.csv")))
for site, color in (("final", "#888888"), ("q7", "#1f77b4"), ("qblock_all", "#d95f02")):
    pts = sorted((c["layer"], c["mean_recovery"] * 100) for c in cells if c["site"] == site)
    ax[0].plot(*zip(*pts), label=site, color=color, lw=2 if site != "final" else 1.2)
ax[0].set_xlabel("Layer (output of decoder block)")
ax[0].set_ylabel("Mean recovery of D (%)")
ax[0].set_title("Exploratory sweep (10 facts)")
ax[0].legend(title="Patched site", frameon=False)
ax[0].spines[["top", "right"]].set_visible(False)

# B: confirmatory per-fact shift for the two frozen configs
rows = analyze.read("confirm_effects.csv")
conf = {f for f, s in split.items() if s == "confirmatory"}
rng = np.random.default_rng(1)
for i, key in enumerate(("primary", "secondary")):
    c = cfg[key]
    facts = analyze.per_fact(rows, facts=conf)[(c["layer"], c["site"])]
    dd = np.array([v["dD"] for v in facts.values()])
    ax[1].scatter(i + rng.uniform(-0.15, 0.15, len(dd)), dd, s=14, alpha=0.6, color="#555555")
    ax[1].hlines(dd.mean(), i - 0.3, i + 0.3, color="#d62728", lw=2.5)
ax[1].axhline(0, color="black", lw=0.8)
ax[1].set_xticks([0, 1])
ax[1].set_xticklabels([f"Primary\nL{cfg['primary']['layer']} {cfg['primary']['site']}",
                       f"Secondary\nL{cfg['secondary']['layer']} {cfg['secondary']['site']}"])
ax[1].set_ylabel("Shift toward original answer (nats)")
ax[1].set_title("Confirmatory facts (n=44); red = mean")
ax[1].spines[["top", "right"]].set_visible(False)

fig.suptitle("Patching clean activations into the correction prompt moves the answer very little "
             "(typical gap between prompts is about 15 nats)", fontsize=9)
fig.tight_layout()
FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "figure5_part3_patching.png", dpi=160)
print("saved", FIG / "figure5_part3_patching.png")
