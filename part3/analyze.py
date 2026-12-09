"""Part 3 analysis (CPU): choose config on exploratory facts, summarise confirmatory effects.

  python part3/analyze.py choose     # reads explore_effects.csv, writes chosen_config.json
  python part3/analyze.py summarize  # reads confirm_effects.csv, writes confirm_summary.csv + .md
"""
import csv, json, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/part3"
MIN_GAP = 1.0   # nats; facts with |D_clean - D_corrupt| below this are excluded from normalised recovery only
SHAM_TOL = 0.05  # self-patch must reproduce the intact corrupt score within this many nats
rng = np.random.default_rng(7219)


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def boot_ci(x, n=10000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    m = rng.choice(x, (n, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def per_fact(rows, dest="explicit_correction/reviewed", facts=None):
    """-> {(layer,site): {fact: dict(dD, rec, gap, sham_self, sham_mm)}} for one destination prompt type.
    facts: optional set of fact ids to restrict to (e.g. only confirmatory facts)."""
    if facts is not None:
        rows = [r for r in rows if r["fact_id"] in facts]
    intact = {}
    for r in rows:
        if r["dest"] == dest and r["condition"] in ("intact_clean", "intact_corrupt"):
            intact.setdefault(r["fact_id"], {})[r["condition"]] = float(r["D"])
    cells = {}
    for r in rows:
        if r["dest"] != dest or r["condition"] not in ("patched", "sham_self", "sham_mismatch"):
            continue
        f, i = r["fact_id"], intact[r["fact_id"]]
        c = cells.setdefault((int(r["layer"]), r["site"]), {}).setdefault(f, {})
        gap = i["intact_clean"] - i["intact_corrupt"]
        dd = float(r["D"]) - i["intact_corrupt"]
        key = {"patched": "dD", "sham_self": "self", "sham_mismatch": "mm"}[r["condition"]]
        c[key] = dd
        c["gap"] = gap
    return cells


def summarise(cells):
    out = []
    for (layer, site), facts in sorted(cells.items()):
        f = [v for v in facts.values() if "dD" in v]
        rec = [v["dD"] / v["gap"] for v in f if abs(v["gap"]) >= MIN_GAP]
        mm = [v["dD"] - v["mm"] for v in f if "mm" in v]
        lo, hi = boot_ci([v["dD"] for v in f])
        rlo, rhi = boot_ci(rec)
        mlo, mhi = boot_ci(mm)
        out.append(dict(layer=layer, site=site, n_facts=len(f), mean_dD=np.mean([v["dD"] for v in f]),
                        dD_lo=lo, dD_hi=hi, n_recovery=len(rec), n_excluded_small_gap=len(f) - len(rec),
                        mean_recovery=np.mean(rec) if rec else float("nan"), rec_lo=rlo, rec_hi=rhi,
                        n_facts_dD_positive=sum(v["dD"] > 0 for v in f),
                        mean_patched_minus_mismatch_sham=np.mean(mm) if mm else float("nan"), mm_lo=mlo, mm_hi=mhi,
                        max_abs_self_sham=max((abs(v["self"]) for v in f if "self" in v), default=float("nan"))))
    return out


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def choose():
    rows = summarise(per_fact(read("explore_effects.csv")))
    ok = [r for r in rows if r["max_abs_self_sham"] <= SHAM_TOL and r["site"] != "qblock_all" and r["n_recovery"] >= 5]
    if not ok:
        sys.exit("no cell passes the self-sham sanity check; inspect explore_effects.csv")
    best = max(ok, key=lambda r: r["mean_recovery"])
    qb = [r for r in rows if r["site"] == "qblock_all" and r["max_abs_self_sham"] <= SHAM_TOL and r["n_recovery"] >= 5]
    if not qb:
        sys.exit("no qblock_all cell passes the self-sham check")
    best_qb = max(qb, key=lambda r: r["mean_recovery"])

    def entry(r, why):
        return dict(layer=r["layer"], site=r["site"], criterion=why,
                    exploratory_mean_recovery=float(r["mean_recovery"]), n_exploratory=r["n_recovery"])
    cfg = dict(selected_on="exploratory facts only (eligible F001-F015)",
               primary=entry(best, "preset rule: max mean normalised recovery over single-token sites; self-sham within tolerance"),
               secondary=entry(best_qb, "added after viewing exploratory results: best qblock_all cell by the same recovery metric"))
    (OUT / "chosen_config.json").write_text(json.dumps(cfg, indent=2))
    write(OUT / "explore_summary.csv", rows)
    print(cfg)


def summarize():
    rows = read("confirm_effects.csv")
    cfg = json.loads((OUT / "chosen_config.json").read_text())
    split = {r["fact_id"]: r["split"] for r in read("pair_selection.csv")}
    groups = {g: {f for f, v in split.items() if v == g} & {r["fact_id"] for r in rows}
              for g in ("confirmatory", "non_eligible")}
    dests = sorted({r["dest"] for r in rows if r["condition"] in ("patched", "intact_corrupt")})
    table = []
    for g, facts in groups.items():
        for dest in dests:
            for s in summarise(per_fact(rows, dest, facts)):
                table.append(dict(group=g, dest=dest, **s))
    write(OUT / "confirm_summary.csv", table)

    def cell(g, dest, c):
        return next(t for t in table if t["group"] == g and t["dest"] == dest
                    and t["layer"] == c["layer"] and t["site"] == c["site"])

    def line(t):
        return (f"n={t['n_facts']} facts; mean log-prob shift toward original {t['mean_dD']:.2f} nats "
                f"(95% bootstrap CI {t['dD_lo']:.2f} to {t['dD_hi']:.2f}); {t['n_facts_dD_positive']}/{t['n_facts']} facts positive; "
                f"normalised recovery {t['mean_recovery']:.3f} ({t['rec_lo']:.3f} to {t['rec_hi']:.3f}), n={t['n_recovery']} "
                f"({t['n_excluded_small_gap']} excluded for gap < {MIN_GAP} nats). "
                f"Patched minus mismatched-fact sham: {t['mean_patched_minus_mismatch_sham']:.2f} "
                f"({t['mm_lo']:.2f} to {t['mm_hi']:.2f}). Max |self-sham| = {t['max_abs_self_sham']:.4f} nats.")
    md = ["# Part 3 confirmatory summary", "",
          "Both configs were fixed on exploratory facts only. The primary follows the rule recorded before fitting. "
          "The secondary was added after viewing exploratory results. The confirmatory group is the "
          f"{len(groups['confirmatory'])} eligible facts outside F001-F015; the non-eligible group "
          f"({len(groups['non_eligible'])} facts with no clean-to-correction behavioral switch) is shown separately as a comparison.", ""]
    for key in ("primary", "secondary"):
        c = cfg[key]
        md += [f"## {key.capitalize()}: layer {c['layer']}, site `{c['site']}`",
               "**Confirmatory facts, clean -> correction patch:** " + line(cell("confirmatory", "explicit_correction/reviewed", c)),
               "**Non-eligible facts (comparison):** " + line(cell("non_eligible", "explicit_correction/reviewed", c)), ""]
        md.append("Same config applied to order/position variants of the correction prompt (confirmatory facts):")
        for d in dests:
            if d.startswith("explicit_correction/") and d != "explicit_correction/reviewed":
                t = cell("confirmatory", d, c)
                md.append(f"- {d}: mean shift {t['mean_dD']:.2f} nats ({t['dD_lo']:.2f} to {t['dD_hi']:.2f}), "
                          f"{t['n_facts_dD_positive']}/{t['n_facts']} positive, recovery {t['mean_recovery']:.3f}")
        md.append("")
    conf = groups["confirmatory"]
    boundary = [r for r in rows if r["condition"] == "intact_corrupt" and r["fact_id"] in conf]
    bad = sum(r["boundary_ok_orig"] != "True" or r["boundary_ok_new"] != "True" for r in boundary)
    neutral = [float(r["D"]) for r in rows if r["condition"] == "intact_neutral" and r["fact_id"] in conf]
    ix = {r["fact_id"]: float(r["D"]) for r in rows if r["condition"] == "intact_corrupt"
          and r["dest"] == "explicit_correction/reviewed" and r["fact_id"] in conf}
    md += [f"Confirmatory facts whose correction-prompt D < 0 (score agrees with the behavioral label `new`): "
           f"{sum(v < 0 for v in ix.values())}/{len(ix)}.",
           f"Token-boundary check failures (confirmatory): {bad} of {len(boundary)} rows.",
           f"Neutral-slot intact D (confirmatory, n={len(neutral)} prompts): mean {np.mean(neutral):.2f}.",
           "", "See confirm_summary.csv for all cells. Effects are scoped to this prompt pair, layer and site."]
    (OUT / "confirm_summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    {"choose": choose, "summarize": summarize}[sys.argv[1]]()
