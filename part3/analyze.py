"""Part 3 analysis (CPU): choose config on exploratory facts, summarise confirmatory effects.

  python part3/analyze.py choose     # reads explore_effects.csv, writes chosen_config.json
  python part3/analyze.py summarize  # reads confirm_effects.csv, writes confirm_summary.csv + .md
  python part3/analyze.py generation # reads results/followup/patching/, writes per_fact.csv + summary.csv/.md there
"""
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/part3"
FOLLOWUP = ROOT / "results/followup/patching"
sys.path.insert(0, str(ROOT / "part2"))
from classify import classify  # noqa: E402  (Part 2's answer parser)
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


def label_generations(rows, facts, audited):
    """Label each generation. Text identical to Part 2 keeps the audited label; new text goes to Part 2's parser."""
    out = []
    for r in rows:
        if r["same_as_part2"] == "True":
            label, source = audited[r["fact_id"]], "part2_audited"
        else:
            label, source = classify(facts[r["fact_id"]], r["response"])[0], "parser"
        out.append(dict(r, label=label, label_source=source))
    return out


def per_fact_table(rows, bare):
    """One row per fact x intervention: generated label, bare-answer D (from the confirm run), sentence D."""
    intact = {r["fact_id"]: r for r in rows if r["condition"] == "intact_corrupt"}
    out = []
    for r in rows:
        f, i = r["fact_id"], intact[r["fact_id"]]
        key = (f, r["condition"], str(r["layer"]), r["site"])
        ikey = (f, "intact_corrupt", "", "")
        out.append(dict(fact_id=f, split=r["split"], config=r["config"] or "none", condition=r["condition"],
                        intact_label=i["label"], label=r["label"], label_source=r["label_source"],
                        restored_original=i["label"] != "original" and r["label"] == "original",
                        text_changed=r["same_as_intact"] != "True",
                        bare_D_intact=bare[ikey], bare_D=bare[key],
                        sent_D_intact=float(i["sent_D"]), sent_D=float(r["sent_D"]),
                        response=r["response"]))
    return out


def summarise_generations(table):
    """Per group x config x condition: restoration counts and how score flips line up with generated flips."""
    groups = {}
    for r in table:
        groups.setdefault((r["split"], r["config"], r["condition"]), []).append(r)
    out = []
    for (split, config, cond), g in sorted(groups.items()):
        row = dict(group=split, config=config, condition=cond, n_facts=len(g),
                   n_answer_original=sum(r["label"] == "original" for r in g),
                   n_answer_new=sum(r["label"] == "new" for r in g),
                   n_answer_other=sum(r["label"] not in ("original", "new") for r in g),
                   n_restored_original=sum(r["restored_original"] for r in g),
                   n_text_changed=sum(r["text_changed"] for r in g))
        for name in ("bare", "sent"):
            flipped = [r for r in g if r[f"{name}_D_intact"] < 0 < r[f"{name}_D"]]
            row[f"{name}_n_intact_favours_new"] = sum(r[f"{name}_D_intact"] < 0 for r in g)
            row[f"{name}_n_score_flips"] = len(flipped)
            row[f"{name}_n_score_flips_also_restored"] = sum(r["restored_original"] for r in flipped)
            # does the sign of D match the generated answer? only defined when the answer is one of the two
            clear = [r for r in g if r["label"] in ("original", "new")]
            row[f"{name}_n_sign_matches_answer"] = sum((r[f"{name}_D"] > 0) == (r["label"] == "original") for r in clear)
            row["n_clear_answers"] = len(clear)
        out.append(row)
    return out


def generation_markdown(summary):
    md = ["# Patching follow-up: generated answers and sentence scoring", ""]
    for group in sorted({t["group"] for t in summary}):
        g = [t for t in summary if t["group"] == group]
        md += [f"## {group} facts", "", "| Config | Condition | Restored original | Text changed |",
               "|---|---|---|---|"]
        md += [f"| {t['config']} | {t['condition']} | {t['n_restored_original']}/{t['n_facts']} | "
               f"{t['n_text_changed']}/{t['n_facts']} |" for t in g]
        md += ["", "Score flips (D < 0 on the intact prompt, D > 0 under the intervention) "
               "and how many of those also generated the original answer:", "",
               "| Config | Condition | Bare: flips | Bare: also restored | Sentence: flips | Sentence: also restored |",
               "|---|---|---|---|---|---|"]
        md += [f"| {t['config']} | {t['condition']} | {t['bare_n_score_flips']}/{t['bare_n_intact_favours_new']} | "
               f"{t['bare_n_score_flips_also_restored']} | {t['sent_n_score_flips']}/{t['sent_n_intact_favours_new']} | "
               f"{t['sent_n_score_flips_also_restored']} |" for t in g if t["condition"] != "intact_corrupt"]
        i = next(t for t in g if t["condition"] == "intact_corrupt")
        md += ["", f"Intact correction prompt, sign of D matches the generated answer: bare "
               f"{i['bare_n_sign_matches_answer']}/{i['n_clear_answers']}, sentence "
               f"{i['sent_n_sign_matches_answer']}/{i['n_clear_answers']}.", ""]
    md.append("Sentence scoring was added after seeing the bare-answer disagreements, so report it as post hoc.")
    return "\n".join(md)


def generation():
    with (ROOT / "results/part2/classified_trials.csv").open(encoding="utf-8", newline="") as fh:
        facts = {r["fact_id"]: r for r in csv.DictReader(fh)}  # targets, subject, property for the parser
    audited = {r["fact_id"]: r["corr_label"] for r in read("pair_selection.csv")}
    with (FOLLOWUP / "patch_generations.csv").open(encoding="utf-8", newline="") as fh:
        rows = label_generations(list(csv.DictReader(fh)), facts, audited)
    bare = {(r["fact_id"], r["condition"], r["layer"], r["site"]): float(r["D"])
            for r in read("confirm_effects.csv") if r["dest"] == "explicit_correction/reviewed"}
    table = per_fact_table(rows, bare)
    write(FOLLOWUP / "per_fact.csv", table)
    summary = summarise_generations(table)
    write(FOLLOWUP / "summary.csv", summary)
    md = generation_markdown(summary)
    (FOLLOWUP / "summary.md").write_text(md)
    print(md)
    intact = [r for r in rows if r["condition"] == "intact_corrupt"]
    print(f"\nIntact generations token-identical to Part 2: {sum(r['same_as_part2'] == 'True' for r in intact)}/{len(intact)}")
    changed = [r for r in table if r["label_source"] == "parser"]
    print(f"{len(changed)} generations differ from Part 2 and were labelled by the parser. Check them by hand:")
    for r in changed:
        print(f"  {r['fact_id']} {r['config']}/{r['condition']} -> {r['label']}: {r['response'].strip()[:90]!r}")


if __name__ == "__main__":
    {"choose": choose, "summarize": summarize, "generation": generation}[sys.argv[1]]()
