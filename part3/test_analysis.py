"""CPU tests for the Part 3 selection and analysis code using synthetic effect tables."""
import csv, json, sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import analyze, select_pairs


class T(unittest.TestCase):
    def test_selection_counts(self):
        rows = select_pairs.build()
        from collections import Counter
        c = Counter(r["split"] for r in rows)
        self.assertEqual((c["exploratory"], c["confirmatory"], c["non_eligible"]), (10, 44, 46))
        self.assertTrue(all(r["fact_id"] > "F015" for r in rows if r["split"] == "confirmatory"))

    def test_summary(self):
        d = Path(tempfile.mkdtemp())
        analyze.OUT = d
        rows = []
        for i in range(8):
            f = f"F{i:03d}"
            b = dict(fact_id=f, dest="explicit_correction/reviewed", boundary_ok_orig="True", boundary_ok_new="True")
            rows += [dict(b, condition="intact_clean", D=5.0, layer="", site=""),
                     dict(b, condition="intact_corrupt", D=-5.0, layer="", site=""),
                     dict(b, condition="patched", D=0.0, layer=3, site="final"),
                     dict(b, condition="sham_self", D=-5.0, layer=3, site="final"),
                     dict(b, condition="sham_mismatch", D=-4.0, layer=3, site="final"),
                     dict(b, condition="patched", D=-3.0, layer=5, site="qblock_all"),
                     dict(b, condition="sham_self", D=-5.0, layer=5, site="qblock_all"),
                     dict(b, condition="sham_mismatch", D=-5.0, layer=5, site="qblock_all")]
        with (d / "explore_effects.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        analyze.choose()
        cfg = json.loads((d / "chosen_config.json").read_text())
        self.assertEqual((cfg["primary"]["layer"], cfg["primary"]["site"]), (3, "final"))
        self.assertEqual((cfg["secondary"]["layer"], cfg["secondary"]["site"]), (5, "qblock_all"))
        # summarize on the same synthetic table, treated as a confirmatory file
        (d / "confirm_effects.csv").write_text((d / "explore_effects.csv").read_text())
        with (d / "pair_selection.csv").open("w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["fact_id", "split"])
            for i in range(8):
                w.writerow([f"F{i:03d}", "confirmatory" if i < 6 else "non_eligible"])
        analyze.summarize()
        md = (d / "confirm_summary.md").read_text()
        self.assertIn("Primary: layer 3", md)
        self.assertIn("Secondary: layer 5", md)
        self.assertIn("n=6 facts", md)   # confirmatory group only
        self.assertIn("n=2 facts", md)   # non-eligible group reported separately
        s = analyze.summarise(analyze.per_fact(analyze.read("explore_effects.csv")))[0]
        self.assertAlmostEqual(s["mean_dD"], 5.0)
        self.assertAlmostEqual(s["mean_recovery"], 0.5)
        self.assertAlmostEqual(s["mean_patched_minus_mismatch_sham"], 4.0)


if __name__ == "__main__":
    unittest.main()
