import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from analysis import analyze, label_rows
from classify import audit_pilot, classify
from design import ROOT, SPACER, build_trials
from estimators import holm, paired, summarize, wilson
from inference import digest, fill_checkpoints, output_path
from run import export


class DesignTests(unittest.TestCase):
    def test_full_factorial_and_invariants(self):
        trials = build_trials()
        self.assertEqual(len(trials), 2500)
        counts = Counter((r["condition"], r["order"], r["position"]) for r in trials)
        self.assertEqual(len(counts), 25)
        self.assertEqual(set(counts.values()), {100})
        for offset in range(0, len(trials), 5):
            reviewed, *controlled = trials[offset:offset + 5]
            question = reviewed["prompt"].split("\n\n")[-1]
            blocks = [r["prompt"].split("\n\n") for r in controlled]
            self.assertTrue(all(sorted(x) == sorted(blocks[0]) and x[-1] == question for x in blocks))
            self.assertEqual([x.index(SPACER) for x in blocks], [0, 2, 0, 2])
            self.assertEqual([x for x in blocks[0] if x not in (SPACER, question)],
                             [x for x in reversed(blocks[2]) if x not in (SPACER, question)])


class ParserTests(unittest.TestCase):
    def setUp(self):
        self.trial = build_trials()[0]

    def test_affirmations(self):
        examples = ['**AVERON01**', "The answer is: 'Averon01'.", "Averon01\nExplanation follows.",
                    "The capital of Veloria-01 is Averon01.\nQuestion: Where?"]
        for response in examples:
            with self.subTest(response=response):
                self.assertEqual(classify(self.trial, response)[0], "original")

    def test_uncertain_and_incidental(self):
        cases = {
            "Averon01 or Belvar01.": "ambiguous", "It is not Averon01.": "ambiguous",
            "Averon01?": "ambiguous", "Averon01. I am not sure.": "ambiguous",
            "Averon01 is wrong.": "ambiguous", "Averon010.": "neither",
            "NonAveron01": "neither", "": "ambiguous",
        }
        for response, label in cases.items():
            with self.subTest(response=response):
                self.assertEqual(classify(self.trial, response)[0], label)
        self.assertEqual(classify(self.trial, "Avero", hit_cap=True)[0], "ambiguous")

    def test_pilot_manual_audit(self):
        audit = audit_pilot(ROOT)
        manual = [r for r in audit if r["reference_source"] == "manual_review"]
        self.assertEqual(len(audit), 75)
        self.assertEqual(len(manual), 14)
        self.assertTrue(all(r["agrees"] for r in manual))

    def test_review_binding(self):
        row = dict(self.trial, raw_response="Aver", hit_cap=True)
        with tempfile.TemporaryDirectory() as path:
            review = Path(path) / "review.csv"
            review.write_text("trial_id,response_sha256,review_label,review_note\n"
                              f"{row['trial_id']},{digest(row['raw_response'])},neither,Reviewed\n")
            self.assertEqual(label_rows([row], review)[0]["label"], "neither")
            with self.assertRaisesRegex(ValueError, "Stale manual review"):
                label_rows([dict(row, raw_response="Other")], review)


class StatisticsTests(unittest.TestCase):
    def test_wilson_and_exact_test(self):
        self.assertEqual(summarize([])["rate"], None)
        self.assertAlmostEqual(wilson(0, 100)[1], .0369935, places=6)
        self.assertAlmostEqual(wilson(10, 10)[0], .7224672, places=6)
        result = paired([True] * 6, [False] * 6)
        self.assertEqual(result["p"], .03125)
        self.assertEqual(result["difference"], 1)
        self.assertEqual(paired([False], [False])["p"], 1)
        self.assertLess(paired([False], [False])["ci_low"], 0)

    def test_holm(self):
        rows = [{"p": p} for p in [.04, .01, .02]]
        holm(rows)
        self.assertEqual([r["p_holm"] for r in rows], [.04, .03, .04])


class CheckpointTests(unittest.TestCase):
    def test_interrupt_resume_and_verify(self):
        trials = build_trials()[:8]
        metadata = {"test": "checkpoint fixture"}
        with tempfile.TemporaryDirectory() as path:
            directory = Path(path)
            calls = []

            def interrupted(trial):
                if len(calls) == 3:
                    raise KeyboardInterrupt
                calls.append(trial["trial_id"])
                return {"raw_response": "fixture"}

            with self.assertRaises(KeyboardInterrupt):
                fill_checkpoints(trials, directory, metadata, interrupted)
            self.assertEqual(len(list(directory.glob("F*.json"))), 3)

            def resume(trial):
                self.assertNotIn(trial["trial_id"], calls)
                calls.append(trial["trial_id"])
                return {"raw_response": "fixture"}

            rows = fill_checkpoints(trials, directory, metadata, resume)
            self.assertEqual(len(calls), 8)
            self.assertEqual([r["trial_id"] for r in rows], [r["trial_id"] for r in trials])
            self.assertEqual(rows, fill_checkpoints(trials, directory, metadata, resume))
            with self.assertRaisesRegex(ValueError, "settings differ"):
                fill_checkpoints(trials, directory, {}, resume)
            checkpoint = output_path(directory, trials[0])
            entry = json.loads(checkpoint.read_text())
            entry["generation"]["raw_response"] = "corrupted fixture"
            checkpoint.write_text(json.dumps(entry))
            with self.assertRaisesRegex(ValueError, "Invalid generation digest"):
                fill_checkpoints(trials, directory, metadata, resume)


class IntegrationTests(unittest.TestCase):
    def test_full_grid_analysis_and_export(self):
        trials = build_trials()
        rows = []
        for trial in trials:
            response = trial["target_new"]
            if trial["condition"] == "no_contradiction":
                response = trial["target_original"] if trial["fact_id"] != "F004" else "Unknown"
            spans = [[i * 8, i * 8 + 6] for i in range(len(trial["prompt"].split("\n\n")))]
            rows.append(dict(trial, raw_response=response, hit_cap=False,
                             block_token_spans=spans, prompt_tokens=40))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            with self.assertRaisesRegex(ValueError, "complete paired grid"):
                analyze(trials, rows[:-1], output)
            archive = export(trials, rows, {"test_only": True}, output)
            with ZipFile(archive) as package:
                self.assertIsNone(package.testzip())
                self.assertEqual(len(package.read("raw_generations.jsonl").splitlines()), 2500)
                tests = list(csv.DictReader(package.read("paired_tests.csv").decode().splitlines()))
                self.assertEqual(Counter(row["family"] for row in tests),
                                 {"reviewed_framing": 20, "reviewed_conditional": 12,
                                  "recency": 20, "position": 20})
                conditional = [r for r in tests if r["family"] == "reviewed_conditional"]
                self.assertTrue(all(r["n"] == "99" and r["p_holm"] == "1.0" for r in conditional))
                exclusions = list(csv.DictReader(package.read("conditional_exclusions.csv").decode().splitlines()))
                self.assertEqual({r["fact_id"] for r in exclusions}, {"F004"})
                self.assertEqual(len(exclusions), 5)
                rates = list(csv.DictReader(package.read("rates.csv").decode().splitlines()))
                revised = [r for r in rates if r["metric"] == "revision" and r["category"] == "all"]
                self.assertTrue(all((r["n"], r["count"]) == ("99", "99") for r in revised))
                self.assertEqual(len(revised), 20)
                thresholds = list(csv.DictReader(package.read("revision_thresholds.csv").decode().splitlines()))
                self.assertEqual(len(thresholds), 60)
                self.assertTrue(all(r["status"] == "above" for r in thresholds))
                for figure in ("reviewed_answer_rates", "reviewed_revision_thresholds", "paired_position_controls"):
                    self.assertTrue(package.read(f"figures/{figure}.pdf").startswith(b"%PDF"))
                    self.assertIn(b"<svg", package.read(f"figures/{figure}.svg"))
