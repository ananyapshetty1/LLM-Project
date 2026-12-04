"""Run the complete Part 2 evaluation and package outputs."""
import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from analysis import analyze, write_csv
from classify import audit_pilot
from design import ROOT, build_trials
from figures import make_figures
from inference import atomic_write, digest, run_model


def export(trials, rows, metadata, destination, review_path=None):
    destination.mkdir(parents=True, exist_ok=True)
    if destination.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Write Part 2 results outside the archived repository.")
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        write_csv(work / "trial_schedule.csv", trials)
        with (work / "raw_generations.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest = dict(metadata, exported_at_utc=datetime.now(timezone.utc).isoformat(),
                        analysis_source_sha256={p.name: digest(p.read_text())
                                                for p in sorted((ROOT / "part2").glob("*.py"))})
        (work / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        write_csv(work / "pilot_parser_audit.csv", audit_pilot(ROOT))
        if review_path:
            shutil.copyfile(review_path, work / "applied_manual_review.csv")
        diagnostics = []
        for row in rows:
            if row["order"] == "reviewed":
                continue
            alternative = (1 if row["order"] == "alternative_last" else 0) + (row["position"] == "near")
            other_claim = (1 if row["order"] == "alternative_first" else 0) + (row["position"] == "near")
            spans = row["block_token_spans"]
            diagnostics.append(dict(
                trial_id=row["trial_id"], prompt_tokens=row["prompt_tokens"],
                alternative_or_neutral_start=spans[alternative][0],
                alternative_or_neutral_end=spans[alternative][1],
                original_start=spans[other_claim][0],
                original_end=spans[other_claim][1],
                question_start=spans[-1][0],
                original_to_question=spans[-1][0] - spans[other_claim][1],
                alternative_or_neutral_to_question=spans[-1][0] - spans[alternative][1],
            ))
        write_csv(work / "control_token_positions.csv", diagnostics)
        rates, comparisons, thresholds = analyze(trials, rows, work, review_path)
        make_figures(work / "figures", rates, comparisons, thresholds)
        shutil.copyfile(ROOT / "part2/METHODS.md", work / "METHODS.md")
        archive = work / "archive.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as package:
            for path in sorted(work.rglob("*")):
                if path.is_file() and path != archive:
                    package.write(path, path.relative_to(work))
            for path in sorted((ROOT / "part2").glob("*.py")):
                package.write(path, f"source/part2/{path.name}")
            for name in ("part2/requirements.txt", "part2/METHODS.md", "dataset/synthetic_facts.csv",
                         "prompts/prompt_templates.json", "code/model_setup.py", "results/prompts.csv",
                         "results/pilot_model_outputs.csv", "results/pilot_manual_review.csv"):
                package.write(ROOT / name, f"source/{name}")
        with ZipFile(archive) as package:
            if package.testzip() is not None:
                raise RuntimeError("Results archive failed its integrity check.")
        name = f"part2_results_{digest(metadata)[:20]}.zip"
        output = destination / name
        atomic_write(output, archive.read_bytes())
        print(f"Results ZIP: {output}", flush=True)
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path, help="persistent checkpoint directory")
    parser.add_argument("--out", required=True, type=Path, help="results ZIP destination directory")
    parser.add_argument("--manual-review", type=Path)
    parser.add_argument("--receipt", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    for path in (args.state, args.out):
        if path.resolve().is_relative_to(ROOT.resolve()):
            parser.error("Use paths outside the archived repository for checkpoints and results.")
    trials = build_trials()
    rows, metadata = run_model(trials, args.state)
    output = export(trials, rows, metadata, args.out, args.manual_review)
    if args.receipt:
        atomic_write(args.receipt, str(output.resolve()).encode())


if __name__ == "__main__":
    main()
