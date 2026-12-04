"""Rebuild and verify the audited Part 2 tables and figures from saved generations."""
import argparse
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from design import ROOT, build_trials, read_csv
from inference import digest
from run import export

RESULTS = ROOT / "results/part2"


def tables_agree(left, right):
    if len(left) != len(right):
        return False
    for archived, rebuilt in zip(left, right):
        if archived.keys() != rebuilt.keys():
            return False
        for field, value in archived.items():
            other = rebuilt[field]
            if value == other:
                continue
            # Wilson bounds can differ by a few floating-point units across runtimes.
            if field in {"ci_low", "ci_high", "resolved_ci_low", "resolved_ci_high"}:
                if value and other and isclose(float(value), float(other), abs_tol=1e-12, rel_tol=0):
                    continue
            return False
    return True


def verify_archive(archive, published):
    with ZipFile(archive) as rebuilt, TemporaryDirectory() as directory:
        for path in sorted(published.glob("*.csv")):
            if path.name == "adjudications.csv":
                member = "applied_manual_review.csv"
            else:
                member = path.name
            generated = Path(rebuilt.extract(member, directory))
            if not tables_agree(read_csv(path), read_csv(generated)):
                raise ValueError(f"Rebuilt table differs from the audited release: {path.name}")
        for path in sorted((published / "figures").glob("*.svg")):
            if rebuilt.read(f"figures/{path.name}") != path.read_bytes():
                raise ValueError(f"Rebuilt SVG differs: {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="ZIP destination outside the repository")
    args = parser.parse_args()
    trials = build_trials()
    manifest = json.loads((RESULTS / "run_manifest.json").read_text())
    if digest(trials) != manifest["design_sha256"]:
        raise ValueError("The trial schedule differs from the inference manifest.")
    for filename, expected in manifest["analysis_source_sha256"].items():
        if digest((ROOT / "part2" / filename).read_text()) != expected:
            raise ValueError(f"Archived source provenance mismatch: {filename}")
    if digest((ROOT / "code/model_setup.py").read_text()) != manifest["loader_sha256"]:
        raise ValueError("Part 1 model loader provenance mismatch.")
    with (RESULTS / "raw_generations.jsonl").open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    archive = export(trials, rows, manifest, args.out, RESULTS / "adjudications.csv")
    verify_archive(archive, RESULTS)
    print("Verified all audited CSV tables and SVG figures against the offline rebuild.")


if __name__ == "__main__":
    main()
