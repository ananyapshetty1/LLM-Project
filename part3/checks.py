"""Validation for the patched-generation run (GPU). Adds to results/followup/patching/, changes nothing else.

  python part3/checks.py hook     # required: positive control, no-op control, cache check; saves token ids + config
  python part3/checks.py replay   # optional: greedy replay of the 108 clean/correction prompts against Part 2

Positive control: a counterfactual correction prompt in which the correction states the ORIGINAL value.
Its layer-0 outputs are written into the real correction prompt from the first differing token onward, using
the same hook as the experiment. Every later layer then sees the counterfactual, so (a) the next-token
logits must match the counterfactual prompt's and (b) the generated answer should become `original`.
It shows the hook can change a generated answer, so a null result at the frozen sites is informative.
It is not a third patching config.
"""
import argparse, csv, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "part2"))
import patch  # noqa: E402
from classify import classify  # noqa: E402

LOGIT_TOL = 0.05


def next_logits(P, ids, layer=None, positions=(), source=None):
    """Next-token logits after the prompt, optionally with a same-position patch."""
    torch = P.torch
    hook = None
    if layer is not None:
        def fn(m, a, o):
            h = P._hidden(o)
            for q in positions:
                h[:, q, :] = source[layer, q, :].to(h.dtype)
            return o
        hook = P.layers[layer].register_forward_hook(fn)
    try:
        with torch.inference_mode():
            return P.model(input_ids=torch.tensor([ids], device=P.dev)).logits[0, -1].float()
    finally:
        if hook:
            hook.remove()


def uncached_generate(P, ids, layer, positions, src_positions, source, n_tokens):
    """Reference for P.generate: recompute the whole sequence at every step, patching the same prompt positions."""
    torch = P.torch

    def fn(m, a, o):
        h = P._hidden(o)
        for d, s in zip(positions, src_positions):
            h[:, d, :] = source[layer, s, :].to(h.dtype)
        return o
    hook = P.layers[layer].register_forward_hook(fn)
    seq = list(ids)
    try:
        with torch.inference_mode():
            for _ in range(n_tokens):
                out = P.model(input_ids=torch.tensor([seq], device=P.dev), use_cache=False)
                seq.append(int(out.logits[0, -1].argmax()))
    finally:
        hook.remove()
    return seq[len(ids):]


def save_provenance(P, pairs, facts, cfg):
    rows = []
    for r in pairs:
        prefix = patch.sentence_prefix(facts[r["fact_id"]])
        row = dict(fact_id=r["fact_id"], clean_prompt_ids=json.dumps(P.ids(r["clean_prompt"])),
                   corr_prompt_ids=json.dumps(P.ids(r["corr_prompt"])),
                   donor_fact_id=patch.donor_map()[r["fact_id"]]["fact_id"])
        for kind, pre in (("bare", ""), ("sentence", prefix)):
            for name in ("original", "new"):
                row[f"{kind}_{name}_ids"] = json.dumps(
                    P.ids_nospecial(patch.CONT_PREFIX + pre + r[f"target_{name}"]))
        rows.append(row)
    patch.write(patch.FOLLOWUP / "token_ids.csv", rows)
    import torch, transformers
    config = dict(model="google/gemma-2-2b", revision=patch.REVISION, tokenizer_sha256=patch.TOK_SHA,
                  dtype=str(next(P.model.parameters()).dtype), attention="eager",
                  generation=dict(do_sample=False, max_new_tokens=patch.MAX_NEW_TOKENS),
                  patch_configs=cfg, torch=torch.__version__, transformers=transformers.__version__,
                  gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
                  patch_py_sha256=hashlib.sha256(Path(patch.__file__).read_bytes()).hexdigest())
    (patch.FOLLOWUP / "run_config.json").write_text(json.dumps(config, indent=2))


def run_hook(P, args):
    cfg = json.loads((patch.OUT / "chosen_config.json").read_text())
    pairs = patch.read_pairs({"confirmatory"})
    if args.limit:
        pairs = pairs[:args.limit]
    with (patch.ROOT / "results/part2/classified_trials.csv").open(encoding="utf-8", newline="") as fh:
        facts = {r["fact_id"]: r for r in csv.DictReader(fh)}
    patch.FOLLOWUP.mkdir(parents=True, exist_ok=True)
    save_provenance(P, pairs, facts, cfg)

    # 1 + 2: no-op and cache checks on the first two facts
    mechanics = []
    for r in pairs[:2]:
        clean_ids, dest_ids = P.ids(r["clean_prompt"]), P.ids(r["corr_prompt"])
        qlen = patch.qblock_len(P, r["clean_prompt"], clean_ids)
        clean, own = P.capture(clean_ids), P.capture(dest_ids)
        intact = P.generate(dest_ids)
        for name in ("primary", "secondary"):
            layer, site = cfg[name]["layer"], cfg[name]["site"]
            dp, sp = patch.site_positions(site, len(dest_ids), len(clean_ids), qlen)
            noop = P.generate(dest_ids, layer, dp, own, dp)
            cached = P.generate(dest_ids, layer, dp, clean, sp)
            reference = uncached_generate(P, dest_ids, layer, dp, sp, clean, len(cached))
            mechanics.append(dict(fact_id=r["fact_id"], config=name, noop_identical=noop == intact,
                                  cached_equals_uncached=cached == reference))
            print(mechanics[-1], flush=True)
    patch.write(patch.FOLLOWUP / "check_mechanics.csv", mechanics)

    # 3: positive control on every fact, resumable
    path = patch.FOLLOWUP / "check_positive_control.csv"
    rows = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
    done = {r["fact_id"] for r in rows}
    for i, r in enumerate(pairs):
        if r["fact_id"] in done:
            continue
        dest_ids = P.ids(r["corr_prompt"])
        cf_ids = P.ids(r["corr_prompt"].replace(r["target_new"], r["target_original"]))
        row = dict(fact_id=r["fact_id"], eligible=len(cf_ids) == len(dest_ids), max_logit_diff="",
                   intact_label="", counterfactual_label="", patched_label="",
                   patched_response="", patched_token_ids="")
        if row["eligible"]:
            first = next(k for k, (a, b) in enumerate(zip(dest_ids, cf_ids)) if a != b)
            positions = list(range(first, len(dest_ids)))
            src = P.capture(cf_ids)
            diff = (next_logits(P, dest_ids, 0, positions, src) - next_logits(P, cf_ids)).abs().max()
            patched = P.generate(dest_ids, 0, positions, src, positions)
            label = lambda g: classify(facts[r["fact_id"]], P.tok.decode(g, skip_special_tokens=True))[0]
            row.update(max_logit_diff=float(diff), intact_label=label(P.generate(dest_ids)),
                       counterfactual_label=label(P.generate(cf_ids)), patched_label=label(patched),
                       patched_response=P.tok.decode(patched, skip_special_tokens=True),
                       patched_token_ids=json.dumps(patched))
        rows.append(row)
        patch.write(path, rows)
        print(f"positive control {i + 1}/{len(pairs)} {r['fact_id']} {row['patched_label'] or 'skipped'}", flush=True)
    report(mechanics, rows)


def report(mechanics, rows):
    ok = [r for r in rows if str(r["eligible"]) == "True"]
    noop = sum(m["noop_identical"] for m in mechanics)
    cache = sum(m["cached_equals_uncached"] for m in mechanics)
    logits = sum(float(r["max_logit_diff"]) <= LOGIT_TOL for r in ok)
    cf = [r for r in ok if r["counterfactual_label"] == "original"]
    restored = sum(r["patched_label"] == "original" for r in cf)
    lines = [f"No-op (self-patch) generations identical to intact: {noop}/{len(mechanics)}",
             f"Cached patched generation equals uncached recomputation: {cache}/{len(mechanics)}",
             f"Positive control eligible (same token length): {len(ok)}/{len(rows)}",
             f"Positive control next-token logits match counterfactual (within {LOGIT_TOL}): {logits}/{len(ok)}",
             f"Positive control restores the original answer: {restored}/{len(cf)} facts whose "
             "counterfactual prompt itself answers `original`"]
    passed = bool(ok) and noop == len(mechanics) and logits == len(ok) and restored > 0
    lines.append("HOOK CHECKS PASSED" if passed else "HOOK CHECKS NEED REVIEW: send this output before using results")
    if cache < len(mechanics):
        lines.append("Note: a cached/uncached mismatch can come from float16 rounding; inspect before relying on it.")
    (patch.FOLLOWUP / "check_report.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def run_replay(P, args):
    original_write = patch.write  # run_verify writes into results/part3; redirect to the follow-up folder
    patch.write = lambda path, rows: original_write(patch.FOLLOWUP / "verify_greedy.csv", rows)
    try:
        patch.run_verify(P, args)
    finally:
        patch.write = original_write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["hook", "replay"])
    ap.add_argument("--limit", type=int, default=0, help="first N facts only")
    args = ap.parse_args()
    if args.stage == "replay" and (patch.FOLLOWUP / "verify_greedy.csv").exists():
        return print("verify_greedy.csv already saved")
    P = patch.Patcher(*patch.load_model())
    {"hook": run_hook, "replay": run_replay}[args.stage](P, args)


if __name__ == "__main__":
    main()
