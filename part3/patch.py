"""Part 3: activation patching on Gemma 2 2B (GPU; pinned to the Part 2 checkpoint).

Stages (run in order):
  verify   greedy-generate the 54 eligible pairs and compare token ids with the archived Part 2 generations
  explore  exploratory facts (F001-F015, eligible only): sweep every layer x site, write explore_effects.csv
  choose   pick layer/site from exploratory facts only, write chosen_config.json (see analyze.py choose)
  confirm  apply the frozen config once to the confirmatory facts (and optionally non-eligible facts)
  generate greedy-generate answers on the correction prompt with the frozen patches applied (and shams),
           and score full-sentence continuations, for the confirmatory facts (see analyze.py generation)

Setup. Clean = no_contradiction/reviewed (model answers `original`). Corrupt = explicit_correction/reviewed
(model answers `new`). Patch direction "denoise": run the corrupt prompt, overwrite the residual stream
(output of decoder layer L) at one site with the clean run's value. Metric
D = logP(original answer) - logP(new answer), multi-token sums, continuation "\\n\\n" + answer.
Alignment: both prompts end with the identical question block, so sites are aligned from the END of the
prompt (k=0 is the final token). The claim blocks are NOT alignable: the clean prompt has no correction
block, and the shared original-fact block is an identical causal prefix (checked: activations equal).
"""
import argparse, csv, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/part3"
FOLLOWUP = ROOT / "results/followup/patching"  # new outputs; results/part3 is only read
REVISION = "c5ebcd40d208330abc697524c919956e692655cf"
TOK_SHA = "8db7bdd5a483928ab388a37971c378d9b5e557d8b8c9a74578f67b94ffcdc78b"
QBLOCK_MAX = 40  # upper bound; actual question block length is asserted per prompt
MAX_NEW_TOKENS = 24  # same as Part 2
CONT_PREFIX = "\n\n"
CONTROL_VARIANTS = ["alternative_first/near", "alternative_first/far", "alternative_last/near", "alternative_last/far"]


def load_model():
    import torch, transformers
    tok = transformers.AutoTokenizer.from_pretrained("google/gemma-2-2b", revision=REVISION)
    # Same recipe as part2/inference.py digest(): canonical JSON of the tokenizer *string*.
    digest = hashlib.sha256(json.dumps(tok.backend_tokenizer.to_str(), sort_keys=True,
                            ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    if digest != TOK_SHA:
        sys.exit(f"tokenizer hash mismatch: {digest}")
    assert torch.cuda.is_available(), "needs a CUDA GPU (Part 2 used a T4, float16)"
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "google/gemma-2-2b", revision=REVISION, dtype=torch.float16, device_map="auto",
        attn_implementation="eager").eval()
    print("GPU:", torch.cuda.get_device_name(0), "| dtype:", next(model.parameters()).dtype)
    return tok, model


class Patcher:
    def __init__(self, tok, model):
        import torch
        self.torch, self.tok, self.model = torch, tok, model
        self.layers = model.model.layers
        self.n_layers = len(self.layers)

    def _hidden(self, out):
        return out[0] if isinstance(out, tuple) else out

    def ids(self, text):
        return self.tok(text, return_tensors="pt").input_ids[0].tolist()

    @property
    def dev(self):
        return self.model.device

    def capture(self, prompt_ids):
        """Residual stream after every decoder layer: tensor [n_layers, T, d] (float16)."""
        torch = self.torch
        store = {}
        hs = [self.layers[l].register_forward_hook(
            lambda m, a, o, l=l: store.__setitem__(l, self._hidden(o)[0].detach().clone())) for l in range(self.n_layers)]
        try:
            with torch.inference_mode():
                self.model(input_ids=torch.tensor([prompt_ids], device=self.dev))
        finally:
            [h.remove() for h in hs]
        return torch.stack([store[l] for l in range(self.n_layers)])

    def score(self, prompt_ids, answers, layer=None, positions=(), source=None, src_positions=()):
        """Sum log-prob of CONT_PREFIX+answer for each answer; optional patch at prompt positions."""
        torch = self.torch
        conts, boundary_ok = [], []
        for a in answers:
            c = self.ids_nospecial(CONT_PREFIX + a)
            conts.append(c)
        n = len(prompt_ids)
        seqs = [prompt_ids + c for c in conts]
        width = max(len(s) for s in seqs)
        pad = self.tok.pad_token_id
        batch = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device=self.dev)
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=self.dev)
        hook = None
        if layer is not None:
            dest_pos = list(positions)

            def fn(m, a, o):
                h = self._hidden(o)
                for dp, sp in zip(dest_pos, src_positions):
                    h[:, dp, :] = source[layer, sp, :].to(h.dtype)
                return o
            hook = self.layers[layer].register_forward_hook(fn)
        try:
            with torch.inference_mode():
                logits = self.model(input_ids=batch, attention_mask=mask).logits.float()
        finally:
            if hook:
                hook.remove()
        lp = torch.log_softmax(logits, -1)
        res = []
        for i, c in enumerate(conts):
            tgt = torch.tensor(c, device=self.dev)
            pos = torch.arange(n - 1, n - 1 + len(c), device=self.dev)
            tok_lp = lp[i, pos, tgt]
            res.append(dict(total=float(tok_lp.sum()), first=float(tok_lp[0]), n_tokens=len(c)))
        return res

    def generate(self, prompt_ids, layer=None, positions=(), source=None, src_positions=()):
        """Greedy continuation token ids; optional patch at prompt positions.

        The patch is written during the forward pass over the prompt only. Later decoding steps see it
        through the KV cache that the layers above `layer` built from the patched residual stream.
        """
        torch = self.torch
        n, applied, hook = len(prompt_ids), [], None
        if layer is not None:
            def fn(m, a, o):
                h = self._hidden(o)
                if h.shape[1] == n:  # prompt pass; cached decoding steps have length 1
                    for dp, sp in zip(positions, src_positions):
                        h[:, dp, :] = source[layer, sp, :].to(h.dtype)
                    applied.append(True)
                return o
            hook = self.layers[layer].register_forward_hook(fn)
        try:
            ids = torch.tensor([prompt_ids], device=self.dev)
            with torch.inference_mode():
                out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                          max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        finally:
            if hook:
                hook.remove()
        if layer is not None:
            assert len(applied) == 1, f"patch applied {len(applied)} times, expected once"
        return out[0, n:].tolist()

    def ids_nospecial(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    def boundary_ok(self, prompt, prompt_ids, answer):
        """Joint tokenisation of prompt+continuation must start with the prompt's own token ids."""
        joint = self.ids(prompt + CONT_PREFIX + answer)
        sep = prompt_ids + self.ids_nospecial(CONT_PREFIX + answer)
        return joint == sep


def read_pairs(split):
    with (OUT / "pair_selection.csv").open(encoding="utf-8", newline="") as fh:
        return [r for r in csv.DictReader(fh) if r["split"] in split]


def qblock_len(P, prompt, ids):
    """Token length of the final (question) block, via prefix tokenisation."""
    head = prompt.rsplit("\n\n", 1)[0] + "\n\n"
    return len(ids) - len(P.ids(head))  # head tokenised alone ends at a block boundary


def read_archived():
    """trial_id -> Part 2 generated token ids."""
    with (ROOT / "results/part2/raw_generations.jsonl").open(encoding="utf-8") as fh:
        return {r["trial_id"]: r["generated_token_ids"] for r in map(json.loads, fh)}


def run_verify(P, args):
    import torch
    rows = read_pairs({"exploratory", "confirmatory"})
    archived = read_archived()
    ok = tot = 0
    out = []
    for r in rows:
        for kind, prompt in (("no_contradiction", r["clean_prompt"]), ("explicit_correction", r["corr_prompt"])):
            tid = f"{r['fact_id']}/{kind}/reviewed/reviewed"
            ids = torch.tensor([P.ids(prompt)], device=P.dev)
            with torch.inference_mode():
                g = P.model.generate(input_ids=ids, max_new_tokens=24, do_sample=False)[0, ids.shape[1]:].tolist()
            same = g == archived[tid]
            ok += same; tot += 1
            out.append(dict(trial_id=tid, identical_tokens=same))
    write(OUT / "verify_greedy.csv", out)
    print(f"greedy token-identical to Part 2: {ok}/{tot}")


def sites_for(k_max):
    return ["final", "qblock_all"] + [f"q{k}" for k in range(1, k_max)]


def site_positions(site, n_dest, n_src, qlen):
    if site == "final":
        return [n_dest - 1], [n_src - 1]
    if site == "qblock_all":
        return list(range(n_dest - qlen, n_dest)), list(range(n_src - qlen, n_src))
    k = int(site[1:])
    return [n_dest - 1 - k], [n_src - 1 - k]


def eval_pair(P, r, src_cache, dest_prompt, dest_label, cells, mismatch_src=None, sham=True):
    """cells: list of (layer, site) pairs to evaluate."""
    """All conditions for one fact and one destination prompt. Returns list of row dicts."""
    answers = [r["target_original"], r["target_new"]]
    clean_ids = P.ids(r["clean_prompt"])
    dest_ids = P.ids(dest_prompt)
    qlen = qblock_len(P, r["clean_prompt"], clean_ids)
    assert qlen == qblock_len(P, dest_prompt, dest_ids), "question block length differs"
    assert clean_ids[-qlen:] == dest_ids[-qlen:], "question-block tokens differ between clean and destination"
    bok = [P.boundary_ok(r["clean_prompt"], clean_ids, a) and P.boundary_ok(dest_prompt, dest_ids, a) for a in answers]
    base = dict(fact_id=r["fact_id"], dest=dest_label, boundary_ok_orig=bok[0], boundary_ok_new=bok[1])
    rows = []

    def add(cond, layer, site, s):
        rows.append(dict(base, condition=cond, layer=layer, site=site,
                         lp_orig=s[0]["total"], lp_new=s[1]["total"], D=s[0]["total"] - s[1]["total"],
                         first_orig=s[0]["first"], first_new=s[1]["first"],
                         ntok_orig=s[0]["n_tokens"], ntok_new=s[1]["n_tokens"]))
    add("intact_clean", "", "", P.score(clean_ids, answers))
    add("intact_corrupt", "", "", P.score(dest_ids, answers))
    own = P.capture(dest_ids)  # for the self-patch sham
    src = src_cache[r["fact_id"]]
    for layer, site in cells:
        dp, sp = site_positions(site, len(dest_ids), len(clean_ids), qlen)
        add("patched", layer, site, P.score(dest_ids, answers, layer, dp, src, sp))
        if sham:
            add("sham_self", layer, site, P.score(dest_ids, answers, layer, dp, own, dp))
            if mismatch_src is not None:
                # another fact's clean prompt has its own length: align from the end of ITS prompt
                m_len = mismatch_src.shape[1]
                mp = [m_len - (len(dest_ids) - p) for p in dp]
                assert min(mp) >= 0
                add("sham_mismatch", layer, site, P.score(dest_ids, answers, layer, dp, mismatch_src, mp))
    return rows


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_name(path.name + ".tmp")  # a disconnect mid-write must not corrupt the checkpoint
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
    print("wrote", path, len(rows), "rows")


def run_sweep(P, args, split, cells, outname, with_controls):
    pairs = read_pairs(split)
    if args.limit:
        pairs = pairs[:args.limit]
    # clean-prompt activations for every fact (~6 MB each, kept on the GPU)
    src_cache = {r["fact_id"]: P.capture(P.ids(r["clean_prompt"])) for r in pairs}
    allrows = []
    for i, r in enumerate(pairs):
        other = pairs[(i + 1) % len(pairs)]["fact_id"]
        allrows += eval_pair(P, r, src_cache, r["corr_prompt"], "explicit_correction/reviewed", cells,
                             mismatch_src=src_cache[other] if len(pairs) > 1 else None)
        if with_controls:
            sched = {}
            with (ROOT / "results/part2/trial_schedule.csv").open(encoding="utf-8", newline="") as fh:
                for s in csv.DictReader(fh):
                    sched[s["trial_id"]] = s["prompt"]
            for v in CONTROL_VARIANTS:
                allrows += eval_pair(P, r, src_cache, sched[f"{r['fact_id']}/explicit_correction/{v}"],
                                     f"explicit_correction/{v}", cells, sham=False)
            for v in CONTROL_VARIANTS:  # neutral-slot baseline: intact scores only
                nid = P.ids(sched[f"{r['fact_id']}/no_contradiction/{v}"])
                s = P.score(nid, [r["target_original"], r["target_new"]])
                allrows.append(dict(fact_id=r["fact_id"], dest=f"no_contradiction/{v}", condition="intact_neutral",
                                    lp_orig=s[0]["total"], lp_new=s[1]["total"], D=s[0]["total"] - s[1]["total"]))
        print(f"{i + 1}/{len(pairs)} {r['fact_id']}", flush=True)
        write(OUT / outname, allrows)  # incremental save (Colab can disconnect)


def sentence_prefix(trial):
    """How the model usually opens its answer, e.g. 'The capital of Tavira-04 is '."""
    return f"The {trial['property']} of {trial['subject']} is "


def donor_map():
    """Mismatched-fact donor for each fact: the next fact in the 90-fact list used by the confirm run."""
    pairs = read_pairs({"confirmatory", "non_eligible"})
    return {r["fact_id"]: pairs[(i + 1) % len(pairs)] for i, r in enumerate(pairs)}


def run_generate(P, args):
    """Generate answers and score full-sentence continuations under each intervention. Resumes per fact."""
    cfg = json.loads((OUT / "chosen_config.json").read_text())
    split = {"confirmatory"} | ({"non_eligible"} if args.also_non_eligible else set())
    pairs = read_pairs(split)
    if args.limit:
        pairs = pairs[:args.limit]
    donors = donor_map()
    with (ROOT / "results/part2/classified_trials.csv").open(encoding="utf-8", newline="") as fh:
        facts = {r["fact_id"]: r for r in csv.DictReader(fh)}
    archived = read_archived()
    path = FOLLOWUP / "patch_generations.csv"
    allrows = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as fh:
            allrows = list(csv.DictReader(fh))
    done = {r["fact_id"] for r in allrows}
    print(f"{len(done & {r['fact_id'] for r in pairs})}/{len(pairs)} facts already saved; skipping those", flush=True)
    for i, r in enumerate(pairs):
        if r["fact_id"] in done:
            continue
        clean_ids, dest_ids = P.ids(r["clean_prompt"]), P.ids(r["corr_prompt"])
        qlen = qblock_len(P, r["clean_prompt"], clean_ids)
        assert clean_ids[-qlen:] == dest_ids[-qlen:], "question-block tokens differ between clean and destination"
        # only three activation caches are alive at a time
        clean, own = P.capture(clean_ids), P.capture(dest_ids)
        other = P.capture(P.ids(donors[r["fact_id"]]["clean_prompt"]))
        prefix = sentence_prefix(facts[r["fact_id"]])
        sentences = [prefix + r["target_original"], prefix + r["target_new"]]
        bok = all(P.boundary_ok(p_, ids_, a) for p_, ids_ in
                  ((r["clean_prompt"], clean_ids), (r["corr_prompt"], dest_ids)) for a in sentences)
        intact = P.generate(dest_ids)
        reference = archived[f"{r['fact_id']}/explicit_correction/reviewed/reviewed"]

        def add(cond, config, layer, site, g, scored):
            allrows.append(dict(fact_id=r["fact_id"], split=r["split"], condition=cond, config=config,
                                layer=layer, site=site, same_as_intact=g == intact,
                                same_as_part2=g == reference,
                                response=P.tok.decode(g, skip_special_tokens=True),
                                generated_token_ids=json.dumps(g),
                                sent_lp_orig=scored[0]["total"], sent_lp_new=scored[1]["total"],
                                sent_D=scored[0]["total"] - scored[1]["total"], sent_boundary_ok=bok,
                                donor_fact_id=donors[r["fact_id"]]["fact_id"] if cond == "sham_mismatch" else ""))
        add("intact_corrupt", "", "", "", intact, P.score(dest_ids, sentences))
        for config in ("primary", "secondary"):
            layer, site = cfg[config]["layer"], cfg[config]["site"]
            dp, sp = site_positions(site, len(dest_ids), len(clean_ids), qlen)
            mp = [other.shape[1] - (len(dest_ids) - q) for q in dp]
            assert min(mp) >= 0
            for cond, src, src_pos in (("patched", clean, sp), ("sham_self", own, dp), ("sham_mismatch", other, mp)):
                add(cond, config, layer, site, P.generate(dest_ids, layer, dp, src, src_pos),
                    P.score(dest_ids, sentences, layer, dp, src, src_pos))
        del clean, own, other
        print(f"{i + 1}/{len(pairs)} {r['fact_id']}", flush=True)
        write(path, allrows)  # checkpoint after every fact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["verify", "explore", "confirm", "generate"])
    ap.add_argument("--limit", type=int, default=0, help="debug: first N facts only")
    ap.add_argument("--also-non-eligible", action="store_true")
    ap.add_argument("--qsites", type=int, default=26, help="number of end-aligned question-block sites")
    args = ap.parse_args()
    tok, model = load_model()
    P = Patcher(tok, model)
    if args.stage == "verify":
        return run_verify(P, args)
    if args.stage == "generate":
        return run_generate(P, args)
    if args.stage == "explore":
        cells = [(l, s) for l in range(P.n_layers) for s in sites_for(args.qsites)]
        return run_sweep(P, args, {"exploratory"}, cells, "explore_effects.csv", False)
    cfg = json.loads((OUT / "chosen_config.json").read_text())  # frozen before this stage
    cells = [(cfg[k]["layer"], cfg[k]["site"]) for k in ("primary", "secondary")]
    split = {"confirmatory"} | ({"non_eligible"} if args.also_non_eligible else set())
    run_sweep(P, args, split, cells, "confirm_effects.csv", True)


if __name__ == "__main__":
    main()
