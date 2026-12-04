"""Production Gemma runner and atomic, validated Drive-compatible checkpoints."""
import hashlib
import json
import os
import platform
import random
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from design import ROOT

MAX_NEW = 24
SEED = 7219


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def output_path(directory, trial):
    return directory / (trial["trial_id"].replace("/", "__") + ".json")


def fill_checkpoints(trials, directory, metadata, generate):
    directory.mkdir(parents=True, exist_ok=True)
    signature = digest(metadata)
    manifest = directory / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != metadata:
            raise ValueError("Checkpoint settings differ. Use the original runtime or a new run folder.")
    else:
        if any(directory.glob("F*.json")):
            raise ValueError("Checkpoint files exist without a settings manifest.")
        atomic_write(manifest, canonical(metadata).encode())
    expected = {output_path(directory, t): t for t in trials}
    if set(directory.glob("F*.json")) - expected.keys():
        raise ValueError("Unexpected checkpoints in run folder.")
    finished = {}
    for path, trial in expected.items():
        if path.exists():
            entry = json.loads(path.read_text())
            if entry["signature"] != signature or entry["trial"] != trial:
                raise ValueError(f"Incompatible checkpoint {path.name}")
            if digest(entry["generation"]) != entry["generation_sha256"]:
                raise ValueError(f"Invalid generation digest in {path.name}")
            finished[path] = entry["generation"]
    pending = list(expected.keys() - finished.keys())
    pending.sort()
    random.Random(SEED).shuffle(pending)
    print(f"Resuming with {len(finished)}/{len(trials)} completed trials.", flush=True)
    for index, path in enumerate(pending, len(finished) + 1):
        trial = expected[path]
        generation = generate(trial)
        entry = dict(signature=signature, trial=trial, generation=generation,
                     generation_sha256=digest(generation))
        atomic_write(path, canonical(entry).encode())
        finished[path] = generation
        if index % 25 == 0 or index == len(trials):
            print(f"Completed {index}/{len(trials)}", flush=True)
    return [dict(trial, **finished[path]) for path, trial in expected.items()]


def run_model(trials, checkpoint_root):
    import torch
    import transformers
    import accelerate
    import huggingface_hub

    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU runtime and rerun.")
    sys.path.insert(0, str(ROOT / "code"))
    from model_setup import MODEL_ID, load_model

    revision = huggingface_hub.model_info(MODEL_ID).sha
    major, _ = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        MODEL_ID, revision=revision
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=revision, dtype=dtype, device_map="auto"
    )
    model.eval()
    if not revision:
        raise RuntimeError("Could not resolve the Gemma checkpoint commit.")
    if not tokenizer.is_fast:
        raise RuntimeError("Prompt span auditing requires the fast tokenizer.")
    model.generation_config.output_hidden_states = False
    metadata = dict(
        model=MODEL_ID, revision=revision, gpu=torch.cuda.get_device_name(),
        dtype=str(next(model.parameters()).dtype), torch=str(torch.__version__),
        cuda=torch.version.cuda, transformers=transformers.__version__,
        accelerate=accelerate.__version__, huggingface_hub=huggingface_hub.__version__,
        python=platform.python_version(), tokenizer_sha256=digest(tokenizer.backend_tokenizer.to_str()),
        generation_config=json.loads(model.generation_config.to_json_string()),
        decoding=dict(max_new_tokens=MAX_NEW, do_sample=False, batch_size=1),
        seed=SEED, design_sha256=digest(trials), runner_sha256=digest(Path(__file__).read_text()),
        loader_sha256=digest((ROOT / "code/model_setup.py").read_text()),
        attention_implementation=getattr(model.config, "_attn_implementation", None),
    )
    cohort = checkpoint_root / digest(metadata)[:20]
    print(f"Run checkpoint directory: {cohort}", flush=True)

    def generate(trial):
        prompt = trial["prompt"]
        inputs = tokenizer(prompt, return_tensors="pt", return_offsets_mapping=True)
        offsets = inputs.pop("offset_mapping")[0].tolist()
        inputs = inputs.to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
        prompt_tokens = inputs.input_ids.shape[1]
        ids = output[0, prompt_tokens:].tolist()
        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        hit_cap = len(ids) == MAX_NEW and ids[-1] not in eos
        start = 0
        block_spans = []
        for block in prompt.split("\n\n"):
            end = start + len(block)
            indices = [index for index, (a, b) in enumerate(offsets) if b > start and a < end]
            block_spans.append([min(indices), max(indices) + 1])
            start = end + 2
        return dict(generated_at_utc=datetime.now(timezone.utc).isoformat(),
                    raw_response=tokenizer.decode(ids, skip_special_tokens=True),
                    generated_token_ids=ids, prompt_tokens=prompt_tokens,
                    block_token_spans=block_spans, hit_cap=hit_cap,
                    stop_reason="token_cap" if hit_cap else "eos" if ids and ids[-1] in eos else "other")

    return fill_checkpoints(trials, cohort, metadata, generate), metadata
