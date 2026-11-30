"""Extract final prompt-token activations; defaults to all facts, supports pilot subset."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from model_setup import load_model

p = argparse.ArgumentParser()
p.add_argument('--n-facts', type=int, default=100, help='extract F001 through FNNN')
p.add_argument('--prompts', default='LLM_Project/results/prompts.csv')
p.add_argument('--out', default='LLM_Project/results/saved_activations')
a = p.parse_args()
with open(a.prompts, newline='') as f:
    rows = list(csv.DictReader(f))
rows = [r for r in rows if int(r['fact_id'][1:]) <= a.n_facts]
if not rows:
    raise SystemExit('No prompts selected; generate prompts first and check --n-facts.')
tok, model = load_model()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for cond in sorted({r['condition'] for r in rows}):
    xs = [r for r in rows if r['condition'] == cond]
    acts, token_counts = [], []
    for i, r in enumerate(xs, 1):
        inp = tok(r['prompt'], return_tensors='pt').to(model.device)
        token_counts.append(int(inp['input_ids'].shape[1]))
        with torch.inference_mode():
            z = model(**inp, output_hidden_states=True)
        # Index 0 is embedding output; indices 1..26 are transformer blocks.
        # -1 is the final input token immediately before the model generates an answer.
        acts.append(np.stack([h[0, -1].float().cpu().numpy() for h in z.hidden_states]))
        print(f'{cond}: {i}/{len(xs)} {r["fact_id"]}', flush=True)
    np.savez_compressed(
        out / f'{cond}.npz',
        fact_ids=np.array([r['fact_id'] for r in xs]),
        activations=np.stack(acts),
        token_position=np.array([-1]),
        prompt_token_counts=np.array(token_counts),
        layer_index=np.arange(acts[0].shape[0]),
    )
    print('saved', out / f'{cond}.npz', flush=True)
