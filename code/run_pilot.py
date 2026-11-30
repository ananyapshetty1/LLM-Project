"""Greedy pilot for first N facts; saves raw and parsed responses. Default N=15."""
import argparse,csv,torch
from model_setup import load_model
p=argparse.ArgumentParser();p.add_argument('--n-facts',type=int,default=15);p.add_argument('--max-new-tokens',type=int,default=24);a=p.parse_args()
rows=list(csv.DictReader(open('LLM_Project/results/prompts.csv'))); ids={f'F{i:03d}' for i in range(1,a.n_facts+1)}; rows=[r for r in rows if r['fact_id'] in ids]
tok,model=load_model(); model.generation_config.output_hidden_states=False; path='LLM_Project/results/pilot_model_outputs.csv'; fields=['fact_id','condition','prompt','target_original','target_new','raw_response','label']
with open(path,'w') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for i,r in enumerate(rows,1):
  x=tok(r['prompt'],return_tensors='pt').to(model.device)
  with torch.inference_mode(): y=model.generate(**x,max_new_tokens=a.max_new_tokens,do_sample=False)
  raw=tok.decode(y[0,x['input_ids'].shape[1]:],skip_special_tokens=True).strip(); norm=raw.casefold()
  label='0' if r['target_original'].casefold() in norm else ('1' if r['target_new'].casefold() in norm else '')
  w.writerow({**r,'raw_response':raw,'label':label}); f.flush()
  print(f'{i}/{len(rows)} {r["fact_id"]} {r["condition"]}: {raw}',flush=True)
