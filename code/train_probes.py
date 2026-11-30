"""Grouped, within-condition probes of the model's emitted answer class.

Only condition/fact combinations where the pilot emitted either exact answer are
included. Conditions without both emitted classes are explicitly marked not estimable.
"""
import csv
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

base = Path('LLM_Project/results')
data = list(csv.DictReader(open(base / 'pilot_model_outputs.csv', newline='')))
conditions = sorted({r['condition'] for r in data})
summary, folds, statuses = [], [], []
for cond in conditions:
    all_rows = [r for r in data if r['condition'] == cond]
    rows = [r for r in all_rows if r['label'] in ('0', '1')]
    classes = {int(r['label']) for r in rows}
    group_count = len({r['fact_id'] for r in rows})
    if classes != {0, 1} or group_count < 5:
        statuses.append({'condition': cond, 'status': 'not_estimable',
                         'reason': 'need both emitted answer classes and at least 5 distinct facts',
                         'n_valid': len(rows), 'n_original': sum(r['label']=='0' for r in rows),
                         'n_new': sum(r['label']=='1' for r in rows),
                         'n_unparsed': len(all_rows)-len(rows)})
        continue
    a = np.load(base / 'saved_activations' / f'{cond}.npz')
    byid = {str(fid): act for fid, act in zip(a['fact_ids'], a['activations'])}
    y = np.array([int(r['label']) for r in rows])
    groups = np.array([r['fact_id'] for r in rows])
    n_splits = min(5, group_count)
    cv = GroupKFold(n_splits=n_splits)
    layer_scores = {k: [] for k in range(a['activations'].shape[1])}
    for layer in range(a['activations'].shape[1]):
        X = np.stack([byid[r['fact_id']][layer] for r in rows])
        for fold, (train, test) in enumerate(cv.split(X, y, groups), start=1):
            if len(set(y[train])) < 2:
                continue
            model = make_pipeline(StandardScaler(), LogisticRegression(
                class_weight='balanced', max_iter=3000, random_state=0))
            model.fit(X[train], y[train])
            pred = model.predict(X[test])
            majority = int(np.bincount(y[train]).argmax())
            record = {
                'condition': cond, 'layer': layer, 'fold': fold,
                'accuracy': accuracy_score(y[test], pred),
                'precision_new_answer': precision_score(y[test], pred, pos_label=1, zero_division=0),
                'recall_new_answer': recall_score(y[test], pred, pos_label=1, zero_division=0),
                'f1_new_answer': f1_score(y[test], pred, pos_label=1, zero_division=0),
                'majority_baseline_accuracy': accuracy_score(y[test], np.full(len(test), majority)),
                'n_train': len(train), 'n_test': len(test),
            }
            folds.append(record)
            layer_scores[layer].append(record)
    for layer, records in layer_scores.items():
        if records:
            summary.append({
                'condition': cond, 'layer': layer,
                'accuracy_mean': np.mean([r['accuracy'] for r in records]),
                'accuracy_sd': np.std([r['accuracy'] for r in records], ddof=1) if len(records)>1 else 0,
                'precision_new_mean': np.mean([r['precision_new_answer'] for r in records]),
                'recall_new_mean': np.mean([r['recall_new_answer'] for r in records]),
                'f1_new_mean': np.mean([r['f1_new_answer'] for r in records]),
                'baseline_accuracy_mean': np.mean([r['majority_baseline_accuracy'] for r in records]),
                'n_valid': len(rows), 'n_original': int((y==0).sum()), 'n_new': int((y==1).sum()),
                'n_unparsed': len(all_rows)-len(rows), 'n_folds': len(records),
            })
    statuses.append({'condition': cond, 'status': 'estimated', 'reason': '',
                     'n_valid': len(rows), 'n_original': int((y==0).sum()),
                     'n_new': int((y==1).sum()), 'n_unparsed': len(all_rows)-len(rows)})

def write_csv(path, rows):
    if not rows:
        path.write_text('status\nno_estimable_results\n')
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
write_csv(base/'probe_results.csv', summary)
write_csv(base/'probe_fold_results.csv', folds)
write_csv(base/'probe_status.csv', statuses)
print('Probe condition status:')
for r in statuses: print(r)
print(f'Wrote {len(summary)} condition-layer means and {len(folds)} held-out fold scores.')
