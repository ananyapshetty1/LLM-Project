"""Answer-class probes on all 100 facts (the Part 1 pilot used F001-F015).

  python code/probe_all_facts.py extract   # GPU: final-prompt-token activations for 500 prompts
  python code/probe_all_facts.py train     # CPU: probes + category and lexical baselines
  python code/probe_all_facts.py permute   # CPU, optional: label-permutation controls at layers 13 and 26
  python code/probe_all_facts.py plot      # CPU: layer-wise plots

Labels are the audited Part 2 answers on the `reviewed` layout, whose prompts are the same text as
Part 1's. The model is the pinned Part 2 checkpoint in float16. Outputs go to results/followup/probe/,
so the pilot results are left untouched. no_contradiction and weak_hint are skipped (0 and 2 `new` answers).
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/followup/probe"
CONDITIONS = {"direct_assertion": "Direct assertion", "evidence_backed_claim": "Registry claim",
              "explicit_correction": "Explicit correction"}
CLASSES = {"original": 0, "new": 1}
MIN_PER_CLASS = 5  # one per fold
SEED = 0
PERM_LAYERS = (13, 26)  # the two layers quoted in the report; fixed in advance


def read_trials():
    """condition -> the 100 Part 2 trials on the reviewed layout, in fact order."""
    with (ROOT / "results/part2/classified_trials.csv").open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh)
                if r["order"] == "reviewed" and r["position"] == "reviewed" and r["condition"] in CONDITIONS]
    out = {}
    for r in sorted(rows, key=lambda r: r["fact_id"]):
        out.setdefault(r["condition"], []).append(r)
    return out


def extract():
    sys.path.insert(0, str(ROOT / "part3"))
    todo = {c: rows for c, rows in sorted(read_trials().items())
            if not (OUT / "activations" / f"{c}.npz").exists()}
    if not todo:
        print("all activations already saved")
        return
    import torch
    from patch import load_model  # pinned revision, tokenizer hash check, float16

    tok, model = load_model()
    (OUT / "activations").mkdir(parents=True, exist_ok=True)
    for cond, rows in todo.items():
        acts = []
        for i, r in enumerate(rows, 1):
            inp = tok(r["prompt"], return_tensors="pt").to(model.device)
            with torch.inference_mode():
                z = model(**inp, output_hidden_states=True, use_cache=False)
            # Same read-out as Part 1: embeddings + 26 blocks, final prompt token.
            acts.append(np.stack([h[0, -1].float().cpu().numpy() for h in z.hidden_states]))
            del z
            if i % 10 == 0 or i == len(rows):
                print(f"{cond}: {i}/{len(rows)}", flush=True)
        tmp = OUT / "activations" / f"{cond}.tmp.npz"
        np.savez_compressed(tmp, fact_ids=np.array([r["fact_id"] for r in rows]),
                            activations=np.stack(acts).astype(np.float16))
        tmp.replace(OUT / "activations" / f"{cond}.npz")  # checkpoint per condition


def folds(y):
    """Stratified 5-fold. There is one row per fact, so no fact is ever in both train and test."""
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(y, y))


def linear():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(class_weight="balanced", max_iter=3000, random_state=SEED)


def out_of_fold(make_model, X, y, splits):
    """Predictions for every row from a model that never saw it. Preprocessing is fit on train rows only."""
    pred, fold = np.zeros(len(y), int), np.zeros(len(y), int)
    for k, (train_idx, test_idx) in enumerate(splits, 1):
        m = make_model().fit(X[train_idx], y[train_idx])
        pred[test_idx], fold[test_idx] = m.predict(X[test_idx]), k
    return pred, fold


def scores(y, pred, fold):
    """Pooled out-of-fold scores, plus the spread of per-fold accuracy."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                fold_accuracy_sd=np.std([accuracy_score(y[fold == k], pred[fold == k])
                                         for k in np.unique(fold)], ddof=1))


def activation_probe():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), linear())


def baselines(rows, y, splits):
    """name -> out-of-fold predictions without using any activations."""
    from sklearn.dummy import DummyClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    category = np.array([[r["category"]] for r in rows])
    prompts = np.array([r["prompt"] for r in rows], dtype=object)
    return {
        "majority_class": out_of_fold(lambda: DummyClassifier(strategy="most_frequent"), category, y, splits),
        "category_only": out_of_fold(
            lambda: make_pipeline(OneHotEncoder(handle_unknown="ignore"), linear()), category, y, splits),
        "lexical_char_ngrams": out_of_fold(
            lambda: make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)), linear()),
            prompts, y, splits),
    }


def labelled(rows):
    keep = [r for r in rows if r["label"] in CLASSES]
    y = np.array([CLASSES[r["label"]] for r in keep])
    return keep, y


def load_X(cond, keep):
    a = np.load(OUT / "activations" / f"{cond}.npz")
    byid = dict(zip(a["fact_ids"].tolist(), a["activations"]))
    return np.stack([byid[r["fact_id"]] for r in keep]).astype(np.float32)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def train():
    results, base_rows, predictions, statuses = [], [], [], []
    for cond, rows in sorted(read_trials().items()):
        keep, y = labelled(rows)
        counts = dict(n_valid=len(y), n_original=int((y == 0).sum()), n_new=int((y == 1).sum()),
                      n_excluded=len(rows) - len(y))
        ok = min(counts["n_original"], counts["n_new"]) >= MIN_PER_CLASS
        statuses.append(dict(condition=cond, status="estimated" if ok else "not_estimable", **counts))
        print(statuses[-1])
        if not ok:
            continue
        splits = folds(y)

        def record(model, layer, pred, fold):
            predictions.extend(dict(condition=cond, model=model, layer=layer, fact_id=r["fact_id"],
                                    category=r["category"], fold=int(k), label=int(t), prediction=int(q))
                               for r, k, t, q in zip(keep, fold, y, pred))

        for name, (pred, fold) in baselines(keep, y, splits).items():
            base_rows.append(dict(condition=cond, baseline=name, **scores(y, pred, fold), **counts))
            record(name, "", pred, fold)
        X = load_X(cond, keep)
        for layer in range(X.shape[1]):
            pred, fold = out_of_fold(activation_probe, X[:, layer], y, splits)
            results.append(dict(condition=cond, layer=layer, **scores(y, pred, fold), **counts))
            record("activation_probe", layer, pred, fold)
            print(f"{cond}: layer {layer + 1}/{X.shape[1]}", flush=True)
        write(OUT / "probe_results.csv", results)  # checkpoint after every condition
        write(OUT / "baselines.csv", base_rows)
        write(OUT / "fold_predictions.csv", predictions)
    write(OUT / "probe_status.csv", statuses)
    for b in base_rows:
        print(f"{b['condition']:24s} {b['baseline']:22s} acc {b['accuracy']:.3f}  balanced {b['balanced_accuracy']:.3f}")
    print("wrote", OUT / "probe_results.csv")


def permute(n_perm=200):
    """Null distributions of balanced accuracy: labels shuffled across all facts, and within category."""
    from sklearn.metrics import balanced_accuracy_score

    path = OUT / "permutation.csv"
    out = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as fh:
            out = list(csv.DictReader(fh))
    done = {(r["condition"], int(r["layer"]), r["shuffle"]) for r in out}
    for cond, rows in sorted(read_trials().items()):
        keep, y = labelled(rows)
        X = load_X(cond, keep)
        category = np.array([r["category"] for r in keep])
        for layer in (l for l in PERM_LAYERS if l < X.shape[1]):
            pred, _ = out_of_fold(activation_probe, X[:, layer], y, folds(y))
            observed = balanced_accuracy_score(y, pred)
            for kind in ("all_facts", "within_category"):
                if (cond, layer, kind) in done:
                    continue
                rng = np.random.default_rng(SEED)
                null = []
                for i in range(n_perm):
                    if kind == "all_facts":
                        z = rng.permutation(y)
                    else:
                        z = y.copy()
                        for c in np.unique(category):
                            z[category == c] = rng.permutation(y[category == c])
                    q, _ = out_of_fold(activation_probe, X[:, layer], z, folds(z))
                    null.append(balanced_accuracy_score(z, q))
                    if (i + 1) % 50 == 0:
                        print(f"{cond} layer {layer} {kind}: {i + 1}/{n_perm}", flush=True)
                null = np.array(null)
                out.append(dict(condition=cond, layer=layer, shuffle=kind, observed_balanced_accuracy=observed,
                                null_mean=null.mean(), null_95th=np.percentile(null, 95),
                                p_value=(1 + (null >= observed - 1e-12).sum()) / (1 + n_perm), n_permutations=n_perm))
                write(path, out)
    for r in out:
        print(r)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (OUT / "probe_results.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    with (OUT / "baselines.csv").open(encoding="utf-8", newline="") as fh:
        base = {(r["condition"], r["baseline"]): r for r in csv.DictReader(fh)}
    conds = [c for c in CONDITIONS if any(r["condition"] == c for r in rows)]
    fig, axes = plt.subplots(2, len(conds), figsize=(4 * len(conds), 5.6), sharex=True, sharey=True, squeeze=False)
    for col, cond in enumerate(conds):
        g = sorted((r for r in rows if r["condition"] == cond), key=lambda r: int(r["layer"]))
        x = [int(r["layer"]) for r in g]
        for row, (key, label) in enumerate((("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"))):
            ax = axes[row][col]
            ax.plot(x, [float(r[key]) for r in g], color="#222222", label="Activation probe")
            for name, text, color in (("majority_class", "Majority class", "#8c8c8c"),
                                      ("category_only", "Category only", "#dd8452"),
                                      ("lexical_char_ngrams", "Prompt characters", "#4c72b0")):
                ax.axhline(float(base[cond, name][key]), color=color, ls="--", lw=1, label=text)
            ax.set_ylim(0, 1.05)
            if col == 0:
                ax.set_ylabel(f"{label} (pooled out-of-fold)")
        axes[0][col].set_title(f"{CONDITIONS[cond]}\n{g[0]['n_original']} original / {g[0]['n_new']} new")
        axes[1][col].set_xlabel("Layer index (0 = embeddings)")
    axes[0][-1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "probe_layers.png", dpi=200)
    fig.savefig(OUT / "probe_layers.pdf")
    print("wrote", OUT / "probe_layers.png")


if __name__ == "__main__":
    {"extract": extract, "train": train, "permute": permute, "plot": plot}[sys.argv[1]]()
