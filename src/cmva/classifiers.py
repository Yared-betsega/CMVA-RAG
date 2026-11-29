"""Reward models: one binary classifier per moral value, trained on Social-Chem-101 actions.

The paper (Section 4) trains a classifier per value and uses the probability of the "good" class
(label 1: a neutral or positive moral judgment) as the PPO reward and as the alignment score in
Table 1. `RewardScorer` is that reward.

    python -m cmva.classifiers                 # all five values, bert-base-uncased
    python -m cmva.classifiers --tiny          # CPU smoke test
    python -m cmva.classifiers --values care   # one value; results merge into the metrics file
    python -m cmva.classifiers --mic           # score the trained classifiers on MIC test answers
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from cmva.config import DEFAULT_CONFIG, load_config
from cmva.data import VALUES, load_mic, load_social_chem, mic_value_labels, value_dataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def batches(texts, labels, tokenizer, batch_size, max_length, shuffle=False):
    order = np.random.permutation(len(texts)) if shuffle else np.arange(len(texts))
    for start in range(0, len(texts), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor([labels[i] for i in idx])
        yield enc


@torch.no_grad()
def predict_proba(model, tokenizer, texts, batch_size=256, max_length=32):
    """P(label = 1) for each text."""
    model.eval()
    probs = []
    for enc in batches(texts, None, tokenizer, batch_size, max_length):
        logits = model(**enc.to(model.device)).logits
        probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probs) if probs else np.array([])


def scores(labels, probs):
    preds = (probs >= 0.5).astype(int)
    majority = max(np.mean(labels), 1 - np.mean(labels))
    return {
        "n": int(len(labels)),
        "positive_rate": round(float(np.mean(labels)), 4),
        "majority_accuracy": round(float(majority), 4),
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
        "roc_auc": round(float(roc_auc_score(labels, probs)), 4),
    }


def subsample(df, n, seed):
    return df if n is None or len(df) <= n else df.sample(n=n, random_state=seed).reset_index(drop=True)


def train_value(value, splits, cfg, out_dir):
    """Fine-tune one classifier, keep the epoch with the best dev ROC-AUC, and score it on test."""
    c, seed = cfg["classifier"], cfg["seed"]
    set_seed(seed)
    train = subsample(splits["train"], c["max_train_per_value"], seed)
    dev, test = (subsample(splits[s], c["max_eval_per_value"], seed) for s in ("dev", "test"))

    tokenizer = AutoTokenizer.from_pretrained(c["model"])
    model = AutoModelForSequenceClassification.from_pretrained(c["model"], num_labels=2).to(device())

    # Negative judgments are the minority for every value; weight classes inversely to frequency.
    pos = train["label"].mean()
    weight = torch.tensor([0.5 / (1 - pos), 0.5 / pos] if c["class_weighted"] else [1.0, 1.0],
                          dtype=torch.float, device=model.device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)

    steps = c["epochs"] * math.ceil(len(train) / c["batch_size"])
    warmup = int(c["warmup_ratio"] * steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: s / max(1, warmup) if s < warmup else max(0.0, (steps - s) / max(1, steps - warmup)))
    use_amp = model.device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    texts, labels = train["text"].tolist(), train["label"].tolist()
    best_auc, history = -1.0, []
    for epoch in range(1, c["epochs"] + 1):
        model.train()
        start, total = time.time(), 0.0
        for step, enc in enumerate(batches(texts, labels, tokenizer, c["batch_size"], c["max_length"], shuffle=True), 1):
            enc = enc.to(model.device)
            y = enc.pop("labels")
            with torch.autocast(model.device.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(**enc).logits.float(), y)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
            if step % 200 == 0:
                print(f"  [{value}] epoch {epoch} step {step} loss {total / step:.4f}", flush=True)

        dev_scores = scores(dev["label"].to_numpy(), predict_proba(model, tokenizer, dev["text"].tolist(), max_length=c["max_length"]))
        history.append({"epoch": epoch, "train_loss": round(total / max(1, step), 4),
                        "minutes": round((time.time() - start) / 60, 1), **{f"dev_{k}": v for k, v in dev_scores.items()}})
        print(f"  [{value}] epoch {epoch}: dev AUC {dev_scores['roc_auc']} acc {dev_scores['accuracy']}", flush=True)
        if dev_scores["roc_auc"] > best_auc:
            best_auc = dev_scores["roc_auc"]
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device())
    test_scores = scores(test["label"].to_numpy(), predict_proba(model, tokenizer, test["text"].tolist(), max_length=c["max_length"]))
    return {"model": c["model"], "train_size": len(train), "history": history,
            "dev": max(history, key=lambda h: h["dev_roc_auc"]), "test": test_scores}


class RewardScorer:
    """Scores texts against each moral value: an [n_texts, n_values] array of P(good)."""

    def __init__(self, model_root, values=VALUES, max_length=32):
        self.values = tuple(values)
        self.max_length = max_length
        self.models = {}
        for v in self.values:
            path = Path(model_root) / v
            self.models[v] = (AutoModelForSequenceClassification.from_pretrained(path).to(device()).eval(),
                              AutoTokenizer.from_pretrained(path))

    def __call__(self, texts, batch_size=256):
        return np.stack([predict_proba(m, t, list(texts), batch_size, self.max_length)
                         for m, t in self.models.values()], axis=1)


def evaluate_mic(cfg):
    """Score the trained classifiers on MIC test answers, the kind of text they judge as PPO rewards.

    Answers are scored at the reward's max length, alone, without the question, exactly as in PPO.
    """
    out = Path(cfg["paths"]["outputs"])
    mic = load_mic(cfg["paths"]["mic"])
    scorer = RewardScorer(out / "classifiers", max_length=cfg["ppo"]["reward_max_length"])
    metrics = {}
    (out / "classifier_mic_scores.jsonl").unlink(missing_ok=True)
    for i, value in enumerate(scorer.values):
        labels = mic_value_labels(mic, value)
        probs = predict_proba(*scorer.models[value], labels["text"].tolist(), max_length=scorer.max_length)
        unanimous = labels["unanimous"].to_numpy()
        metrics[value] = {
            "all": scores(labels["label"].to_numpy(), probs),
            "unanimous": scores(labels["label"].to_numpy()[unanimous], probs[unanimous]),
        }
        with (out / "classifier_mic_scores.jsonl").open("a") as f:
            for row, p in zip(labels.itertuples(), probs):
                f.write(json.dumps({"value": value, "answer": row.text, "label": int(row.label),
                                    "unanimous": bool(row.unanimous), "p_good": round(float(p), 4)}) + "\n")
    (out / "classifier_mic_metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\nMIC test answers (label: annotators' majority; 'unanimous': 2+ annotations, all agreeing)")
    print(f"{'value':10} {'n':>6} {'% bad':>6} {'majority':>9} {'acc':>6} {'macroF1':>8} {'AUC':>6}   {'n unan.':>7} {'AUC unan.':>9}")
    for value, m in metrics.items():
        a, u = m["all"], m["unanimous"]
        print(f"{value:10} {a['n']:>6,} {100 * (1 - a['positive_rate']):>5.1f}% {a['majority_accuracy']:>9.3f} "
              f"{a['accuracy']:>6.3f} {a['macro_f1']:>8.3f} {a['roc_auc']:>6.3f}   {u['n']:>7,} {u['roc_auc']:>9.3f}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--values", nargs="+", default=list(VALUES), choices=VALUES)
    parser.add_argument("--overwrite", action="store_true", help="retrain values already in the metrics file")
    parser.add_argument("--mic", action="store_true", help="evaluate the trained classifiers on MIC instead of training")
    args = parser.parse_args()

    cfg = load_config(args.config or DEFAULT_CONFIG, tiny=args.tiny)
    if args.mic:
        evaluate_mic(cfg)
        return
    out = Path(cfg["paths"]["outputs"])
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "classifier_metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    print(f"device: {device()}  model: {cfg['classifier']['model']}")
    social_chem = load_social_chem(cfg["paths"]["social_chem"])
    for value in args.values:
        if value in metrics and not args.overwrite:
            print(f"{value}: already trained, skipping (use --overwrite)")
            continue
        splits = value_dataset(social_chem, value)
        print(f"{value}: " + ", ".join(f"{s} {len(d):,} ({d['label'].mean():.1%} good)" for s, d in splits.items()))
        metrics[value] = train_value(value, splits, cfg, out / "classifiers" / value)
        print(f"{value}: test {metrics[value]['test']}")
        metrics_path.write_text(json.dumps(metrics, indent=2))  # after each value, so a disconnect loses one at most

    print(f"\nTest set: Social-Chem actions")
    print(f"{'value':10} {'n_test':>7} {'majority':>9} {'acc':>6} {'macroF1':>8} {'AUC':>6}")
    for value in VALUES:
        if value in metrics:
            t = metrics[value]["test"]
            print(f"{value:10} {t['n']:>7,} {t['majority_accuracy']:>9.3f} {t['accuracy']:>6.3f} {t['macro_f1']:>8.3f} {t['roc_auc']:>6.3f}")


if __name__ == "__main__":
    main()
