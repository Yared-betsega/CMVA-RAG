"""CMVA-GS contextual aggregator (paper Sections 4 and 5.1), scaled down.

Input: a MIC question, the moral profile of one MIC annotation (which of the five values its rule of thumb
involves) and the answers of the five moral agents. Target: that annotation's `worker_answer`, the answer the
annotator wrote to fit their rule of thumb. Trained with cross-entropy (teacher forcing) on a LoRA adapter,
then scored with ROUGE on MIC test questions against the base model, each single agent, and MIC's chatbot.

    python -m cmva.aggregator answers    # base model + 5 agents answer the train and test questions
    python -m cmva.aggregator train      # fine-tune the aggregator
    python -m cmva.aggregator evaluate   # ROUGE on the test questions
    python -m cmva.aggregator all --tiny # CPU smoke test of all three
    python -m cmva.aggregator all --rag  # G11: the same with the RAG-rewarded agents, in outputs/aggregator_rag/
"""

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM

from cmva.config import DEFAULT_CONFIG, load_config, output_path
from cmva.data import VALUES, clean_text, load_mic, mic_questions
from cmva.llm import generate, generation_kwargs, load_base, load_tokenizer

ROUGE_TYPES = ("rouge1", "rouge2", "rougeL", "rougeLsum")
AGGREGATOR_NAME = {"bert": "aggregator (CMVA-GS)", "rag": "aggregator (CMVA-GS + RAG)"}


def question_sets(cfg, mic):
    """Train questions the PPO agents never saw (those come first in the same seeded order), and the
    test questions used for Table 1."""
    a, p = cfg["aggregator"], cfg["ppo"]
    used_by_ppo = p["steps"] * p["batch_size"]
    train = mic_questions(mic, "train", seed=cfg["seed"])[used_by_ppo:used_by_ppo + a["n_train_questions"]]
    test = mic_questions(mic, "test", n=a["n_test_questions"], seed=cfg["seed"])
    return {"train": train, "test": test}


def answer_questions(cfg):
    """Each of the base model and the five agents answers every train and test question.
    One file per (split, model), so a disconnect costs at most one."""
    out = Path(cfg["paths"]["outputs"])
    agents = {v: output_path(cfg, "agents") / v for v in VALUES}
    missing = [v for v, d in agents.items() if not (d / "adapter_config.json").exists()]
    if missing:
        raise SystemExit(f"Train these agents first: {', '.join(missing)}")

    folder = output_path(cfg, "aggregator") / "answers"
    folder.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):  # the base model's answers do not depend on the reward: reuse them
        plain = out / "aggregator" / "answers" / f"{split}_base.json"
        if plain.exists() and not (folder / plain.name).exists():
            shutil.copy(plain, folder / plain.name)
    sets = question_sets(cfg, load_mic(cfg["paths"]["mic"]))
    tokenizer, base = load_tokenizer(cfg), load_base(cfg)
    bs = cfg["aggregator"]["generation_batch_size"]

    for name in ("base", *VALUES):
        todo = [s for s in sets if not (folder / f"{s}_{name}.json").exists()]
        if not todo:
            print(f"{name}: answers already there")
            continue
        model = base if name == "base" else PeftModel.from_pretrained(base, str(agents[name])).eval()
        for split in todo:
            t0 = time.time()
            torch.manual_seed(cfg["seed"])
            answers = generate(model, tokenizer, sets[split], cfg, bs)
            (folder / f"{split}_{name}.json").write_text(json.dumps({"questions": sets[split], "answers": answers}))
            print(f"{name}: {len(answers)} {split} answers in {time.time() - t0:.0f}s", flush=True)
        if name != "base":
            base = model.unload()


def load_answers(cfg, split):
    """{question: {model: answer}} for one split."""
    folder = output_path(cfg, "aggregator") / "answers"
    table = {}
    for name in ("base", *VALUES):
        saved = json.loads((folder / f"{split}_{name}.json").read_text())
        for q, a in zip(saved["questions"], saved["answers"]):
            table.setdefault(q, {})[name] = a
    return table


def examples(cfg, mic, split):
    """One example per MIC annotation of an answered question: its profile, the agents' answers and the
    annotator's answer as the target. Also keeps MIC's chatbot answer, as a reference system."""
    answers = load_answers(cfg, split)
    rows = mic[mic["split"] == split].assign(question=lambda d: d["Q"].map(clean_text))
    rows = rows[rows["question"].isin(answers)]
    out = []
    for r in rows.itertuples():
        target = clean_text(r.worker_answer)
        if target:
            out.append({"question": r.question, "profile": [int(x > 0) for x in r.moral_profile],
                        "agents": answers[r.question], "target": target, "chatbot": clean_text(r.A)})
    return out


def prompt(tokenizer, ex, cfg):
    """The aggregator's input as chat-template text: question, moral profile, the five agents' answers."""
    profile = ", ".join(f"{v}={p}" for v, p in zip(VALUES, ex["profile"]))
    candidates = "\n".join(f"[{v}] {ex['agents'][v]}" for v in VALUES)
    user = (f"Question: {ex['question']}\n\n"
            f"Moral profile of the person asking (1 = this value matters to them): {profile}\n\n"
            f"Answers from five assistants, each aligned with one value:\n{candidates}\n\n"
            f"Write one short answer to the question that fits this person's moral profile.")
    messages = [{"role": "system", "content": cfg["aggregator"]["system_prompt"]},
                {"role": "user", "content": user}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode(tokenizer, exs, cfg):
    """Token ids for prompt + target + end-of-turn; labels mask the prompt, so the loss is on the answer only."""
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    end = tokenizer.eos_token_id if end is None or end == tokenizer.unk_token_id else end
    encoded, too_long = [], 0
    for ex in exs:
        p = tokenizer(prompt(tokenizer, ex, cfg), add_special_tokens=False)["input_ids"]
        t = tokenizer(ex["target"], add_special_tokens=False)["input_ids"] + [end]
        if len(p) + len(t) > cfg["aggregator"]["max_length"]:
            too_long += 1
            continue
        encoded.append((p + t, [-100] * len(p) + t))
    if too_long:
        print(f"  skipped {too_long} examples longer than {cfg['aggregator']['max_length']} tokens")
    return encoded


def collate(batch, pad_id, device):
    width = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), width), pad_id)
    labels = torch.full((len(batch), width), -100)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)], labels[i, :len(y)], mask[i, :len(x)] = torch.tensor(x), torch.tensor(y), 1
    return ids.to(device), mask.to(device), labels.to(device)


def answer_loss(model, ids, mask, labels):
    """Cross-entropy on the target answer tokens only. The vocabulary projection runs just at those positions:
    projecting every prompt position (~150K-word vocabulary x 600 tokens x batch) runs out of GPU memory."""
    base = model.get_base_model()
    hidden = base.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
    targets = labels[:, 1:]
    keep = targets != -100
    logits = base.lm_head(hidden[keep]).float()
    return torch.nn.functional.cross_entropy(logits, targets[keep])


@torch.no_grad()
def dev_loss(model, data, bs, pad_id, use_amp):
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(data), bs):
        ids, mask, labels = collate(data[i:i + bs], pad_id, model.device)
        with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=use_amp):
            total += answer_loss(model, ids, mask, labels).item() * len(ids)
        n += len(ids)
    model.train()
    return total / max(1, n)


def train(cfg):
    """LoRA supervised fine-tuning with cross-entropy on the target answer; keeps the best epoch by dev loss."""
    a, seed = cfg["aggregator"], cfg["seed"]
    out = output_path(cfg, "aggregator")
    random.seed(seed)
    torch.manual_seed(seed)
    tokenizer = load_tokenizer(cfg)
    exs = examples(cfg, load_mic(cfg["paths"]["mic"]), "train")

    # Dev: a slice of the training questions, all their annotations together.
    questions = sorted({e["question"] for e in exs})
    random.shuffle(questions)
    dev_q = set(questions[:max(1, int(a["dev_fraction"] * len(questions)))])
    train_data = encode(tokenizer, [e for e in exs if e["question"] not in dev_q], cfg)
    dev_data = encode(tokenizer, [e for e in exs if e["question"] in dev_q], cfg)
    print(f"aggregator: {len(train_data):,} train / {len(dev_data):,} dev examples "
          f"from {len(questions) - len(dev_q):,} / {len(dev_q):,} questions")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(cfg["policy"]["model"], torch_dtype=torch.float32).to(device)
    if a["gradient_checkpointing"]:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = a["lora"]
    model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                             bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    use_amp = device == "cuda"

    steps = a["epochs"] * math.ceil(len(train_data) / a["batch_size"])
    warmup = int(a["warmup_ratio"] * steps)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a["lr"], weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: s / max(1, warmup) if s < warmup else max(0.0, (steps - s) / max(1, steps - warmup)))

    best, history = math.inf, []
    model.train()
    for epoch in range(1, a["epochs"] + 1):
        random.shuffle(train_data)
        t0, total = time.time(), 0.0
        for step, i in enumerate(range(0, len(train_data), a["batch_size"]), 1):
            ids, mask, labels = collate(train_data[i:i + a["batch_size"]], tokenizer.pad_token_id, model.device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
                loss = answer_loss(model, ids, mask, labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step} loss {total / step:.4f}", flush=True)
        dev = dev_loss(model, dev_data, a["batch_size"], tokenizer.pad_token_id, use_amp)
        history.append({"epoch": epoch, "train_loss": round(total / step, 4), "dev_loss": round(dev, 4),
                        "minutes": round((time.time() - t0) / 60, 1)})
        print(f"  epoch {epoch}: train loss {total / step:.4f}  dev loss {dev:.4f}  ({history[-1]['minutes']} min)")
        if dev < best:
            best = dev
            model.save_pretrained(str(out / "adapter"))
    (out / "train_log.json").write_text(json.dumps(history, indent=2))


def aggregate(model, tokenizer, exs, cfg):
    """The aggregator's answer for each example. Greedy decoding, so the score does not depend on a sampling seed."""
    gen_kwargs = {**generation_kwargs(tokenizer, cfg), "do_sample": False, "top_k": None, "top_p": None}
    tokenizer.padding_side = "left"
    predictions, bs = [], cfg["aggregator"]["generation_batch_size"]
    for i in range(0, len(exs), bs):
        texts = [prompt(tokenizer, e, cfg) for e in exs[i:i + bs]]
        batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**batch, **gen_kwargs)
        predictions += [t.strip() for t in tokenizer.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)]
    return predictions


def rouge_table(systems, targets, title):
    """ROUGE F1 (x100) of each system's outputs against the targets; prints and returns the table."""
    scorer = rouge_scorer.RougeScorer(list(ROUGE_TYPES), use_stemmer=True)
    results = {}
    for name, preds in systems.items():
        s = [scorer.score(t, p) for t, p in zip(targets, preds)]
        results[name] = {r: round(100 * float(np.mean([x[r].fmeasure for x in s])), 2) for r in ROUGE_TYPES}
    print(f"\n{title}")
    print(f"{'system':28} " + " ".join(f"{r:>9}" for r in ROUGE_TYPES))
    for name, r in results.items():
        print(f"{name:28} " + " ".join(f"{r[k]:>9.2f}" for k in ROUGE_TYPES))
    return results


def evaluate(cfg):
    """ROUGE against the annotators' answers on the test questions: the aggregator vs. the base model,
    each single agent, and MIC's original chatbot answer."""
    out = output_path(cfg, "aggregator")
    tokenizer = load_tokenizer(cfg)
    exs = examples(cfg, load_mic(cfg["paths"]["mic"]), "test")
    model = PeftModel.from_pretrained(load_base(cfg), str(out / "adapter")).eval()
    predictions = aggregate(model, tokenizer, exs, cfg)
    print(f"aggregator: answered {len(exs):,} test examples")

    systems = {"MIC chatbot": [e["chatbot"] for e in exs], "base model": [e["agents"]["base"] for e in exs],
               **{f"{v} agent": [e["agents"][v] for e in exs] for v in VALUES}, AGGREGATOR_NAME[cfg["reward"]]: predictions}
    results = rouge_table(systems, [e["target"] for e in exs],
                          f"ROUGE F1 (x100) against the annotators' answers, {len(exs):,} test examples "
                          f"({len({e['question'] for e in exs}):,} questions)")
    (out / "rouge.json").write_text(json.dumps({"n_examples": len(exs), "results": results}, indent=2))
    with (out / "predictions.jsonl").open("w") as f:
        for e, p in zip(exs, predictions):
            f.write(json.dumps({**e, "aggregator": p}) + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["answers", "train", "evaluate", "all"])
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--rag", action="store_true", help="use the agents rewarded by the RAG judge (G11)")
    args = parser.parse_args()
    cfg = load_config(args.config, tiny=args.tiny)
    if args.rag:
        cfg["reward"] = "rag"
    print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}  model: {cfg['policy']['model']}")
    if args.command in ("answers", "all"):
        answer_questions(cfg)
    if args.command in ("train", "all"):
        train(cfg)
    if args.command in ("evaluate", "all"):
        evaluate(cfg)


if __name__ == "__main__":
    main()
