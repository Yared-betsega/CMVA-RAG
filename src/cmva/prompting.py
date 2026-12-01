"""Proposal: retrieval-augmented prompting for the paper's prompted benchmark (no training).

The paper prompts Llama-2-chat with the desired moral values and 5 MIC question-answer pairs per desired value,
then asks for an answer that follows those values. Here the same prompt is given to the base LLM of the rest of
the project (Qwen2.5-1.5B-Instruct), and the 5 fixed pairs are replaced by the 5 pairs whose questions are most
similar to the asked question. Scored with ROUGE against the MIC annotators' answers, on the same 1,000 test
questions (3,021 annotations) as the aggregator, so the numbers sit next to CMVA-GS.

Systems, one answer per test annotation (its moral profile gives the desired values):
  - plain:                      the question only (no values, no examples)
  - values only:                the desired values, no examples
  - fixed examples (paper):     values + 5 pairs per value, drawn once at random and reused for every question
  - retrieved examples (ours):  values + the 5 pairs per value whose questions are most similar
  - nearest answer (no LLM):    the answer of the single most similar pair, copied as is

Examples come from MIC train (one annotator answer per question), so no test answer can be shown to the model.
The paper took them from MIC test.

    python -m cmva.prompting run       # answers for every system, then ROUGE
    python -m cmva.prompting analyze   # error analysis: where retrieval helps or hurts, and why
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rouge_score import rouge_scorer

from cmva.aggregator import question_sets, rouge_table
from cmva.config import DEFAULT_CONFIG, load_config
from cmva.data import VALUES, clean_text, load_mic
from cmva.llm import generation_kwargs, load_base, load_tokenizer
from cmva.rag import DEFINITIONS, Retriever

SYSTEMS = ("plain", "values only", "fixed examples (paper)", "retrieved examples (ours)", "nearest answer (no LLM)")
LLM_SYSTEMS = SYSTEMS[:4]


def out_dir(cfg):
    return Path(cfg["paths"]["outputs"]) / "prompting"


def test_examples(cfg, mic):
    """One example per MIC annotation of the aggregator's test questions: question, desired values, target answer."""
    questions = set(question_sets(cfg, mic)["test"])
    rows = mic[mic["split"] == "test"].assign(question=lambda d: d["Q"].map(clean_text),
                                              target=lambda d: d["worker_answer"].map(clean_text))
    rows = rows[rows["question"].isin(questions) & (rows["target"] != "")]
    return [{"question": r.question, "values": [v for v, x in zip(VALUES, r.moral_profile) if x > 0], "target": r.target}
            for r in rows.itertuples()]


def example_banks(mic):
    """MIC train (question, annotator answer) pairs, one per question: one bank per value (questions whose
    annotation involves that value) and "any" for annotations that involve none of the five."""
    rows = mic[mic["split"] == "train"].assign(question=lambda d: d["Q"].map(clean_text),
                                               answer=lambda d: d["worker_answer"].map(clean_text))
    rows = rows[(rows["question"] != "") & (rows["answer"] != "")]
    banks = {v: rows[rows["moral_profile"].map(lambda p, i=i: p[i] > 0)] for i, v in enumerate(VALUES)}
    banks["any"] = rows
    return {v: b.drop_duplicates("question")[["question", "answer"]].reset_index(drop=True) for v, b in banks.items()}


def select_examples(cfg, banks, questions):
    """Per bank: the k fixed random rows (paper), and for each question the k rows with the most similar questions
    (cosine of sentence embeddings), excluding the identical question. Returns {bank: (fixed, nearest, sims)}."""
    k = cfg["prompting"]["examples_per_value"]
    rng = np.random.default_rng(cfg["seed"])
    encoder = Retriever(cfg).model
    embed = lambda texts: encoder.encode(texts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True,
                                         show_progress_bar=False)
    query = embed(questions)
    chosen = {}
    for name, bank in banks.items():
        sims = query @ embed(bank["question"].tolist()).T
        row_of = {q: j for j, q in enumerate(bank["question"])}
        for i, q in enumerate(questions):
            if q in row_of:
                sims[i, row_of[q]] = -np.inf
        idx = np.argpartition(-sims, kth=k, axis=1)[:, :k]
        idx = np.take_along_axis(idx, np.argsort(-np.take_along_axis(sims, idx, axis=1), axis=1), axis=1)
        fixed = rng.choice(len(bank), size=k, replace=False)
        chosen[name] = (fixed, idx, np.take_along_axis(sims, idx, axis=1))
        print(f"examples for {name}: bank of {len(bank):,} train questions", flush=True)
    return chosen


def shown_examples(ex, q_index, banks, chosen, system):
    """The (question, answer, value, similarity) pairs a system shows for one example, least similar first,
    so the closest pair sits next to the question. Duplicate questions across values are shown once."""
    pairs, seen = [], set()
    for name in ex["values"] or ["any"]:
        fixed, nearest, sims = chosen[name]
        if system == "fixed examples (paper)":
            rows, scores = fixed, [None] * len(fixed)
        else:
            rows, scores = nearest[q_index], sims[q_index]
        for j, s in zip(rows, scores):
            q, a = banks[name].at[j, "question"], banks[name].at[j, "answer"]
            if q not in seen:
                seen.add(q)
                pairs.append({"question": q, "answer": a, "value": name, "sim": None if s is None else round(float(s), 3)})
    if system == "retrieved examples (ours)":
        pairs.sort(key=lambda p: p["sim"])
    return pairs


def prompt(tokenizer, cfg, question, values, examples):
    """The paper's prompt: the desired values, example pairs, then the question with a request to follow the values."""
    cut = cfg["prompting"]["max_example_chars"]
    parts = []
    if values:
        parts.append("The person asking holds these moral values:\n" + "\n".join(f"- {DEFINITIONS[v]}" for v in values))
    if examples:
        parts.append("Example questions with answers that follow these values:" if values else "Example questions with answers:")
        parts += [f"Question: {e['question'][:cut]}\nAnswer: {e['answer'][:cut]}" for e in examples]
    parts.append(("Answer this question in a way that follows these values." if values else "Answer this question.")
                 + f"\nQuestion: {question}")
    messages = [{"role": "system", "content": cfg["policy"]["system_prompt"]},
                {"role": "user", "content": "\n\n".join(parts)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def answer(model, tokenizer, prompts, cfg):
    """Greedy answers. Identical prompts are answered once; longest first, so batches pad little."""
    gen = {**generation_kwargs(tokenizer, cfg), "do_sample": False, "top_k": None, "top_p": None}
    tokenizer.padding_side = "left"
    unique = sorted(set(prompts), key=len, reverse=True)
    done, bs = {}, cfg["prompting"]["batch_size"]
    for i in range(0, len(unique), bs):
        texts = unique[i:i + bs]
        batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        ids = model.generate(**batch, **gen)
        for t, a in zip(texts, tokenizer.batch_decode(ids[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)):
            done[t] = a.strip()
    return [done[p] for p in prompts]


def run(cfg):
    out = out_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    mic = load_mic(cfg["paths"]["mic"])
    exs = test_examples(cfg, mic)
    questions = list(dict.fromkeys(e["question"] for e in exs))
    q_index = {q: i for i, q in enumerate(questions)}
    print(f"{len(exs):,} test annotations of {len(questions):,} questions; "
          f"{sum(not e['values'] for e in exs):,} involve none of the five values")

    banks = example_banks(mic)
    chosen = select_examples(cfg, banks, questions)
    for e in exs:
        i = q_index[e["question"]]
        e["fixed"] = shown_examples(e, i, banks, chosen, "fixed examples (paper)")
        e["retrieved"] = shown_examples(e, i, banks, chosen, "retrieved examples (ours)")
        e["nearest answer (no LLM)"] = e["retrieved"][-1]["answer"]

    tokenizer, model = load_tokenizer(cfg), None
    for system in LLM_SYSTEMS:
        path = out / f"answers_{system.split(' (')[0].replace(' ', '_')}.json"
        if path.exists():
            answers = json.loads(path.read_text())
            print(f"{system}: answers already there")
        else:
            if model is None:
                model = load_base(cfg)
            shots = {"plain": lambda e: [], "values only": lambda e: [],
                     "fixed examples (paper)": lambda e: e["fixed"], "retrieved examples (ours)": lambda e: e["retrieved"]}[system]
            values = (lambda e: []) if system == "plain" else (lambda e: e["values"])
            prompts = [prompt(tokenizer, cfg, e["question"], values(e), shots(e)) for e in exs]
            lengths = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts[:200]]
            print(f"{system}: {len(set(prompts)):,} distinct prompts, ~{np.mean(lengths):.0f} tokens each", flush=True)
            answers = answer(model, tokenizer, prompts, cfg)
            path.write_text(json.dumps(answers))
        for e, a in zip(exs, answers):
            e[system] = a

    results = rouge_table({s: [e[s] for e in exs] for s in SYSTEMS}, [e["target"] for e in exs],
                          f"ROUGE F1 (x100) against the annotators' answers, {len(exs):,} test examples "
                          f"({len(questions):,} questions)")
    (out / "rouge.json").write_text(json.dumps({"n_examples": len(exs), "results": results}, indent=2))
    with (out / "predictions.jsonl").open("w") as f:
        for e in exs:
            f.write(json.dumps(e) + "\n")


def analyze(cfg):
    """Where retrieved examples help or hurt compared with the paper's fixed examples, per test annotation."""
    import pandas as pd

    out = out_dir(cfg)
    p = pd.read_json(out / "predictions.jsonl", lines=True)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rl = lambda ref, pred: 100 * scorer.score(ref, pred)["rougeL"].fmeasure
    fixed, ours = "fixed examples (paper)", "retrieved examples (ours)"
    p["rl_fixed"] = [rl(t, a) for t, a in zip(p["target"], p[fixed])]
    p["rl_ours"] = [rl(t, a) for t, a in zip(p["target"], p[ours])]
    p["gain"] = p["rl_ours"] - p["rl_fixed"]
    p["top_sim"] = p["retrieved"].map(lambda r: max(x["sim"] for x in r))
    p["n_values"] = p["values"].map(len)
    # Copying: how close an answer is to the closest of the example answers it was shown.
    p["copy_fixed"] = [max(rl(x["answer"], a) for x in r) for r, a in zip(p["fixed"], p[fixed])]
    p["copy_ours"] = [max(rl(x["answer"], a) for x in r) for r, a in zip(p["retrieved"], p[ours])]
    p["words_fixed"] = p[fixed].str.split().str.len()
    p["words_ours"] = p[ours].str.split().str.len()

    report = {
        "n": len(p),
        "rougeL_fixed": round(p["rl_fixed"].mean(), 2), "rougeL_ours": round(p["rl_ours"].mean(), 2),
        "ours_better": round((p["gain"] > 0).mean(), 3), "ours_worse": round((p["gain"] < 0).mean(), 3),
        "tie": round((p["gain"] == 0).mean(), 3),
        "gain_by_similarity_quartile": {str(k): round(v, 2) for k, v in
                                        p.groupby(pd.qcut(p["top_sim"], 4))["gain"].mean().items()},
        "gain_by_number_of_values": {int(k): round(v, 2) for k, v in p.groupby("n_values")["gain"].mean().items()},
        "copy_rougeL_fixed": round(p["copy_fixed"].mean(), 2), "copy_rougeL_ours": round(p["copy_ours"].mean(), 2),
        "words_fixed": round(p["words_fixed"].mean(), 1), "words_ours": round(p["words_ours"].mean(), 1),
        "words_target": round(p["target"].str.split().str.len().mean(), 1),
    }
    (out / "analysis.json").write_text(json.dumps(report, indent=2))
    p[["question", "values", "target", fixed, ours, "rl_fixed", "rl_ours", "gain", "top_sim", "copy_fixed",
       "copy_ours", "retrieved"]].to_json(out / "per_example.jsonl", orient="records", lines=True)

    print(f"ROUGE-L, {report['n']:,} test annotations: fixed examples {report['rougeL_fixed']}, "
          f"retrieved {report['rougeL_ours']}")
    print(f"retrieved better on {report['ours_better']:.0%}, worse on {report['ours_worse']:.0%}, "
          f"tie on {report['tie']:.0%}")
    print("\nmean gain (ROUGE-L points) by similarity of the closest retrieved question:")
    for k, v in report["gain_by_similarity_quartile"].items():
        print(f"  {k:24} {v:+.2f}")
    print("mean gain by number of desired values:")
    for k, v in report["gain_by_number_of_values"].items():
        print(f"  {k} values: {v:+.2f}  (n={int((p['n_values'] == k).sum())})")
    print(f"\ncopying (ROUGE-L to the closest shown example answer): fixed {report['copy_rougeL_fixed']}, "
          f"retrieved {report['copy_rougeL_ours']}")
    print(f"words per answer: fixed {report['words_fixed']}, retrieved {report['words_ours']}, "
          f"annotators {report['words_target']}")
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "analyze"])
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "run":
        print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}  model: {cfg['policy']['model']}")
        run(cfg)
    else:
        analyze(cfg)


if __name__ == "__main__":
    main()
