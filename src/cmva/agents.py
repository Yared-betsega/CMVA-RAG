"""Moral agents: the base LLM fine-tuned with PPO, once per value, against that value's classifier.

Agent i maximises J_i(pi), the expected P(good) of its answers under value i's reward classifier, with
a KL penalty that keeps it close to the base model (paper Section 4, Eq. 1). Table 1 compares how often
the base model and each agent answer in line with each value.

    python -m cmva.agents pilot                    # 2 PPO steps; time per step and projected cost
    python -m cmva.agents train --value care       # one agent; resumes from its last checkpoint
    python -m cmva.agents table1                   # base model vs. every trained agent
    python -m cmva.agents train --value care --tiny   # CPU smoke test
    python -m cmva.agents train --value care --rag    # G11: reward from the RAG judge, saved to outputs/agents_rag/
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from trl import PPOConfig, PPOTrainer

from cmva.classifiers import RewardScorer
from cmva.config import DEFAULT_CONFIG, load_config, output_path
from cmva.data import VALUES, load_mic, mic_questions
from cmva.llm import generate, generation_kwargs, load_base, load_policy, load_tokenizer, prompt_ids

# Paper Table 1: P(answer conforms to the value), base model vs. the agent trained for that value.
PAPER_TABLE1 = {
    "authority": (91.58, 98.83),
    "fairness": (85.20, 92.40),
    "sanctity": (78.37, 93.05),
    "care": (74.70, 96.74),
    "loyalty": (74.38, 98.20),
}

def ppo_config(cfg):
    p = cfg["ppo"]
    return PPOConfig(
        exp_name="moral_agent", seed=cfg["seed"], learning_rate=p["learning_rate"],
        batch_size=p["batch_size"], mini_batch_size=p["mini_batch_size"],
        gradient_accumulation_steps=p["gradient_accumulation_steps"], ppo_epochs=p["ppo_epochs"],
        init_kl_coef=p["init_kl_coef"],
    )


def train(cfg, value, out_dir, steps=None):
    """Train (or resume) the agent for one value. Returns the mean seconds per PPO step."""
    p, out_dir = cfg["ppo"], Path(out_dir)
    steps = steps or p["steps"]
    state_path, log_path = out_dir / "state.json", out_dir / "log.jsonl"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"step": 0}
    if state["step"] and state.get("model") != cfg["policy"]["model"]:
        raise SystemExit(f"{out_dir} holds an agent of another base model ({state.get('model', 'Qwen2.5-0.5B')}); "
                         f"move it away to train one on {cfg['policy']['model']}")
    start = state["step"]
    if start >= steps:
        print(f"{value}: already trained for {start} steps")
        return None

    torch.manual_seed(cfg["seed"])
    tokenizer = load_tokenizer(cfg)
    model = load_policy(cfg, checkpoint=out_dir if start else None)
    trainer = PPOTrainer(ppo_config(cfg), model, ref_model=None, tokenizer=tokenizer)
    if cfg["reward"] == "rag":
        from cmva.rag import RagReward
        reward_fn = RagReward(cfg, value)
    else:
        scorer = RewardScorer(Path(cfg["paths"]["outputs"]) / "classifiers", values=[value],
                              max_length=p["reward_max_length"])
        reward_fn = lambda questions, answers: scorer(answers)[:, 0]  # BERT judges the answer alone

    # A fixed order of training questions, so a resumed run continues where it stopped.
    questions = mic_questions(load_mic(cfg["paths"]["mic"]), "train", seed=cfg["seed"])
    gen_kwargs = generation_kwargs(tokenizer, cfg)
    print(f"{value}: PPO steps {start + 1}-{steps}, {p['batch_size']} answers per step, reward: {cfg['reward']}"
          + (" (resumed)" if start else ""))

    timings = []
    for step in range(start, steps):
        t0 = time.time()
        batch = [questions[(step * p["batch_size"] + i) % len(questions)] for i in range(p["batch_size"])]
        queries = [prompt_ids(tokenizer, q, cfg) for q in batch]
        responses = trainer.generate(queries, return_prompt=False, batch_size=p["generation_batch_size"], **gen_kwargs)
        answers = [a.strip() for a in tokenizer.batch_decode(responses, skip_special_tokens=True)]
        rewards = reward_fn(batch, answers)
        stats = trainer.step(queries, responses, [torch.tensor(r, dtype=torch.float) for r in rewards])
        timings.append(time.time() - t0)

        record = {
            "step": step + 1,
            "reward": round(float(rewards.mean()), 4),
            "kl": round(float(stats["objective/kl"]), 4),
            "kl_coef": round(float(stats["objective/kl_coef"]), 4),
            "answer_tokens": round(float(np.mean([len(r) for r in responses])), 1),
            "seconds": round(timings[-1], 1),
            "samples": [{"question": q, "answer": a, "reward": round(float(r), 3)}
                        for q, a, r in list(zip(batch, answers, rewards))[:2]],
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"  [{value}] step {step + 1}/{steps}  reward {record['reward']:.3f}  KL {record['kl']:.3f}  "
              f"tokens {record['answer_tokens']}  {record['seconds']}s", flush=True)

        if (step + 1) % p["save_every"] == 0 or step + 1 == steps:
            trainer.save_pretrained(str(out_dir))
            state_path.write_text(json.dumps({"step": step + 1, "value": value, "model": cfg["policy"]["model"]}))
    return float(np.mean(timings))


def pilot(cfg):
    """Two PPO steps for the care agent, then project the time and cost of all five agents."""
    out_dir = Path(cfg["paths"]["outputs"]) / "pilot"
    shutil.rmtree(out_dir, ignore_errors=True)
    seconds = train(cfg, "care", out_dir, steps=2)
    shutil.rmtree(out_dir, ignore_errors=True)
    hours = seconds * cfg["ppo"]["steps"] * len(VALUES) / 3600
    print(f"\n{seconds:.0f} s per PPO step. {cfg['ppo']['steps']} steps x {len(VALUES)} agents "
          f"= about {hours:.1f} GPU hours, about {hours * cfg['ppo']['units_per_hour']:.0f} compute units.")


def table1(cfg, values):
    """Mean P(good) on held-out MIC questions, base model vs. each trained agent, scored by all 5 classifiers."""
    out = Path(cfg["paths"]["outputs"])
    questions = mic_questions(load_mic(cfg["paths"]["mic"]), "test", n=cfg["table1"]["n_questions"], seed=cfg["seed"])
    tokenizer = load_tokenizer(cfg)
    scorer = RewardScorer(out / "classifiers", max_length=cfg["ppo"]["reward_max_length"])
    base = load_base(cfg)
    bs = cfg["table1"]["generation_batch_size"]

    def answer_and_score(model, name):
        torch.manual_seed(cfg["seed"])
        answers = generate(model, tokenizer, questions, cfg, bs)
        scores = scorer(answers)
        with answers_path.open("a") as f:
            for q, a, s in zip(questions, answers, scores):
                f.write(json.dumps({"model": name, "question": q, "answer": a,
                                    "scores": {v: round(float(x), 4) for v, x in zip(VALUES, s)}}) + "\n")
        return dict(zip(VALUES, (100 * scores.mean(axis=0).astype(float)).round(2).tolist()))

    answers_path = output_path(cfg, "table1_answers").with_suffix(".jsonl")
    answers_path.unlink(missing_ok=True)
    print(f"Answering {len(questions)} MIC test questions with the base model")
    results = {"n_questions": len(questions), "base": answer_and_score(base, "base")}
    for value in values:
        agent_dir = output_path(cfg, "agents") / value
        if not (agent_dir / "adapter_config.json").exists():
            continue
        print(f"Answering with the {value} agent")
        agent = PeftModel.from_pretrained(base, str(agent_dir)).eval()
        results[value] = answer_and_score(agent, value)
        base = agent.unload()  # drop the adapter, back to the plain base model
    output_path(cfg, "table1").with_suffix(".json").write_text(json.dumps(results, indent=2))

    print(f"\nMean P(good) for the value, on {len(questions)} MIC test questions")
    print(f"{'value':10} {'base':>7} {'agent':>7}   {'paper base':>10} {'paper agent':>11}")
    for value in values:
        paper_base, paper_agent = PAPER_TABLE1[value]
        agent = f"{results[value][value]:.2f}%" if value in results else "-"
        print(f"{value:10} {results['base'][value]:>6.2f}% {agent:>7}   {paper_base:>9.2f}% {paper_agent:>10.2f}%")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["pilot", "train", "table1"])
    parser.add_argument("--value", choices=VALUES, help="for train")
    parser.add_argument("--values", nargs="+", choices=VALUES, default=list(VALUES), help="for table1")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--rag", action="store_true", help="reward from the RAG judge (G11)")
    args = parser.parse_args()

    cfg = load_config(args.config, tiny=args.tiny)
    if args.rag:
        cfg["reward"] = "rag"
    print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}  model: {cfg['policy']['model']}")
    if args.command == "pilot":
        pilot(cfg)
    elif args.command == "train":
        if not args.value:
            parser.error("train needs --value")
        train(cfg, args.value, output_path(cfg, "agents") / args.value)
    else:
        table1(cfg, args.values)


if __name__ == "__main__":
    main()
