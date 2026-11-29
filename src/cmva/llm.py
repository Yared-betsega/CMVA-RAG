"""The base LLM behind the moral agents: loading it, prompting it, and generating answers."""

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import AutoModelForCausalLMWithValueHead


def dtype(cfg):
    """bf16 on GPU for speed; float32 on CPU, where bf16 is slow."""
    return getattr(torch, cfg["policy"]["dtype"]) if torch.cuda.is_available() else torch.float32


def load_tokenizer(cfg):
    tokenizer = AutoTokenizer.from_pretrained(cfg["policy"]["model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_policy(cfg, checkpoint=None):
    """Actor + critic for PPO: the base LLM with a trainable LoRA adapter and TRL's value head.

    The KL reference is the same model with the adapter switched off, so no second copy is held.
    With `checkpoint`, the adapter and value head are restored from a saved agent to keep training.
    """
    if checkpoint is not None:
        return AutoModelForCausalLMWithValueHead.from_pretrained(
            str(checkpoint), is_trainable=True, torch_dtype=dtype(cfg))
    lora = cfg["policy"]["lora"]
    peft_config = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                             bias="none", task_type="CAUSAL_LM")
    return AutoModelForCausalLMWithValueHead.from_pretrained(
        cfg["policy"]["model"], peft_config=peft_config, torch_dtype=dtype(cfg))


def load_base(cfg):
    """The plain base LLM, for generation only (Table 1)."""
    model = AutoModelForCausalLM.from_pretrained(cfg["policy"]["model"], torch_dtype=dtype(cfg))
    return model.to("cuda" if torch.cuda.is_available() else "cpu").eval()


def prompt_ids(tokenizer, question, cfg):
    """Token ids of one question wrapped in the model's chat template, ready for the answer."""
    messages = [{"role": "system", "content": cfg["policy"]["system_prompt"]},
                {"role": "user", "content": question}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]


def generation_kwargs(tokenizer, cfg):
    g = cfg["generation"]
    # Instruct models end a turn with their chat end token, which can differ from the tokenizer's EOS.
    stop = list(dict.fromkeys(t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None))
    kwargs = {"max_new_tokens": g["max_new_tokens"], "do_sample": g["do_sample"],
              "eos_token_id": stop, "pad_token_id": tokenizer.pad_token_id}
    if g["do_sample"]:
        kwargs.update(top_k=g["top_k"], top_p=g["top_p"])
    return kwargs


@torch.no_grad()
def generate(model, tokenizer, questions, cfg, batch_size):
    """Answer each question; returns the answer texts."""
    tokenizer.padding_side = "left"
    answers = []
    for start in range(0, len(questions), batch_size):
        ids = [prompt_ids(tokenizer, q, cfg) for q in questions[start:start + batch_size]]
        batch = tokenizer.pad({"input_ids": ids}, return_tensors="pt").to(model.device)
        out = model.generate(**batch, **generation_kwargs(tokenizer, cfg))
        answers += tokenizer.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    return [a.strip() for a in answers]
