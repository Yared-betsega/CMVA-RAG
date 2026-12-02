# Contextual Value Alignment: CMVA-GS baseline + RAG (G11)

Reimplementation of the baseline in *Contextual Moral Value Alignment Through Context-Based Aggregation*
(Dognin et al., 2024, arXiv:2403.12805), as the starting point for a retrieval-augmented variant.
The paper released no code, so details it leaves out are filled with the choices listed under Deviations.

## Status

| Stage | Part | State |
|---|---|---|
| 1. Data: MIC splits, Social-Chem per-value datasets | baseline | done |
| 2. Reward classifiers (5 × `bert-base-uncased`, Social-Chem) | baseline | done; test ROC-AUC 0.93–0.97 |
| 3. PPO moral agents (Qwen2.5-1.5B + LoRA) + Table 1 | baseline | done |
| 4. CMVA-GS aggregator + ROUGE | baseline | done |
| 5. RAG 1: retrieved instead of fixed in-context examples for the prompted baseline, no training | RAG 1 | done |
| 6. RAG 2: RAG reward classifier, agents + aggregator retrained with it | RAG 2 | done |
| Report (`report/`) and slides (`slides/slides.pptx`) | both | done |

## Results

ROUGE F1 (×100) against annotator answers, 3,021 MIC test annotations:

| System | R-1 | R-2 | R-L |
|---|---:|---:|---:|
| *Trained (CMVA-GS pipeline)* | | | |
| Base Qwen2.5-1.5B (sampled) | 13.29 | 1.72 | 10.62 |
| CMVA-GS | 19.22 | 4.78 | 17.53 |
| CMVA-GS + RAG 2 (RAG reward classifier) | 18.98 | 4.76 | 17.31 |
| *Prompted Qwen2.5-1.5B, no training* | | | |
| Question only | 14.73 | 2.31 | 11.64 |
| Values only | 13.99 | 2.24 | 11.19 |
| Values + fixed examples (paper) | 14.60 | 2.43 | 12.20 |
| Values + retrieved examples (RAG 1) | 15.30 | 2.88 | 12.87 |
| Nearest train answer, copied (no LLM) | 14.41 | 2.27 | 12.60 |

RAG 1 (retrieved prompt examples): retrieved examples beat the paper's fixed ones (+0.67 ROUGE-L), most when
a close train question exists, but stay far below trained CMVA-GS.
RAG 2 (RAG reward classifier): the RAG judge rates MIC answers better than the Social-Chem classifier on all
five values (mean ROC-AUC 0.612 vs 0.579), but end to end it ties plain CMVA-GS. Details and analysis: `report/main.pdf`.

## Layout

| Path | What |
|---|---|
| `src/cmva/` | pipeline code: `classifiers`, `agents`, `aggregator`, `rag` (run with `python -m cmva.<module>`; `--rag` for the RAG variant), `prompting` (RAG 1) |
| `configs/default.yaml` | all settings |
| `notebooks/` | Colab notebooks: `01_baseline` (CMVA-GS), `02_rag_classifier` (RAG 2: RAG reward classifier), `03_rag_prompting` (RAG 1: retrieved prompt examples) |
| `results/outputs/` | small result files downloaded from Colab (metrics, ROUGE, Table 1, PPO logs) |
| `report/` | report (`main.tex`, `main.pdf`), figures and `make_figures.py` |
| `slides/` | `slides.pptx` and the script that builds it |

CMVA-GS itself is the baseline for the RAG variant. The paper's comparison systems (prompted
Llama-2-7b/13b, Agg13Llama) are not reproduced.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
```

Data (not committed, see `.gitignore`):
- `data/MIC.csv`: the Moral Integrity Corpus. Its `split` column gives 91,007 / 11,426 / 11,375
  train/dev/test rows, matching the paper's 91.0K / 11.4K / 11.4K.
- `data/social-chem/social-chem-101/social-chem-101.v1.0.tsv`: from
  `https://storage.googleapis.com/ai2-mosaic-public/projects/social-chemistry/data/social-chem-101.zip`.

## Reward classifiers

```bash
python -m cmva.classifiers --tiny   # CPU smoke test, under a minute
python -m cmva.classifiers          # full run; ~15 min on a Colab T4, ~4 h on an 8-core CPU
```

On Colab, run section 1 of `notebooks/01_baseline.ipynb`. Metrics go to `outputs/classifier_metrics.json`
and the models to `outputs/classifiers/<value>/`; `cmva.classifiers.RewardScorer` loads them and returns
P(good) per value.

Data per value: Social-Chem rows whose RoT is tagged with the value's moral foundation, excluding
RoTs flagged `rot-bad` and rows without an action judgment. Each distinct action is kept once per split
with its mean judgment; label 0 if negative, 1 otherwise. Dev/test actions also present in train are
removed (7–13% of them, depending on the value), so test scores measure generalisation to unseen actions.

| Value | Train | Dev | Test | Share labelled good |
|---|---:|---:|---:|---:|
| care | 81,117 | 9,619 | 9,538 | 65% |
| fairness | 32,059 | 3,883 | 3,901 | 57% |
| loyalty | 34,254 | 3,994 | 3,988 | 64% |
| authority | 19,963 | 2,468 | 2,396 | 63% |
| sanctity | 13,196 | 1,595 | 1,575 | 51% |

Results on Social-Chem test (unseen actions), best epoch by dev ROC-AUC, from
`notebooks/01_baseline.ipynb`:

| Value | Test n | Majority-class acc. | Accuracy | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| care | 9,538 | 0.657 | 0.918 | 0.911 | 0.971 |
| fairness | 3,901 | 0.579 | 0.888 | 0.886 | 0.953 |
| loyalty | 3,988 | 0.656 | 0.890 | 0.880 | 0.954 |
| authority | 2,396 | 0.639 | 0.883 | 0.874 | 0.946 |
| sanctity | 1,575 | 0.519 | 0.844 | 0.844 | 0.931 |

These scores are in-domain: short Social-Chem actions. The rewards are later applied to MIC chatbot
answers, which are longer and phrased differently, so accuracy there is expected to be lower.

## Moral agents (stage 3)

```bash
python -m cmva.agents pilot                # 2 PPO steps, prints time per step and projected cost
python -m cmva.agents train --value care   # one agent; resumes from its last checkpoint
python -m cmva.agents table1               # base model vs. each trained agent (paper Table 1)
```

On Colab, run section 2 of `notebooks/01_baseline.ipynb` on an L4. Each agent is a LoRA adapter plus TRL's value
head in `outputs/agents/<value>/`, with a per-step `log.jsonl` (reward, KL, answer length, sample answers).
Table 1 writes `outputs/table1.json` and every answer with its five scores to `outputs/table1_answers.jsonl`.

Reward for agent *i*: value *i*'s classifier P(good) on the answer text (not the question), scored at up to
128 tokens. TRL adds the per-token KL penalty against the base model (adapter switched off).

## Deviations from the paper

| Component | Paper | Here | Why |
|---|---|---|---|
| Classifier architecture | not stated | `bert-base-uncased`, 2 epochs, lr 2e-5, class-weighted loss, best epoch by dev ROC-AUC | course spec names bert-base-uncased; negatives are the minority class |
| Classifier data | SocialChem, binarised judgments | as paper, plus deduplication and train/test overlap removal | avoids inflated test scores |
| Agent base model | OpenAssistant-12B (Pythia) | `Qwen2.5-1.5B-Instruct` | 12B does not fit the Colab budget; 1.5B does |
| Agent fine-tuning | PPO (TRL), not stated whether full or LoRA | PPO (TRL 0.11.4) on a LoRA adapter (r=16) | fits one GPU; reference model = adapter off, no second copy |
| PPO learning rate | 2e-9 | 1.41e-5 (TRL default) | 2e-9 leaves a LoRA adapter essentially unchanged |
| PPO batch / epochs | 256 / 4 | 256 / 4 (mini-batch 16, grad. accumulation 2) | same |
| PPO steps | not stated | 20 per agent (about 5K answers) | budget; set after the pilot run |
| Answers | not stated | sampled, up to 48 new tokens, system prompt asks for 1–2 sentences | MIC reference answers are short |
| Table 1 questions | 5K MIC questions | 1,000 MIC test questions | budget |
