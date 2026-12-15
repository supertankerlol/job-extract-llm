# job-extract-llm

Structured extraction from Russian-language IT job postings (hh.ru) with **open-weight LLMs**: a 7B teacher
served with **vLLM**, a 1.5B student distilled with **QLoRA**, and **evals** on a
human-checked gold set that show where the small model matches the large one and where it
does not.

The question: can a small fine-tuned model replace a 7B model on a narrow task, at a
fraction of the GPU cost, and can we *prove* it rather than eyeball it?

> Status: pipeline and evals are in place; results are being collected. Numbers below are
> filled in from `reports/results.md` as runs finish.

## Results

Gold set: 200 postings from hh.ru, labelled by the teacher and then checked and corrected
by hand. 95% confidence intervals come from a bootstrap over postings.

| Model | Prompt | overall | core_exact | skills F1 | valid JSON | throughput on T4 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct (baseline) | few-shot | _pending_ | | | | |
| Qwen2.5-1.5B + LoRA (student) | zero-shot | _pending_ | | | | |
| Qwen2.5-7B-Instruct-AWQ (teacher)* | few-shot | _pending_ | | | | |

\* The teacher's score is biased upward: the gold labels started from its answers.

## Pipeline

```mermaid
flowchart LR
    A[hh.ru postings, Kaggle snapshot] -->|load_kaggle_hh| B[postings JSONL]
    B -->|data: dedupe + split| C[gold candidates]
    B --> D[train pool]
    C -->|teacher 7B on vLLM| E[draft labels]
    E -->|label: human check| F[gold set]
    D -->|teacher 7B on vLLM| G[teacher answers]
    G -->|build_sft| H[SFT data]
    H -->|train_qlora| I[LoRA adapter]
    I -->|vLLM --enable-lora| J[student 1.5B]
    F --> K[evals]
    J --> K
```

## Design decisions

- **Schema first.** `schema.py` defines the output with pydantic. The JSON schema goes to
  the server as `response_format`, so vLLM uses constrained decoding and the model cannot
  produce broken JSON. Value checks (salary order, ranges) run after parsing, because
  grammar backends and OpenAI strict mode do not all support numeric constraints.
- **One prompt builder.** Training and inference build messages with the same function, so
  the chat template always matches. A mismatch there is a common reason why a
  fine-tuned model behaves strangely.
- **Harness, not a loop.** `harness.py` is async with a concurrency limit, retries with
  backoff, a one-shot *repair* call that feeds the validation error back to the model, and
  per-item checkpointing to JSONL, so a crash in the middle of 2,000 postings loses nothing.
- **Distillation, not hand labelling.** The 7B teacher labels the training pool; only the
  200-posting gold set is checked by a human. Gold postings are removed from training
  by id and by text hash.
- **Loss on the answer only.** The SFT data is in prompt-completion format, so the loss
  covers only the JSON the model must produce.
- **Shorter prompt for the student.** It is trained without the few-shot example, so each
  request is shorter and cheaper.
- **Honest evals.** Field-level scores (exact match for categories, ±2% for salaries,
  set-F1 for skills), bootstrap CIs, and a *paired* bootstrap for model comparisons. A
  2-point gain on 200 examples is noise; the report shows that.
- **Prompt injection.** The posting is wrapped as data, and the system prompt tells the
  model to ignore instructions inside it.

## Project layout

```
src/jobx/
  schema.py       output schema (pydantic) + response_format for the server
  prompts.py      system prompt, few-shot example, message builder (versioned)
  load_kaggle_hh.py  sample postings from the public Kaggle hh.ru dataset
  collect_hh.py   download fresh postings from the hh.ru API (needs an app token)
  data.py         HTML cleanup, JSONL IO, dedupe, reproducible gold/train split
  harness.py      async extraction client: structured output, retries, repair, checkpoints
  label.py        terminal tool to check and fix gold labels
  evals.py        field metrics, bootstrap CIs, paired comparison, markdown report
  build_sft.py    teacher answers -> prompt-completion SFT dataset
  train_qlora.py  QLoRA fine-tuning with TRL + PEFT (fits a free T4)
scripts/serve_vllm.sh   vLLM launch presets: teacher / base / student (+LoRA)
docs/KAGGLE.md          step-by-step run on a free Kaggle GPU
tests/                  unit tests (no GPU needed)
```

## Quick start

```bash
pip install -e ".[dev]"
pytest                      # runs on CPU, no model needed
```

The full run on a GPU is in [docs/KAGGLE.md](docs/KAGGLE.md).

## Limitations and next steps

- The gold set is small (200) and was drafted by the teacher. Next step: a second annotator
  on 50 postings to measure agreement.
- Skills are compared after light normalisation; synonyms outside the alias table count as misses.
- Next experiments: rank 8 vs 16 vs 32, 1 vs 2 epochs, Qwen 0.5B student, and a closed-model
  baseline through the OpenAI API for cost comparison.

## Data

hh.ru closed anonymous access to its vacancy API in 2026, so the project samples 2,500
postings from the public Kaggle dataset
[HH.ru IT vacancies](https://www.kaggle.com/datasets/vyacheslavpanteleev1/hhru-it-vacancies-from-20211025-to-20211202)
(47k IT postings, Moscow and Saint Petersburg, Oct–Dec 2021). `collect_hh` still works for
fresh data with an application token from dev.hh.ru (`HH_TOKEN`). Raw data is used for
research only and is not committed.
