# Running the pipeline on a free Kaggle GPU

Kaggle gives a free NVIDIA T4 (16 GB) with a weekly GPU quota. You need a phone-verified
account to turn on GPU and internet.

Notebook settings: **Accelerator → GPU T4 x1**, **Internet → On**, and
**Add Input → "HH.ru IT vacancies"** (the data source; hh.ru closed its open API in 2026).
The ready notebook is `notebooks/kaggle_stage1.ipynb`: File → Import Notebook.

Use two separate notebooks. vLLM and the training stack pin different library versions, and
mixing them in one environment often breaks one of them.

- **Notebook A — serve:** collect data, run the teacher, the baselines and the student.
- **Notebook B — train:** QLoRA fine-tuning.

Files move between them through Kaggle Datasets, or you can download them and upload them again.

---

## Notebook A — data and inference

### 1. Install

```python
!git clone https://github.com/supertankerlol/job-extract-llm.git
%cd job-extract-llm
!pip install -q vllm -e ".[dev]"
```

### 2. Load postings (~1 min)

```python
!python -m jobx.load_kaggle_hh --n 2500
!python -m jobx.data --n-gold 200
```

This samples 2,500 postings: 200 for the gold set, the rest for training.

### 3. Start the teacher model in the background

```python
import subprocess, time, urllib.request

server = subprocess.Popen("bash scripts/serve_vllm.sh teacher > vllm.log 2>&1", shell=True)
for _ in range(120):
    try:
        urllib.request.urlopen("http://localhost:8000/v1/models")
        print("ready")
        break
    except Exception:
        time.sleep(5)
else:
    print(open("vllm.log").read()[-3000:])
```

### 4. Run the teacher on everything

```python
TEACHER = "Qwen/Qwen2.5-7B-Instruct-AWQ"
!python -m jobx.harness --input data/gold_candidates.jsonl --output runs/preds/teacher-gold.jsonl --model {TEACHER} --concurrency 32
!python -m jobx.harness --input data/train_pool.jsonl --output runs/preds/teacher-train.jsonl --model {TEACHER} --concurrency 32
```

The harness prints throughput (items/s, tokens/s). Write it down for the README.

### 5. Save the results

```python
server.kill()
!zip -qr /kaggle/working/stage1.zip data runs/preds vllm.log
```

Download `stage1.zip` from the Output panel.

---

## On your computer — build the gold set (about 2 hours, can be split over days)

```bash
pip install -e .
python -m jobx.label --candidates data/gold_candidates.jsonl \
    --pre runs/preds/teacher-gold.jsonl --out data/gold.jsonl
```

Check each label and fix the mistakes. The tool resumes where you stopped. When you finish:

```bash
python -m jobx.evals score --gold data/gold.jsonl --pred runs/preds/teacher-gold.jsonl \
    --name teacher-7b-awq --report reports/results.md
python -m jobx.build_sft --gold data/gold.jsonl
```

Note: the teacher's score here is biased upward, because the gold set started from its
answers. Say so in the README. The fair comparisons are baseline vs. student.

---

## Notebook B — training (~1 hour)

Upload `data/sft/` as a Kaggle Dataset or attach the zip.

```python
!git clone https://github.com/supertankerlol/job-extract-llm.git
%cd job-extract-llm
!pip install -q -e ".[train]"
!python -m jobx.train_qlora --base Qwen/Qwen2.5-1.5B-Instruct --data data/sft --out runs/lora-qwen1.5b
!zip -qr /kaggle/working/lora.zip runs/lora-qwen1.5b
```

Watch `eval_loss`: if it starts to rise while the train loss keeps falling, the model is
overfitting. Train for 1 epoch instead.

---

## Notebook A again — baseline vs. student

Put `data/gold.jsonl` and `runs/lora-qwen1.5b/` back into the repo folder.

```python
# baseline: the same 1.5B model with no fine-tuning, with the few-shot prompt
server = subprocess.Popen("bash scripts/serve_vllm.sh base > vllm.log 2>&1", shell=True)
# ... wait for "ready" as above ...
!python -m jobx.harness --input data/gold_candidates.jsonl --output runs/preds/base-1.5b.jsonl --model Qwen/Qwen2.5-1.5B-Instruct
server.kill()

# student: base + LoRA, no few-shot (that is how it was trained)
server = subprocess.Popen("bash scripts/serve_vllm.sh student > vllm.log 2>&1", shell=True)
# ... wait ...
!python -m jobx.harness --input data/gold_candidates.jsonl --output runs/preds/student-1.5b.jsonl --model jobx-lora --no-few-shot
```

```python
!python -m jobx.evals score --gold data/gold.jsonl --pred runs/preds/base-1.5b.jsonl --name base-1.5b --report reports/results.md
!python -m jobx.evals score --gold data/gold.jsonl --pred runs/preds/student-1.5b.jsonl --name student-1.5b-lora --report reports/results.md
!python -m jobx.evals compare --gold data/gold.jsonl --a runs/preds/base-1.5b.jsonl --b runs/preds/student-1.5b.jsonl
```

Commit `reports/results.md` and put the headline numbers into the README.

## If vLLM does not start on the T4

Read the tail of `vllm.log`. A common fix is a lower `--gpu-memory-utilization`, or
`--max-model-len 3072`. If the installed vLLM version does not support the T4 at all, use
llama.cpp's `llama-server` with a GGUF model. It also serves an OpenAI-compatible API, so the
harness works unchanged: only `--base-url` and `--model` change.
