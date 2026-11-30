# DASE7506 Mini-Project 3: Execution-Guided Neuro-Symbolic SQLite Repair Agent

An execution-guided neuro-symbolic SQLite repair agent operating strictly within the 8-tool-call perceive–plan–act budget (`schema`, `check`, `execute`, `repair_hint`, `submit`). The controller integrates deterministic SQLGlot AST candidate generation, a 128-feature linear ranker, targeted pre-T5 value grounding (`execute`), paired dual-schema synthesis via offline `tscholak/2jrayxos` (T5-large + PICARD lineage, zero LoRA/PEFT), and execution-grounded compositional, projection, and predicate refinement stages verified against three grading database instances per task.

## 1. Benchmark Results

| Split                             | Tasks | Correct (3-Instance) | Accuracy | Mean Tool Calls | Prediction SHA-256                                                 |
| --------------------------------- | -----:| --------------------:| --------:| ---------------:| ------------------------------------------------------------------ |
| Official Test (4-CPU)             | 240   | 212                  | 88.33%   | 5.47 (max 8)    | `a25b119ef9d521a559ff180254f60774478f97a6dc80b372c1342ea1de700820` |
| Official Validation (4-CPU)       | 120   | 118                  | 98.33%   | 5.23 (max 8)    | `ac2e2da91be8336ecb20187d7300f60d2a51ba1675b9b024937a67c916a63043` |
| Training Split (GPU Verification) | 480   | 475                  | 98.96%   | 5.22 (max 8)    | `07ca4ed014261643acbce563f712110b5e3921e05b6d41d023fa1205e4166eea` |

**Key Parameters & Runtime (Official Test, 4-CPU `bfloat16`)**:

- **Subset Breakdown**: Empty (`row_count=0`) **38 / 49 (77.55%)**, Non-Empty (`row_count>0`) **174 / 191 (91.10%)**; **212 / 237 (89.45%)** excluding 3 dataset/sandbox `CURRENT_TIMESTAMP` errors (2 Train tasks also hit persistent `flight_4` DB-open errors, giving `477 / 480` Train SQL accuracy).
- **Model**: `tscholak/2jrayxos` (revision `a79dc1cdb45dc418d04529fbe5c5a49b80c9158f`, `783,096,832` params, Apache-2.0, **no LoRA/PEFT adapter**).
- **4-CPU Runtime & Memory**: Predict `1017.81 s` (`17.0 min`, limit `<= 7,200 s`), Peak RSS `4.00 GiB` (limit `<= 16 GiB`).
- **Budget Compliance**: Max `8` tool calls/task, `732` total completions (`max 6/task`), `max_new_tokens = 256 <= 2,048`, `--workers 1`.

## 2. Repository Structure

```text
.
├── README.md                  # Documentation and offline reproduction guide
├── report.pdf                 # Technical report
├── NOTICE                     # CC BY-SA 4.0 and third-party attribution
├── requirements.txt           # Core CPU dependencies
├── requirements-model.txt     # Offline T5-large model dependencies (no PEFT/LoRA)
├── freeze.json                # SHA-256 manifest for frozen runtime assets (68 files)
├── submission/                # Agent controller, AST candidate pools, rankers, and overlays
├── outputs/                   # Official test and validation predictions and score JSONs
├── runtime_audit/             # 4-CPU runtime metrics, sanitized LLM audits, compliance checks
└── experiments/               # Baseline ablations + E1/E2/Stage-3 tscholak/2jrayxos benchmarks
```

## 3. Model & Runtime Specification

- **Base Model**: `tscholak/2jrayxos` at immutable revision `a79dc1cdb45dc418d04529fbe5c5a49b80c9158f` (`783,096,832` parameters; Apache-2.0; Spider + CoSQL fine-tuned T5-large). Base weights are not redistributed and must be provisioned locally before offline evaluation.
- **LoRA Adapter**: **None** (PEFT/LoRA removed; leave the Adapter submission field blank).
- **Offline Loading & Resource Bounds**: Loaded once per process via `AutoTokenizer.from_pretrained(..., local_files_only=True, trust_remote_code=False, use_fast=True)` (`T5TokenizerFast`) and `AutoModelForSeq2SeqLM.from_pretrained(..., local_files_only=True, trust_remote_code=False, use_safetensors=True)`. Inference runs with `--workers 1`, paired `3 + 3` dual-schema beams capped at **6 completions per task** (`max_new_tokens = 256 <= 2,048`), in `bfloat16` on 4 CPUs.

## 4. Environment Setup

Evaluation assumes an unmodified copy of the official course starter directory (`mp3_sql/` and `data/` present alongside `submission/`).

```powershell
# 1. Create and activate the Conda environment (Python 3.12)
conda create -n 7506_mp3 python=3.12 -y
conda activate 7506_mp3

# 2. Install pinned CPU and model dependencies
python -m pip install -r requirements.txt -r requirements-model.txt

# 3. Verify benchmark data integrity
python -m mp3_sql.check_data

# 4. Provision the declared base model revision locally before running offline
python -c "from huggingface_hub import snapshot_download; snapshot_download('tscholak/2jrayxos', revision='a79dc1cdb45dc418d04529fbe5c5a49b80c9158f', local_dir='models/tscholak-2jrayxos-a79dc1cd', allow_patterns=['*.json', '*.safetensors', 'tokenizer*'])"
```

## 5. Offline Evaluation & Reproduction

### Windows 11 (PowerShell, 4-CPU `bfloat16`)

```powershell
conda activate 7506_mp3

$ROOT = (Get-Location).Path
$env:PYTHONPATH = "$ROOT\submission"
$env:PYTHONHASHSEED = "2"
$env:PYTHONUTF8 = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:MP3_BASE_MODEL = "$ROOT\models\tscholak-2jrayxos-a79dc1cd"
$env:MP3_DEVICE = "cpu"
$env:MP3_CPU_DTYPE = "bfloat16"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:TOKENIZERS_OFFLINE = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
New-Item -ItemType Directory -Force -Path reproduced | Out-Null
$env:MP3_AUDIT_LOG = "$ROOT\reproduced\audit.jsonl"

# Official Test split prediction (--workers 1) and 3-instance scoring (--workers 4)
python -B -m mp3_sql.predict `
  --split test `
  --method submission/submission.py `
  --checkpoint submission/config.json `
  --workers 1 `
  --output reproduced/test.json

python -B -m mp3_sql.score `
  --split test `
  --predictions reproduced/test.json `
  --workers 4 `
  --output reproduced/test-score.json

# Official Validation split prediction and 3-instance scoring
python -B -m mp3_sql.predict `
  --split validation `
  --method submission/submission.py `
  --checkpoint submission/config.json `
  --workers 1 `
  --output reproduced/validation.json

python -B -m mp3_sql.score `
  --split validation `
  --predictions reproduced/validation.json `
  --workers 4 `
  --output reproduced/validation-score.json
```

### Linux (Bash, Optional `taskset` 4-CPU)

```bash
ROOT_DIR="$(pwd)"
export PYTHONPATH="$ROOT_DIR/submission"
export PYTHONHASHSEED=2 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export MP3_BASE_MODEL="$ROOT_DIR/models/tscholak-2jrayxos-a79dc1cd"
export MP3_DEVICE=cpu MP3_CPU_DTYPE=bfloat16
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p reproduced
export MP3_AUDIT_LOG="$ROOT_DIR/reproduced/audit.jsonl"

taskset -c 0,2,4,6 python -B -m mp3_sql.predict \
  --split test \
  --method submission/submission.py \
  --checkpoint submission/config.json \
  --workers 1 \
  --output reproduced/test.json

taskset -c 0,2,4,6 python -B -m mp3_sql.score \
  --split test \
  --predictions reproduced/test.json \
  --workers 4 \
  --output reproduced/test-score.json

taskset -c 0,2,4,6 python -B -m mp3_sql.predict \
  --split validation \
  --method submission/submission.py \
  --checkpoint submission/config.json \
  --workers 1 \
  --output reproduced/validation.json

taskset -c 0,2,4,6 python -B -m mp3_sql.score \
  --split validation \
  --predictions reproduced/validation.json \
  --workers 4 \
  --output reproduced/validation-score.json
```

## 6. Version Progression

| Release                         | Single Live Model / Adapter                               | Test (240)       | Test Empty (49) | Test Non-Empty (191) | Val (120)        | 4-CPU Wall Time |
| ------------------------------- | --------------------------------------------------------- | ----------------:| ---------------:| --------------------:| ----------------:| ---------------:|
| `v1.0.0` (`final_release`)      | `Qwen/Qwen3-0.6B` + LoRA (606M)                           | 200 (83.33%)     | 29 / 49         | 171 / 191            | 118 (98.33%)     | 1,668.96 s      |
| `v1.5` (Stage 2 `official_cpu`) | `tscholak/2jrayxos` (783M, no LoRA)                       | 211 (87.92%)     | 37 / 49         | 174 / 191            | 118 (98.33%)     | 678.06 s        |
| **`v2.0.0` (Current Release)**  | **`tscholak/2jrayxos` + Pre-T5 Grounding & Paired Guard** | **212 (88.33%)** | **38 / 49**     | **174 / 191**        | **118 (98.33%)** | **1017.81 s**   |

## 7. Attribution & License

Spider-derived benchmark data and course framework modifications are distributed under **CC BY-SA 4.0** (see [NOTICE](NOTICE)). The `tscholak/2jrayxos` model follows the PICARD / T5-large Apache-2.0 lineage (Scholak et al., EMNLP 2021). Execution and SQL AST analysis rely on SQLite and SQLGlot.
