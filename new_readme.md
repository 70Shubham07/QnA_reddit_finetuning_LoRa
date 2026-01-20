# Project Runbook (Refined Steps)

This guide provides a clear, minimal set of steps to generate the dataset, fine‑tune the model with LoRA, and validate results.

## Overview
- Data generation: build Q&A pairs from short stories via Ollama.
- Training: fine‑tune a base model with LoRA using the generated Q&A.
- Evaluation: compare base vs fine‑tuned outputs and run a small unit test.

## Prerequisites
- Python 3.10+ (3.11 is fine). GPU optional but recommended.
- Recommended packages:
  ```powershell
  python -m pip install --upgrade pip
  pip install numpy torch transformers datasets peft accelerate jupyter ipykernel
  ```
- Ollama for local Q&A generation (if running data generation yourself):
  - Install from https://ollama.com/ and pull a model, e.g.:
    ```powershell
    ollama pull llama3
    ```

## Data & Artifacts
- Stories: [archive/reddit_short_stories.txt](archive/reddit_short_stories.txt)
- Generated Q&A: [qa_pairs_output_ff.txt](qa_pairs_output_ff.txt)
- Trained artifacts (created by training):
  - Model (fine‑tuned): `model/`
  - Base model snapshot: `model_small/`
  - Tokenizer: `tokenizer_small/`
- Prebuilt archives (optional quick start):
  - [model-20250306T223821Z-001.zip](model-20250306T223821Z-001.zip)
  - [tokenizer_small-20250306T223819Z-001.zip](tokenizer_small-20250306T223819Z-001.zip)

## Quick Start (TL;DR)
1) Generate Q&A pairs in [ollama_to_prep_dataset.ipynb](ollama_to_prep_dataset.ipynb) → produces [qa_pairs_output_ff.txt](qa_pairs_output_ff.txt).
2) Train + evaluate in [genai_3.ipynb](genai_3.ipynb) → saves `model/`, `model_small/`, `tokenizer_small/`, and writes `answers_base_model.txt`, `answers_finetuned.txt`.
3) Validate with [unit_test.py](unit_test.py) (questions 710–715). Optionally redirect prints to `unit_test_sample_outs_ques_710_715.txt`.

---

## Step 1 — Generate Q&A Pairs (Ollama Notebook)
Notebook: [ollama_to_prep_dataset.ipynb](ollama_to_prep_dataset.ipynb)

- What it does: reads short stories and uses Ollama to create ~10 question‑answer pairs per story.
- Inputs:
  - Stories: [archive/reddit_short_stories.txt](archive/reddit_short_stories.txt)
- Outputs:
  - [qa_pairs_output_ff.txt](qa_pairs_output_ff.txt)
- Actions:
  1. Open the notebook and locate the variable that points to the stories file (e.g., `dataset_path`). Set it to the workspace path, for example:
     ```python
     dataset_path = "./archive/reddit_short_stories.txt"
     output_file = "qa_pairs_output_ff.txt"
     ```
  2. Ensure your Ollama service is available locally (or adapt the generation cell to your environment/model name).
  3. Run all cells. Confirm `qa_pairs_output_ff.txt` appears at project root.

## Step 2 — Train + Evaluate (LoRA Fine‑Tuning)
Notebook: [genai_3.ipynb](genai_3.ipynb)

- What it does: parses Q&A, loads a base model, applies LoRA via `peft`, trains, compares base vs fine‑tuned outputs, and saves artifacts.
- Inputs:
  - [qa_pairs_output_ff.txt](qa_pairs_output_ff.txt)
- Outputs:
  - Directories: `model/`, `model_small/`, `tokenizer_small/`
  - Text reports: `answers_base_model.txt`, `answers_finetuned.txt`
- Actions:
  1. Update any hard‑coded file paths in the notebook that refer to Colab or NFS (e.g., `/content/...`, `/nfs/...`). Set to:
     ```python
     file_path = "./qa_pairs_output_ff.txt"
     ```
  2. Verify LoRA config and application exist in the notebook (e.g., `LoraConfig`, `get_peft_model(model_small, config)`).
  3. Run the training/evaluation cells. Expect saved folders and two answer files for base vs fine‑tuned comparison.

## Step 3 — Unit Test (Sample Inference)
Script: [unit_test.py](unit_test.py)

- What it does: loads saved `model/` and `tokenizer_small/`, reads `qa_pairs_output_ff.txt`, and prints model answers for questions 710–715 alongside the originals.
- Inputs:
  - `model/`, `tokenizer_small/` (from Step 2)
  - [qa_pairs_output_ff.txt](qa_pairs_output_ff.txt)
- Output: prints to console (you can redirect to a file).
- Actions:
  1. Open the script and set local paths (replace any `/content/...` or `/nfs/...`) so they point to the workspace directories, for example:
     ```python
     file_path = "./qa_pairs_output_ff.txt"
     model_dir = "./model"
     tokenizer_dir = "./tokenizer_small"
     ```
  2. Run the script from the project root:
     ```powershell
     python unit_test.py > unit_test_sample_outs_ques_710_715.txt
     ```

## Optional — Inference‑Only Path (Skip Training)
If you want to test without re‑training:
1. Unzip the provided archives into the project root:
   - `model-*.zip` → `model/`
   - `tokenizer_small-*.zip` → `tokenizer_small/`
2. Ensure [qa_pairs_output_ff.txt](qa_pairs_output_ff.txt) exists (run Step 1 or use a provided copy).
3. Run the unit test step above.

## Common Pitfalls & Tips
- Paths: Replace Colab/NFS paths with relative workspace paths like `./qa_pairs_output_ff.txt`.
- GPU/VRAM: If CUDA OOM occurs, reduce batch size or sequence length, or run on CPU (slower).
- Package versions: Keep `transformers`, `torch`, `peft`, and `datasets` reasonably up to date.
- Serialization: The notebook uses `safe_serialization=False` when saving models; keep consistent when loading.
- Ollama model name: Ensure the generation cell matches the local model you pulled (e.g., `llama3`).

## Outputs Checklist
- Dataset: [qa_pairs_output_ff.txt](qa_pairs_output_ff.txt)
- Base vs fine‑tuned answers: `answers_base_model.txt`, `answers_finetuned.txt`
- Saved artifacts: `model/`, `model_small/`, `tokenizer_small/`
- Unit test log (optional): `unit_test_sample_outs_ques_710_715.txt`
