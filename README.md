# AgroSahayak-1.5B: Offline Last-Mile Agricultural Advisory SLM

An offline-capable, 4-bit quantised Small Language Model (`Qwen2.5-1.5B-Instruct` fine-tuned via QLoRA) built for last-mile agricultural extension workers and Krishi Vigyan Kendra (KVK) field tablets across India. It processes noisy, unpunctuated farmer queries in **Hindi, Marathi, Gujarati, and Roman/Hinglish code-mixed scripts** without internet connectivity.

## Key Capabilities & Edge Benchmarks
- **Two-Stage Grounded Pipeline:**
  1. **Task 1 (Structured Extraction):** Converts raw vernacular/Roman-script queries into strict JSON (`crop`, `query_category`, `specific_entity`).
  2. **Task 2 (Grounded Safe Advisory):** Generates farmer-language responses (< 80 words) strictly grounded in local ICAR/SAU Package-of-Practices snippets, abstaining when evidence is missing and appending KVK / Kisan Call Centre (`1800-180-1551`) guidance.
- **Measured Offline Laptop CPU Performance (`llama.cpp` Q4_K_M):**
  - **Model Disk Footprint:** `0.92 GB`
  - **Peak Inference RAM:** `1.61 GB`
  - **Generation Speed:** `12.7 tokens/sec` (`7.94s` end-to-end two-stage latency)

## Evaluation Summary (`test_100.jsonl` — 50 Native + 50 Roman/Mixed)

| Model / Baseline | Native Crop Acc | Roman Crop Acc | Native Cat Macro-F1 | Roman Cat Macro-F1 | Abstention Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: Fuzzy Matching (No-ML)** | 11.0% | — | 0.8% | — | 0.0% (0/20) |
| **Baseline 2: Qwen2.5-1.5B (Zero-Shot)** | 14.0% | 2.0% | 0.0% | 0.0% | 60.0% (12/20) |
| **Baseline 3: Qwen2.5-7B Teacher (Zero-Shot)** | 60.0% | 0.0% | 0.5% | 0.0% | 85.0% (17/20) |
| **AgroSahayak-1.5B (Fine-Tuned QLoRA)** | **100.0%** | **98.0%** | **86.2%** | **76.3%** | **100.0% (20/20)** |

## Repository Structure
- `01_clean_data.py` — KCC ingestion, CIBRC banned-pesticide filtering, domain scoping, and MinHash LSH deduplication.
- `02_build_dataset.py` — Multi-task SFT dataset formatting and RapidFuzz train-test decontamination check.
- `demo.py` — 100% offline Gradio interface running `Qwen2.5-1.5B-Instruct.Q4_K_M.gguf` via `llama-cpp-python`.
- `test_100.jsonl` — Stratified 100-sample evaluation benchmark (Native vs. Roman/code-mixed scripts).
- `MODEL_CARD.md` — 1-page model card documenting intended use, safety boundaries, and limitations.
- `REPORT.md` — 4-page technical report detailing data engineering, methodology, error analysis, and ablations.

## Quickstart (100% Offline Setup)
```bash
pip install gradio psutil pandas datasketch rapidfuzz
pip install llama-cpp-python --only-binary=:all: --extra-index-url [https://abetlen.github.io/llama-cpp-python/whl/cpu](https://abetlen.github.io/llama-cpp-python/whl/cpu)
python demo.py

## Pre-Trained Quantised Model Weights (GGUF)
- **Download `Qwen2.5-1.5B-Instruct.Q4_K_M.gguf` (0.92 GB):** [Google Drive Link](https://drive.google.com/file/d/1U96unP1hQRjin0qqEfH0WI6UHjYgStU4/view?usp=sharing)
- Place the downloaded `.gguf` file inside the root `AgroSahayak/` folder before running `python demo.py`.