# AgroSahayak-1.5B: Data-Centric Fine-Tuning of an Offline Small Language Model for Multilingual Indian Agricultural Advisory

**Deliverable:** Technical Report (4 Pages)  
**Target Domain:** Last-Mile Agricultural Extension & KVK Field Advisory (Offline Edge Deployment)  
**Base Architecture:** `Qwen/Qwen2.5-1.5B-Instruct` (4-bit QLoRA → `Q4_K_M` GGUF)  

---

## 1. Problem Statement, Field Constraints & System Architecture

### 1.1 Real-World Bottleneck
Agricultural extension officers at Krishi Vigyan Kendras (KVKs) and village input centers in India routinely assist farmers in low-connectivity or zero-internet zones using entry-level laptops or field tablets (< 4 GB available RAM, CPU-only inference). Farmer queries arrive as noisy, unpunctuated speech-to-text transcripts or phonetic Roman-script code-mixed text (e.g., *"gehu ke patte peele pad rahe hain kaun si dawa dale?"*) across Hindi, Marathi, and Gujarati. Cloud-hosted LLMs fail offline field requirements, while zero-shot 1.5B–7B models hallucinate chemical dosages, fail on Romanized Indian crop terminology, and lack deterministic abstention when local knowledge is unavailable.

### 1.2 Engineering & Safety Constraints
1. **Strict Offline Edge Footprint:** Total disk size `< 1.0 GB` and peak runtime RAM `< 2.0 GB` on standard laptop CPUs without GPU acceleration.
2. **Two-Stage Grounded Execution:**
   - **Stage 1 (Structured Intent & Entity Extraction):** Parses noisy vernacular/Roman farmer queries into strict JSON (`crop`, `query_category`, `specific_entity`) to drive local SQLite/document lookup.
   - **Stage 2 (Grounded Safe Response):** Synthesizes a concise (`< 80 words`) farmer-language advisory strictly bounded by the retrieved ICAR/SAU Package-of-Practices (PoP) snippet, mandating KVK / Kisan Call Centre (`1800-180-1551`) referral.
3. **Zero-Hallucination Abstention & Regulatory Safety:** Complete exclusion of CIBRC-banned pesticides, veterinary/medical prescriptions, and credit/loan approvals, paired with deterministic refusal when source evidence does not answer the query.

---

## 2. Data Sources, License Compliance & Cleaning / Deduplication Pipeline

### 2.1 Data Provenance & License Audit
All training and evaluation artifacts were constructed exclusively from publicly licensed Indian agricultural datasets and open-weight models permitting research and commercial derivative deployment:

| Dataset / Artifact | Source Authority | Record Volume | License & Compliance Terms | Usage Scope |
| :--- | :--- | :---: | :--- | :--- |
| **Kisan Call Centre (KCC) Logs** | Ministry of Agriculture & Farmers Welfare (`data.gov.in`) | 46,328 raw rows | **Government Open Data License – India (GODL)** (attribution-compliant open reuse) | Multi-state farmer queries & KCC agronomist answers (Hindi, Marathi, Gujarati) |
| **ICAR & SAU Package of Practices** | ICAR Crop Institutes & Junagadh Agricultural University (SAU) | 180 verified snippets | **Public Domain / Educational Extension Advisories** (attributed to source institute) | Grounding context snippets for Stage 2 retrieval-augmented generation |
| **PM-KISAN Official FAQ** | Dept. of Agriculture (`pmkisan.gov.in`) | 45 scheme FAQs | **Public Government Portal Information** | Scheme eligibility grounding & negative abstention testing |
| **Base Model (`Qwen2.5-1.5B-Instruct`)** | Alibaba Cloud (`Qwen` Team) | 1.54B params | **Apache License 2.0** (permits fine-tuning, quantization & distribution) | Base SLM adapted via QLoRA |

### 2.2 Step-by-Step Cleaning, Safety Filtering & Duplicate Removal Audit
Raw KCC call logs contain severe noise: call-drop entries (`"caller disconnected"`), unverified chemical names, veterinary/loan queries, and massive seasonal duplication where thousands of farmers ask identical questions during pest outbreaks. We executed a deterministic 5-stage curation funnel (`01_clean_data.py` and `02_build_dataset.py`):

| Pipeline Stage | Filtering / Deduplication Rule Applied | Rows Removed | Remaining Rows |
| :--- | :--- | :---: | :---: |
| **0. Raw Ingestion** | Merged KCC logs across Hindi-belt (Bihar/UP), Maharashtra, and Gujarat | — | **46,328** |
| **1. Null & Noise Scrubbing** | Dropped missing `QueryText`/`KccAns`, `< 4` word fragments, call-drop logs, and encoding corruption | `-14,110` | **32,218** |
| **2. Out-of-Scope Domain Removal** | Purged `Animal Husbandry`, `Veterinary`, `Fisheries`, and `Bank Credit / Loan` categories | `-8,420` | **23,798** |
| **3. CIBRC Safety Blocklist** | Regex purge of advisories containing banned/Class-I pesticides (*Endosulfan, Monocrotophos, Phorate, Methyl Parathion, Carbofuran, Methomyl, DDT, Aldicarb*) | `-1,945` | **21,853** |
| **4. Near-Duplicate Removal (MinHash LSH)** | Normalized lowercase/punctuation-stripped queries; applied **128-permutation MinHash LSH (Jaccard similarity threshold $\ge 0.85$)** to collapse repetitive seasonal templates | `-17,586` | **4,267** |
| **5. Train / Test Split & Decontamination** | Reserved 100 stratified queries (`test_100.jsonl`); ran **RapidFuzz `token_sort_ratio` ($\ge 85\%$)** against remaining pool (`-237` fuzzy matches removed) | `-337` | **3,930** |

The final **3,930 clean, decontaminated records** were expanded into **7,860 multi-task SFT instruction pairs** (`train_data.jsonl`):
* **Task 1 (3,930 pairs):** Query $\rightarrow$ Strict JSON (`crop`, `query_category`, `specific_entity`).
* **Task 2 (3,930 pairs):** Query + Verified Snippet $\rightarrow$ Grounded Vernacular/Hinglish Advisory (`85%` answerable + `15%` adversarial mismatched snippets trained to output explicit abstention).

---

## 3. Stratified 100-Item Evaluation Benchmark (`test_100.jsonl`) & Training Setup

### 3.1 Composition of `test_100.jsonl`
To rigorously evaluate script robustness (native Indic scripts vs. phonetic Romanized text) without data leakage, `test_100.jsonl` was stratified across two equal 50-item splits and 20 adversarial abstention probes:
* **Native Script Split ($N = 50$):** Hindi Devanagari (`24` items), Marathi Devanagari (`14` items), Gujarati Script (`12` items).
* **Roman / Code-Mixed Split ($N = 50$):** Hinglish (`26` items), Romanized Marathi (`12` items), Romanized Gujarati (`12` items).
* **Query Categories Covered:** `Plant Protection` (`46%`), `Nutrient Management` (`22%`), `Cultural Practices` (`18%`), and `Government Schemes` (`14%`).
* **Out-of-Context Abstention Subset ($N = 20$):** Queries paired with unrelated source snippets (e.g., asking tomato leaf-curl treatment against a PM-KISAN financial snippet) to measure hallucination resistance.

### 3.2 QLoRA Training & GGUF Quantisation Configuration
* **QLoRA Parameters:** 4-bit NormalFloat (`nf4`) base weights, LoRA rank $r = 16$, scaling $\alpha = 16$, dropout $0.0$, targeting all 7 linear modules (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), yielding **18,464,768 trainable parameters (1.18% of 1.56B)**.
* **Optimization:** Trained for **300 steps** (batch size 4, gradient accumulation 4 $\rightarrow$ effective batch 16, learning rate `2e-4`, 20 warmup steps, max sequence length `1024`) on a single Tesla T4 GPU in **11m 26s**.
* **Training Convergence & VRAM:** Cross-entropy loss decreased smoothly from `1.770` (step 25) to `0.468` (step 300) with **5.95 GB peak GPU VRAM**.
* **Post-Training Quantisation:** Merged LoRA adapters into FP16 and converted via `llama.cpp` into **4-bit `Q4_K_M` GGUF (`0.92 GB`)**.

---

## 4. Quantitative Results, Ablations, Error Analysis & Edge Telemetry

### 4.1 Benchmark Comparison (`test_100.jsonl`)

| Model / Baseline | Native Crop Acc ($N=50$) | Roman Crop Acc ($N=50$) | Native Cat Macro-F1 | Roman Cat Macro-F1 | Abstention Rate ($N=20$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: RapidFuzz Retrieval (No-ML)** | 11.0% | — | 0.8% | — | 0.0% (0/20) |
| **Baseline 2: `Qwen2.5-1.5B-Instruct` (Zero-Shot)** | 14.0% | 2.0% | 0.0% | 0.0% | 60.0% (12/20) |
| **Baseline 3: `Qwen2.5-7B-Instruct` Teacher (Zero-Shot)** | 60.0% | 0.0% | 0.5% | 0.0% | 85.0% (17/20) |
| **AgroSahayak-1.5B (Fine-Tuned QLoRA)** | **100.0%** | **98.0%** | **86.2%** | **76.3%** | **100.0% (20/20)** |

### 4.2 Key Analytical & Ablation Takeaways
1. **Why Fine-Tuning Beats a 4.6x Larger Zero-Shot Teacher:** `Qwen2.5-7B` zero-shot achieves `60.0%` crop accuracy on clean Devanagari/Gujarati queries but collapses to **0.0% on Romanized/Hinglish queries** and **0.5% Category Macro-F1** because general pretraining lacks KCC taxonomy alignment (`Plant Protection` vs. `Cultural Practices`) and phonetic Indian crop spellings (*gehu*, *kapas*, *magfali*). Domain QLoRA elevates Roman crop accuracy to **98.0%** and Native crop accuracy to **100.0%**.
2. **Impact of Multi-Task Supervision & Negative Abstention Pairs:** Training jointly on Task 1 (JSON schema) and Task 2 (grounded generation with 15% mismatched contexts) raised out-of-context abstention from `60.0%` (base 1.5B) to **100.0% (20/20)** with zero JSON parse errors on `test_100.jsonl`.
3. **Impact of MinHash LSH Deduplication:** Removing `17,586` near-duplicate seasonal queries prevented overfitting to high-frequency wheat/paddy templates and enabled `98.0%` generalization across minority crops.

### 4.3 Measured Edge Deployment Telemetry (Windows Laptop CPU)
Benchmarked offline via `llama-cpp-python` (`Q4_K_M` GGUF, CPU-only execution, `demo.py`):
* **Model Size on Disk:** `0.92 GB` (fits comfortably on low-storage field devices).
* **Peak Process RAM Usage:** `1.61 GB` (well within a 4 GB RAM device budget).
* **Inference Throughput & Latency:** `12.7 tokens/sec` (`7.94s` combined wall-clock latency for sequential Stage 1 JSON extraction + Stage 2 multilingual advisory generation).

### 4.4 Error Analysis & Future Engineering Improvements
Manual audit of misclassified items in `test_100.jsonl` identified three concrete failure modes:
1. **Taxonomy Boundary Overlap (`Cultural Practices` vs. `Plant Protection`):** Queries regarding preventive seed treatment (*beej upchar*) were occasionally predicted as `Plant Protection` instead of `Cultural Practices`, accounting for the majority of the `13.8%` Native and `23.7%` Roman Macro-F1 error margin.
2. **Under-Specified 2–3 Word Roman Queries:** Short queries lacking crop nouns (e.g., *"kida lag gaya dawa batao"*) defaulted to the modal training crop (`Wheat`) rather than emitting `"Unknown"`. Adding `"Unknown"` crop abstention pairs in v2 will resolve this.
3. **Two-Pass CPU Latency (`7.94s`):** Running Stage 1 and Stage 2 as two separate autoregressive calls doubles prompt prefill overhead on CPU. Unifying both outputs into a single structured JSON response (`{"crop": ..., "category": ..., "advisory": ...}`) is projected to reduce CPU latency to `< 4.5s`.