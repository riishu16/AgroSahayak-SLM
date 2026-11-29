# Model Card: AgroSahayak-1.5B (`Q4_K_M` GGUF)

## 1. Model Details
- **Model Name:** AgroSahayak-1.5B
- **Base Architecture:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters, Apache License 2.0)
- **Fine-Tuning Method:** QLoRA (4-bit `nf4` base weights, rank $r=16$, $\alpha=16$, dropout $0.0$; 18,464,768 trainable parameters = 1.18% of network)
- **Training Data:** 7,860 multi-task instruction pairs curated from Kisan Call Centre (KCC) logs (`data.gov.in`, GODL-India license), ICAR Package-of-Practices (PoP), and PM-KISAN FAQs
- **Quantised Deployment Format:** 4-bit `Q4_K_M` GGUF (`0.92 GB` disk footprint; `1.61 GB` peak CPU RAM; `12.7 tokens/sec` on laptop CPU)
- **Supported Languages & Scripts:** Hindi (Devanagari & Hinglish/Roman), Marathi (Devanagari & Roman), Gujarati (Gujarati & Roman), and standard agricultural English terms

## 2. Intended Use
- **Primary Users:** Krishi Vigyan Kendra (KVK) field workers, rural agri-extension officers, and village input advisors operating in low-connectivity or zero-internet zones.
- **Core Capabilities:**
  1. **Structured Intent & Entity Extraction:** Converts noisy vernacular/Romanized farmer queries into valid JSON (`crop`, `query_category`, `specific_entity`).
  2. **Grounded Farmer Advisory:** Generates concise (`< 80 words`) responses strictly bounded by retrieved ICAR/SAU Package-of-Practices snippets, appending KVK / Kisan Call Centre (`1800-180-1551`) referral.

## 3. Out-of-Scope & Prohibited Uses
- **Medical, Veterinary & Financial Advice:** Training records involving human health, livestock/veterinary treatment, fisheries, and agricultural bank credit/loan approvals were explicitly purged during curation.
- **Banned or Restricted Pesticides:** Advisories mentioning CIBRC-banned or Class-I hazardous agrochemicals (*Endosulfan, Monocrotophos, Phorate, Methyl Parathion, Carbofuran, Methomyl, DDT, Aldicarb*) were removed via regex safety filtering.
- **Unverified / Standalone Chemical Prescriptions:** Must not be deployed without a verified local knowledge snippet; when source evidence does not answer the query, the model is trained to abstain deterministically.

## 4. Evaluation Summary (`test_100.jsonl`) & Known Limitations
- **Benchmark Performance (50 Native + 50 Romanized Queries):**
  - **Native Script Crop Accuracy:** `100.0%` (vs. `60.0%` `Qwen2.5-7B` zero-shot teacher)
  - **Roman / Hinglish Crop Accuracy:** `98.0%` (vs. `0.0%` `Qwen2.5-7B` zero-shot teacher)
  - **Category Macro-F1:** `86.2%` Native / `76.3%` Roman
  - **Out-of-Context Abstention Rate:** `100.0%` (`20/20` unanswerable probes)
- **Known Limitations & Mitigations:**
  - *Taxonomy Overlap:* Preventive seed-treatment queries occasionally blur between `Cultural Practices` and `Plant Protection`.
  - *Short Under-Specified Queries:* 2–3 word Roman queries lacking crop context may default to majority crops; field workers should specify the crop name.
  - *Temporal Currency:* Newly approved state-level pesticide dosages or seed varieties post-2025 require updating the local ICAR/SAU knowledge snippet store.