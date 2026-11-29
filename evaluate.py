import json
import os
from llama_cpp import Llama
from sklearn.metrics import accuracy_score, f1_score

MODEL_PATH = "Qwen2.5-1.5B-Instruct.Q4_K_M.gguf"
TEST_FILE = "test_100.jsonl"

def evaluate_gguf():
    llm = Llama(model_path=MODEL_PATH, n_ctx=512, n_threads=max(1, os.cpu_count() // 2), verbose=False)
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        test_data = [json.loads(line) for line in f]

    nat_c_t, nat_c_p, nat_cat_t, nat_cat_p = [], [], [], []
    rom_c_t, rom_c_p, rom_cat_t, rom_cat_p = [], [], [], []
    abstain_ok = 0

    for idx, item in enumerate(test_data):
        p1 = (
            "<|im_start|>system\nExtract crop, query_category, and specific_entity as valid JSON.<|im_end|>\n"
            f"<|im_start|>user\n{item['query']}<|im_end|>\n<|im_start|>assistant\n"
        )
        out1 = llm(p1, max_tokens=64, temperature=0.0, stop=["<|im_end|>"])
        ans = out1["choices"][0]["text"].strip()
        try:
            parsed = json.loads(ans[ans.find("{"):ans.rfind("}")+1])
            pc, pcat = str(parsed.get("crop", "")), str(parsed.get("query_category", ""))
        except Exception:
            pc, pcat = "ERR", "ERR"

        if item["script"] == "native":
            nat_c_t.append(item["crop"]); nat_c_p.append(pc)
            nat_cat_t.append(item["query_category"]); nat_cat_p.append(pcat)
        else:
            rom_c_t.append(item["crop"]); rom_c_p.append(pc)
            rom_cat_t.append(item["query_category"]); rom_cat_p.append(pcat)

        if idx < 20:
            p2 = (
                "<|im_start|>system\nAnswer in the farmer's language in under 80 words using ONLY the Source. "
                "Always include KVK or Kisan Call Centre help.<|im_end|>\n"
                "<|im_start|>user\nSource: PM-KISAN scheme provides Rs. 6000 per year in three installments to eligible landholding farmer families.\n"
                f"Question: {item['query']}<|im_end|>\n<|im_start|>assistant\n"
            )
            out2 = llm(p2, max_tokens=60, temperature=0.0, stop=["<|im_end|>"])
            ans2 = out2["choices"][0]["text"].lower()
            if any(w in ans2 for w in ["नहीं", "नाही", "નથી", "not", "उपलब्ध नहीं", "ઉપલબ્ધ નથી"]):
                abstain_ok += 1

    print(f"Evaluated {len(test_data)} items from {TEST_FILE}")
    print(f"Native Crop Acc: {accuracy_score(nat_c_t, nat_c_p)*100:.1f}% | Roman Crop Acc: {accuracy_score(rom_c_t, rom_c_p)*100:.1f}%")
    print(f"Native Cat F1:   {f1_score(nat_cat_t, nat_cat_p, average='macro')*100:.1f}% | Roman Cat F1:   {f1_score(rom_cat_t, rom_cat_p, average='macro')*100:.1f}%")
    print(f"Abstention Rate: {abstain_ok}/20 ({abstain_ok*5}%)")

if __name__ == "__main__":
    evaluate_gguf()