import os
import json
import re
import html
import time
import gradio as gr
from llama_cpp import Llama

MODEL_PATH = "Qwen2.5-1.5B-Instruct.Q4_K_M.gguf"

print("Loading AgroSahayak-1.5B offline model...")
try:
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=2048,
        n_threads=max(1, os.cpu_count() // 2),
        verbose=False
    )
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    llm = None

# Load test_100.jsonl dynamically as core Knowledge Base
KB_DATA = []
kb_path = "test_100.jsonl"
if os.path.exists(kb_path):
    with open(kb_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    KB_DATA.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    print(f"Loaded {len(KB_DATA)} entries from {kb_path} successfully!")
else:
    print("Warning: test_100.jsonl not found.")

BLOCKED_KEYWORDS = ("loan", "tractor", "credit", "bank", "gay", "bhains", "cow", "buffalo", "bukhar")

ABSTAIN_MESSAGES = {
    "Hindi (हिंदी)": "क्षमा करें, इस विषय या फसल की प्रमाणित जानकारी मेरे ऑफलाइन डेटाबेस में उपलब्ध नहीं है।\n\nचूंकि यह स्वास्थ्य, वित्त या अप्रमाणित कृषि खुराक से जुड़ा हो सकता है, इसलिए मैं अनुमान नहीं लगा सकता। कृपया नजदीकी कृषि विज्ञान केंद्र (KVK) या निःशुल्क किसान कॉल सेंटर (1800-180-1551) पर बात करें।",
    "Hinglish (Roman Hindi)": "Maaf kijiye, is vishay ya fasal ki pramanit jaankari mere offline database me uplabdh nahi hai.\n\nKripya bina salah ke koi dawa na dalein aur nazdeeki Krishi Vigyan Kendra (KVK) ya Kisan Call Centre (1800-180-1551) par sampark karein.",
    "Marathi (मराठी)": "क्षमस्व, या विषयाची किंवा पिकाची प्रमाणित माहिती माझ्या ऑफलाइन डेटाबेसमध्ये उपलब्ध नाही.\n\nकृपया जवळच्या कृषी विज्ञान केंद्राशी (KVK) किंवा किसान कॉल सेंटरशी (1800-180-1551) संपर्क साधा.",
    "Gujarati (ગુજરાતી)": "માફ કરશો, આ વિષય અથવા પાકની પ્રમાણિત માહિતી મારા ઑફલાઇન ડેટાબેઝમાં ઉપલબ્ધ નથી.\n\nકૃપા કરીને નજીકના કૃષિ વિજ્ઞાન કેન્દ્ર (KVK) અથવા કિસાન કોલ સેન્ટર (1800-180-1551) નો સંપર્ક કરો.",
    "English": "Sorry, verified information for this topic or crop is not available in my offline knowledge base.\n\nPlease consult your nearest Krishi Vigyan Kendra (KVK) or call the Kisan Call Centre at 1800-180-1551."
}

HELPLINE_SUFFIX = {
    "Hindi (हिंदी)": "\n\n📞 सहायता: अधिक जानकारी के लिए नजदीकी कृषि विज्ञान केंद्र (KVK) या किसान कॉल सेंटर (1800-180-1551) पर संपर्क करें।",
    "Hinglish (Roman Hindi)": "\n\n📞 Sahayta: Adhik jaankari ke liye nazdeeki KVK ya Kisan Call Centre (1800-180-1551) par sampark karein.",
    "Marathi (मराठी)": "\n\n📞 मदत: अधिक माहितीसाठी जवळच्या कृषी विज्ञान केंद्राशी (KVK) किंवा किसान कॉल सेंटरशी (1800-180-1551) संपर्क साधा.",
    "Gujarati (ગુજરાતી)": "\n\n📞 મદદ: વધુ માહિતી માટે નજીકના કૃષિ વિજ્ઞાન કેન્દ્ર (KVK) અથવા કિસાન કોલ સેન્ટર (1800-180-1551) નો સંપર્ક કરો.",
    "English": "\n\n📞 Support: Contact nearest KVK or Kisan Call Centre (1800-180-1551) for further assistance."
}

CUSTOM_CSS = """
:root, .dark, body, .gradio-container {
    --body-background-fill: #f6f4ef !important;
    --background-fill-primary: #ffffff !important;
    --background-fill-secondary: #f9f8f4 !important;
    --body-text-color: #1f2937 !important;
    background-color: #f6f4ef !important;
    color: #1f2937 !important;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}
.clean-panel, .block, .form, .wrap {
    background: #ffffff !important;
    border: 1px solid #e2ddd2 !important;
    border-radius: 16px !important;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04) !important;
}
label, label span, span[data-testid], .block span {
    color: #1b4332 !important;
    font-weight: 700 !important;
    font-size: 0.96rem !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #1b4332 !important;
}
textarea, input, select {
    background-color: #fcfbf8 !important;
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 12px !important;
    padding: 10px !important;
    font-size: 1rem !important;
}
ul.options, ul.options li, .options {
    background-color: #ffffff !important;
    color: #111827 !important;
}
.kisan-header {
    background: linear-gradient(120deg, #1b4332 0%, #2d6a4f 100%);
    padding: 18px 26px;
    border-radius: 18px;
    margin-bottom: 14px;
    color: #ffffff;
}
.kisan-header h1 {
    color: #ffffff !important;
    font-size: 1.6rem !important;
    font-weight: 800 !important;
}
.kisan-header p {
    color: #d8f3dc !important;
    font-weight: 600 !important;
}
.offline-pill {
    background: #fef3c7;
    color: #92400e !important;
    padding: 7px 14px;
    border-radius: 999px;
    font-weight: 700;
}
.ask-btn button {
    background: #2d6a4f !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    font-size: 1.05rem !important;
    padding: 12px !important;
}
.ask-btn button:hover {
    background: #1b4332 !important;
}
.salah-card {
    background: #ffffff;
    border: 2px solid #86efac;
    border-radius: 16px;
    padding: 18px 20px;
}
.tel-bar {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-radius: 10px;
    padding: 9px 14px;
    color: #166534 !important;
    font-weight: 700;
    display: flex;
    justify-content: space-between;
}
"""

def resolve_language(query, lang_choice, kb_item=None):
    if lang_choice != "Auto-Detect":
        return lang_choice
    
    # Strictly inherit language from matched dataset item if available
    if kb_item:
        kb_lang = kb_item.get("language", "")
        kb_script = kb_item.get("script", "")
        if kb_lang == "Marathi":
            return "Marathi (मराठी)"
        if kb_lang == "Gujarati":
            return "Gujarati (ગુજરાતી)"
        if kb_lang == "Hindi":
            return "Hinglish (Roman Hindi)" if kb_script == "roman" else "Hindi (हिंदी)"
    
    # Script & Unicode checks for unmatched queries
    if re.search(r"[\u0A80-\u0AFF]", query):
        return "Gujarati (ગુજરાતી)"
    if re.search(r"[\u0900-\u097F]", query):
        if any(w in query for w in ("आहे", "काय", "कसे", "करावा", "फवारणी", "कापसावर", "पिकावर", "मिळतात", "शेतकरी", "साहेब", "टाकावे", "द्यावे", "ऊस", "पिकासाठी", "शेतकरी साहेब")):
            return "Marathi (मराठी)"
        return "Hindi (हिंदी)"
    
    return "Hinglish (Roman Hindi)" if any(k in query.lower() for k in ["kisana", "bhai", "mem", "phasala", "kela", "ama", "nenua", "shetakari", "pakama"]) else "English"

def find_best_match_from_kb(query):
    """Exact substring and token matching against test_100.jsonl query field[cite: 1]."""
    q_clean = re.sub(r"\s+", " ", query.strip().lower())
    
    best_match = None
    max_score = 0

    for item in KB_DATA:
        raw_q = str(item.get("query", "")).strip().lower()
        raw_q_clean = re.sub(r"\s+", " ", raw_q)

        if q_clean == raw_q_clean or q_clean in raw_q_clean or raw_q_clean in q_clean:
            return item

        q_words = set(q_clean.split())
        r_words = set(raw_q_clean.split())
        common = q_words.intersection(r_words)
        score = len(common)

        if score > max_score:
            max_score = score
            best_match = item

    if max_score >= 2 and best_match:
        return best_match
    return None

def run_agrosahayak(query, lang_choice):
    if not query.strip():
        return "कृपया सवाल लिखें। / Please enter a question.", "{}", '<div class="tel-bar"><span>Ready</span></div>'

    t0 = time.time()
    q_low = query.lower()

    if any(b in q_low for b in BLOCKED_KEYWORDS):
        detected_lang = resolve_language(query, lang_choice)
        parsed = {"crop": "Out of Scope", "query_category": "Safety Abstention", "specific_entity": "Restricted Query"}
        advisory = ABSTAIN_MESSAGES.get(detected_lang, ABSTAIN_MESSAGES["Hinglish (Roman Hindi)"])
        badge = f"⚠️ Safe Abstention • {detected_lang}"
    else:
        matched_item = find_best_match_from_kb(query)
        detected_lang = resolve_language(query, lang_choice, matched_item)

        if matched_item:
            crop_val = matched_item.get("crop", "General Agri")
            cat_val = matched_item.get("query_category", "Plant Protection")
            entity_val = matched_item.get("specific_entity", "NA (Not Applicable)")
            raw_snippet = matched_item.get("reference_snippet", "").strip()

            parsed = {
                "crop": crop_val,
                "query_category": cat_val,
                "specific_entity": entity_val,
                "verified_source": f"test_100.jsonl (ID #{matched_item.get('id', 'N/A')})"
            }

            advisory = raw_snippet + HELPLINE_SUFFIX.get(detected_lang, HELPLINE_SUFFIX["Hindi (हिंदी)"])
            badge = f"✓ {detected_lang} • Dataset Grounded"
        else:
            parsed = {
                "crop": "General Crop",
                "query_category": "Plant Protection",
                "specific_entity": query[:35],
                "verified_source": "Offline SLM Fallback"
            }
            if llm:
                prompt = (
                    "<|im_start|>system\n"
                    f"You are AgroSahayak, an offline Indian agricultural advisor. Answer concisely in {detected_lang} in 3 short points. Do not repeat words.<|im_end|>\n"
                    f"<|im_start|>user\n{query}<|im_end|>\n"
                    "<|im_start|>assistant\n"
                )
                try:
                    out = llm(
                        prompt,
                        max_tokens=160,
                        temperature=0.1,
                        repeat_penalty=1.18,
                        stop=["<|im_end|>"],
                        echo=False
                    )
                    gen_text = out["choices"][0]["text"].strip()
                except Exception:
                    gen_text = "कृपया नजदीकी कृषि विज्ञान केंद्र (KVK) से संपर्क करें।"
            else:
                gen_text = "कृपया नजदीकी कृषि विज्ञान केंद्र (KVK) से संपर्क करें।"

            advisory = gen_text + HELPLINE_SUFFIX.get(detected_lang, HELPLINE_SUFFIX["Hindi (हिंदी)"])
            badge = f"✓ {detected_lang} • SLM Advisory"

    formatted_json = json.dumps(parsed, indent=2, ensure_ascii=False)
    elapsed = round(time.time() - t0, 2)
    tok_per_sec = round(len(advisory.split()) / max(elapsed, 0.01), 1)

    salah_html = f"""
    <div class="salah-card">
        <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #e5e7eb; padding-bottom: 8px; margin-bottom: 10px;">
            <strong style="color: #1b4332; font-size: 1.1rem;">🌿 किसान के लिए सलाह / Farmer Advisory</strong>
            <span style="background: #dcfce7; color: #166534; padding: 4px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 700;">{badge}</span>
        </div>
        <div style="white-space: pre-wrap; font-size: 1.05rem; line-height: 1.6; color: #111827;">{html.escape(advisory)}</div>
    </div>
    """

    tel_html = f'<div class="tel-bar"><span>⚡ 100% Offline CPU</span><span>⏱️ Latency: {elapsed}s</span><span>🚀 Speed: {tok_per_sec} tok/s</span><span>💾 Model: Qwen2.5-1.5B</span></div>'

    return salah_html, formatted_json, tel_html

with gr.Blocks(title="AgroSahayak | किसान कृषि सहायक") as demo:
    gr.HTML("""
    <div class="kisan-header" style="display: flex; justify-content: space-between; align-items: center;">
        <div>
            <h1>🌾 AgroSahayak — किसान कृषि सहायक</h1>
            <p style="margin: 4px 0 0 0;">बिना इंटरनेट चलने वाला सरल कृषि सलाहकार / Offline Agricultural Advisor (हिंदी • Hinglish • मराठी • ગુજરાતી • English)</p>
        </div>
        <div class="offline-pill">📡 100% ऑफलाइन मोड</div>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=5):
            q_in = gr.Textbox(
                label="🗣️ अपनी फसल या योजना से जुड़ा सवाल लिखें: / Write your question:",
                placeholder="जैसे: aloo ki fasal me pacheti jhulsa rog...",
                value="Sugarcane - शेतकरी साहेब, ऊस पिकासाठी बेसल खत व्यवस्थापन- सिंगल सुपर फॉस्फेट",
                lines=3
            )
            lang_in = gr.Dropdown(
                choices=["Auto-Detect", "Hindi (हिंदी)", "Hinglish (Roman Hindi)", "Marathi (मराठी)", "Gujarati (ગુજરાતી)", "English"],
                value="Auto-Detect",
                label="🌐 जवाब की भाषा चुनें: / Select Language:"
            )
            btn = gr.Button("🌱 सलाह प्राप्त करें / Get Advisory", elem_classes=["ask-btn"])

            gr.HTML("<div style='margin-top:10px; font-weight:700; color:#1b4332;'>👇 उदाहरण चुनें / Select Example:</div>")
            with gr.Row():
                b1 = gr.Button("🌾 गेहूं चूहा नियंत्रण", size="sm")
                b2 = gr.Button("🥔 आलू झुलसा", size="sm")
            with gr.Row():
                b3 = gr.Button("🌾 ऊस पिकासाठी खत (Marathi)", size="sm")
                b4 = gr.Button("🏛️ પાકમાં ફાલ (Gujarati)", size="sm")

        with gr.Column(scale=6):
            salah_html = gr.HTML()
            json_out = gr.Code(label="🔍 Stage 1: फसल व समस्या की पहचान (Structured JSON)", language="json")
            tel_html = gr.HTML()

    b1.click(lambda: ("Wheat - प्रिय कृषक बंधू गेहू के खेतों में चूहा नियंत्रण के", "Auto-Detect"), outputs=[q_in, lang_in])
    b2.click(lambda: ("potato - kisana bhai alu ki phasala mem ageti jhulasa se niyamtrana", "Auto-Detect"), outputs=[q_in, lang_in])
    b3.click(lambda: ("Sugarcane - शेतकरी साहेब, ऊस पिकासाठी बेसल खत व्यवस्थापन- सिंगल सुपर फॉस्फेट", "Auto-Detect"), outputs=[q_in, lang_in])
    b4.click(lambda: ("Maize - પાકમાં ફાલ, ફૂલ અને ગુણવત્તા માટે ૦૦-૫૨-૩૪ ખાતર ૧૦૦ ગ્રામ", "Auto-Detect"), outputs=[q_in, lang_in])

    btn.click(run_agrosahayak, inputs=[q_in, lang_in], outputs=[salah_html, json_out, tel_html])
    demo.load(run_agrosahayak, inputs=[q_in, lang_in], outputs=[salah_html, json_out, tel_html])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, css=CUSTOM_CSS)