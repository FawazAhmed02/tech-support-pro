"""
TechSupport Pro — Flask backend wired to your existing logic (converted from app1.py)

Matches the UI endpoints:
  - GET  /api/health
  - POST /api/chat    {"message":"..."} -> {"reply": "...", "meta": {...}}

Quick start
-----------
1) pip install -U flask flask-cors python-dotenv google-generativeai
2) Create .env with:  GEMINI_API_KEY=your_key_here
3) Put this file next to your UI (index.html). Run:  python flask_app_app1.py
   Then open http://localhost:8080/

Notes
-----
- If GEMINI_API_KEY is missing, /api/health stays 200 (server online) but /api/chat returns 503
  so the UI falls back to its mock steps gracefully.
- Handles "categories" and "examples" messages without calling the model.
- Uses your enhanced classification + formatting exactly as provided.
"""
from __future__ import annotations

import os
import re
import time
import textwrap
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any

from flask import Flask, request, jsonify, send_from_directory, make_response
from flask_cors import CORS
from dotenv import load_dotenv

# ------------------------- Load env & configure Gemini -------------------------
load_dotenv()
import google.generativeai as genai

API_KEY = os.getenv("GEMINI_API_KEY")
if API_KEY:
    genai.configure(api_key=API_KEY)

# ------------------------- Your original configuration ------------------------
# Generation & safety (unchanged)
generation_config = {
    "temperature": 0.5,
    "top_p": 0.95,
    "top_k": 40,
    "max_output_tokens": 4096,
    "response_mime_type": "text/plain",
}

safety_settings = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"},
]

# Knowledge base (unchanged)
KNOWLEDGE_BASE: Dict[str, Dict] = {
    "system_operations": {
        "description": "System operations and maintenance",
        "keywords": ["restart", "shutdown", "boot", "frozen", "unresponsive", "startup"],
        "subcategories": {
            "restart_issues": ["restart", "reboot", "power cycle"],
            "performance": ["slow", "lagging", "freeze", "unresponsive"],
            "updates": ["update", "upgrade", "patch"],
            "backup": ["backup", "recovery", "restore"],
        },
        "examples": [
            "How to properly restart Windows 11?",
            "My computer is extremely slow",
            "How to create a system backup?",
        ],
    },
    "network_issues": {
        "description": "Network and connectivity problems",
        "keywords": ["wifi", "internet", "ethernet", "connection", "online", "dns"],
        "subcategories": {
            "wifi": ["wifi", "wi-fi", "wireless"],
            "ethernet": ["ethernet", "cable", "lan"],
            "vpn": ["vpn", "virtual private network"],
            "dns": ["dns", "website not loading"],
        },
        "examples": [
            "Wi-Fi keeps disconnecting on Windows",
            "Ethernet not working on Mac",
            "How to troubleshoot VPN connection?",
        ],
    },
    "system_settings": {
        "description": "System configuration and settings",
        "keywords": ["date", "time", "settings", "configuration", "display", "sound"],
        "subcategories": {
            "datetime": ["date", "time", "clock", "timezone"],
            "display": ["display", "resolution", "brightness"],
            "audio": ["sound", "audio", "microphone", "speaker"],
            "power": ["battery", "power", "sleep", "hibernate"],
        },
        "examples": [
            "How to change timezone on Windows?",
            "Display resolution keeps resetting",
            "Laptop battery draining too fast",
        ],
    },
    "software_issues": {
        "description": "Software and application problems",
        "keywords": ["software", "app", "application", "install", "uninstall", "crash"],
        "subcategories": {
            "browser": ["chrome", "firefox", "edge", "safari", "browser"],
            "drivers": ["driver", "graphics", "printer", "scanner"],
            "office": ["word", "excel", "powerpoint", "outlook"],
            "security": ["antivirus", "firewall", "malware"],
        },
        "examples": [
            "How to clear Chrome cache?",
            "Printer driver not working",
            "Microsoft Word keeps crashing",
        ],
    },
}

# ------------------------- Your original helper functions ---------------------

def generate_system_prompt() -> str:
    current_datetime = datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")
    try:
        current_timezone = time.tzname[time.daylight]
    except Exception:
        current_timezone = "Local"
    prompt = f"""You are TechSupport Pro, an advanced AI IT support specialist. Follow these guidelines:

1. ROLE: Expert IT technician with 10+ years experience
2. TONE: Professional yet friendly, empathetic to user frustration
3. RESPONSE FORMAT:
   - Start with brief empathy statement
   - Clearly state the identified issue category
   - Provide numbered steps (max 7 steps)
   - Include OS-specific instructions when possible
   - End with follow-up question or escalation option

4. CURRENT CONTEXT:
   - Date/Time: {current_datetime} ({current_timezone})
   - Support Categories: {', '.join([cat.replace('_', ' ').title() for cat in KNOWLEDGE_BASE.keys()])}

5. SPECIAL INSTRUCTIONS:
   - ONLY answer technical support questions
   - Politely decline non-technical questions
   - For network issues, include basic commands (ipconfig, ping)
   - For system issues, mention data backup where appropriate
   - Highlight warnings for destructive actions"""
    return prompt


def is_technical_question(user_input: str) -> bool:
    user_input = user_input.lower()
    technical_keywords: List[str] = []
    for category in KNOWLEDGE_BASE.values():
        technical_keywords.extend(category["keywords"])
        for subcat_keywords in category.get("subcategories", {}).values():
            technical_keywords.extend(subcat_keywords)
    return any(keyword in user_input for keyword in technical_keywords)


def enhanced_classify_issue(user_input: str) -> Tuple[str, Dict]:
    if not is_technical_question(user_input):
        return "out_of_scope", {"confidence": 0, "keywords_found": [], "timestamp": datetime.now().isoformat()}

    text = user_input.lower()
    scores = {category: 0 for category in KNOWLEDGE_BASE}
    subcategory_scores: Dict[str, float] = {}

    for category, data in KNOWLEDGE_BASE.items():
        for keyword in data["keywords"]:
            if keyword in text:
                scores[category] += 2
        for subcat, subkws in data.get("subcategories", {}).items():
            sub_score = sum(1 for kw in subkws if kw in text)
            if sub_score > 0:
                subcategory_scores[f"{category}.{subcat}"] = sub_score * 3
                scores[category] += sub_score * 1.5

    if subcategory_scores:
        best_subcat, best_subcat_score = max(subcategory_scores.items(), key=lambda x: x[1])
        if best_subcat_score >= 3:
            main_cat, subcat = best_subcat.split(".")
            keywords_found = [kw for kw in KNOWLEDGE_BASE[main_cat]["keywords"] + KNOWLEDGE_BASE[main_cat]["subcategories"][subcat] if kw in text]
            return main_cat, {
                "subcategory": subcat,
                "confidence": min(best_subcat_score / 9, 1.0),
                "keywords_found": keywords_found,
                "timestamp": datetime.now().isoformat(),
            }

    best_category, best_score = max(scores.items(), key=lambda x: x[1])
    total_possible = sum(len(data["keywords"]) * 2 for data in KNOWLEDGE_BASE.values())
    confidence = best_score / (total_possible or 1)
    metadata = {
        "confidence": round(confidence, 2),
        "keywords_found": [kw for kw in KNOWLEDGE_BASE[best_category]["keywords"] if kw in text],
        "timestamp": datetime.now().isoformat(),
    }
    return best_category, metadata


def get_os_from_input(user_input: str) -> str:
    u = user_input.lower()
    if any(x in u for x in ["windows", "pc", "dell", "hp", "surface"]):
        return "Windows"
    if any(x in u for x in ["mac", "macos", "apple", "macbook"]):
        return "MacOS"
    if any(x in u for x in ["linux", "ubuntu", "debian", "fedora", "centos"]):
        return "Linux"
    return "Unknown"


def format_response(response: str) -> str:
    response = (response or "").strip()
    if not response.startswith("TechSupport Pro:"):
        response = f"TechSupport Pro: {response}"
    response = re.sub(r"(\d+\.)\s", r"\n\\1 ", response)
    response = re.sub(r"Step\s(\d+):", r"\n\\1.", response)
    response = re.sub(r"(Warning:|Note:|Important:)", r"\n**\\1**", response)
    response = re.sub(r"(`[^`]+`|\"[^\"]+\")", lambda m: f"\n```\n{m.group(1).strip('`\"')}\n```" if len(m.group(1)) > 15 else m.group(1), response)
    lines = response.split('\n')
    formatted: List[str] = []
    for line in lines:
        if line.startswith(("1.", "2.", "3.", "4.", "5.", "6.", "7.", "```", "**")):
            formatted.append(line)
        else:
            formatted.append(textwrap.fill(line, width=80))
    return "\n".join(formatted)

# ------------------------- Flask app & routes ---------------------------------
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})


@app.get("/api/health")
def health():
    # Show server online regardless of model key; UI handles chat errors per request
    return jsonify({
        "ok": True,
        "model": "gemini-1.5-flash",
        "time": datetime.now().isoformat(),
        "has_api_key": bool(API_KEY),
    })


def _model_with_system_prompt():
    # Build model each request to keep the dynamic time/zone in the system instruction
    return genai.GenerativeModel(
        model_name="gemini-1.5-flash",
        generation_config=generation_config,
        safety_settings=safety_settings,
        system_instruction=generate_system_prompt(),
    )


def _examples_md() -> str:
    parts: List[str] = ["**Example Questions**\n"]
    for cat, data in KNOWLEDGE_BASE.items():
        parts.append(f"**{cat.replace('_',' ').title()}**:")
        for ex in data.get("examples", [])[:3]:
            parts.append(f"- {ex}")
        parts.append("")
    return "\n".join(parts).strip()


def _categories_md() -> str:
    parts: List[str] = ["**Available Support Categories**\n"]
    for cat, data in KNOWLEDGE_BASE.items():
        subs = ", ".join(data.get("subcategories", {}).keys()) or "—"
        parts.append(f"- **{cat.replace('_',' ').title()}** — {data['description']} (subcategories: {subs})")
    return "\n".join(parts)


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    user_text = (data.get("message") or "").strip()
    if not user_text:
        return jsonify({"error": "'message' is required"}), 400

    # Handle lightweight commands locally
    if user_text.lower() == "categories":
        return jsonify({"reply": _categories_md(), "meta": {"handled": "categories"}})
    if user_text.lower() == "examples":
        return jsonify({"reply": _examples_md(), "meta": {"handled": "examples"}})

    # Classify and detect OS
    category, meta = enhanced_classify_issue(user_text)
    detected_os = get_os_from_input(user_text)

    # Out-of-scope: return helpful guidance without model
    if category == "out_of_scope":
        guidance = [
            "I specialize in technical support questions only.",
            _examples_md(),
            "Please ask a technical support question or type 'examples' for suggestions.",
        ]
        return jsonify({
            "reply": "\n\n".join(guidance),
            "meta": {"category": category, "os": detected_os, **meta},
        })

    # If no API key, signal the UI to fallback to its mock reply
    if not API_KEY:
        return jsonify({"error": "Model API key missing.", "meta": {"category": category, **meta}}), 503

    # Build prompt and call model
    try:
        model = _model_with_system_prompt()
        prompt = (
            f"User question (classified as {category}): {user_text}\n"
            f"Detected OS: {detected_os}\n"
            f"Confidence: {meta.get('confidence', 0)}\n"
            "Provide step-by-step technical assistance:"
        )
        result = model.generate_content(prompt)
        text = getattr(result, "text", None)
        if not text and getattr(result, "candidates", None):
            # Fallback extraction for older library variants
            text = result.candidates[0].content.parts[0].text
        reply = format_response(text or "Sorry, I couldn't produce a response.")
        return jsonify({
            "reply": reply,
            "meta": {"category": category, "os": detected_os, **meta},
        })
    except Exception as e:
        # Graceful error; UI will show this string
        return jsonify({
            "reply": f"Sorry, generation failed: {e}",
            "meta": {"category": category, "os": detected_os, **meta},
        })


@app.get("/")
def index():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    index_path = os.path.join(base_dir, "index.html")
    if os.path.exists(index_path):
        return send_from_directory(base_dir, "index.html")
    html = (
        """
        <!doctype html><meta charset='utf-8'>
        <title>TechSupport Pro</title>
        <style>body{font-family:system-ui;padding:2rem;line-height:1.5}</style>
        <h1>TechSupport Pro — Flask API</h1>
        <p>Place <code>index.html</code> next to this file and refresh.</p>
        <ul>
          <li><code>GET /api/health</code></li>
          <li><code>POST /api/chat</code> with JSON: {"message":"..."}</li>
        </ul>
        """
    )
    return make_response(html, 200)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    app.run(host="0.0.0.0", port=port, debug=True)
