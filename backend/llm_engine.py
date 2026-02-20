# backend/llm_engine.py — Ollama LLM engine with fast timeouts

import requests
import json
import re

from utils.prompts import (
    lesson_prompt, summary_prompt,
    chat_prompt, quiz_prompt, recommendation_prompt,
)

OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME      = "llama3.2"

def check_ollama_running() -> bool:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False

def _call_ollama(prompt: str, temperature: float = 0.7, timeout: int = 60) -> str:
    if not check_ollama_running():
        raise RuntimeError("Ollama is not running. Start with: ollama serve")

    payload = {
        "model":  MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 800,
            "top_p": 0.9,
        }
    }
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=timeout   # configurable per call
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except requests.exceptions.Timeout:
        raise RuntimeError(f"Ollama timed out after {timeout}s. Try model phi3 for faster responses.")
    except requests.exceptions.ConnectionError:
        raise RuntimeError("Cannot connect to Ollama. Run: ollama serve")
    except Exception as e:
        raise RuntimeError(f"Ollama error: {str(e)}")


def _extract_json(text: str):
    """Safely extract JSON list or dict from LLM response."""
    try:
        clean = re.sub(r"```json|```", "", text).strip()
        # Find outermost [ ] or { }
        bracket_start = clean.find('[')
        brace_start   = clean.find('{')

        if bracket_start == -1 and brace_start == -1:
            raise ValueError("No JSON found")

        if bracket_start != -1 and (brace_start == -1 or bracket_start < brace_start):
            end = clean.rfind(']') + 1
            return json.loads(clean[bracket_start:end])
        else:
            end = clean.rfind('}') + 1
            return json.loads(clean[brace_start:end])
    except Exception:
        raise ValueError(f"Could not parse JSON from response:\n{text[:300]}")


# ── HARDCODED FALLBACK QUESTIONS (used if Ollama fails) ──────────
FALLBACK_QUESTIONS = {
    "default": [
        {"question": "What does DNA stand for?",
         "options": ["Deoxyribonucleic Acid", "Diribose Nucleic Acid", "Deoxyribose Nitrogen Acid", "Double Nucleic Acid"],
         "correct_index": 0, "explanation": "DNA stands for Deoxyribonucleic Acid."},
        {"question": "Which organelle is called the powerhouse of the cell?",
         "options": ["Nucleus", "Ribosome", "Mitochondria", "Golgi Body"],
         "correct_index": 2, "explanation": "Mitochondria produce ATP through cellular respiration."},
        {"question": "What is CRISPR primarily used for?",
         "options": ["Protein synthesis", "Gene editing", "Cell division", "DNA sequencing"],
         "correct_index": 1, "explanation": "CRISPR-Cas9 is a gene editing tool that cuts DNA at specific locations."},
        {"question": "PCR stands for:",
         "options": ["Protein Chain Reaction", "Polymerase Chain Reaction", "Prokaryote Cell Replication", "Plasmid Cloning Reaction"],
         "correct_index": 1, "explanation": "PCR (Polymerase Chain Reaction) amplifies DNA segments."},
        {"question": "Which base pairs with Adenine in DNA?",
         "options": ["Guanine", "Cytosine", "Thymine", "Uracil"],
         "correct_index": 2, "explanation": "In DNA, Adenine pairs with Thymine via two hydrogen bonds."},
    ]
}

def get_fallback_questions(topic: str, num: int = 5) -> list:
    """Return hardcoded fallback questions, labeled with topic."""
    base = FALLBACK_QUESTIONS.get(topic.lower(), FALLBACK_QUESTIONS["default"])
    return base[:num]


# ════════════════════════════════════════════════════════
#  1. GENERATE LESSON
# ════════════════════════════════════════════════════════
def generate_lesson(topic: str, level: str = "intermediate") -> str:
    prompt = lesson_prompt(topic, level)
    return _call_ollama(prompt, temperature=0.6, timeout=90)


# ════════════════════════════════════════════════════════
#  2. SUMMARIZE TOPIC
# ════════════════════════════════════════════════════════
def summarize_topic(topic: str, level: str = "intermediate") -> str:
    prompt = summary_prompt(topic, level)
    return _call_ollama(prompt, temperature=0.5, timeout=60)


# ════════════════════════════════════════════════════════
#  3. CHAT WITH AI TUTOR
# ════════════════════════════════════════════════════════
def chat_with_tutor(user_message: str, level: str = "intermediate", history: list = []) -> dict:
    prompt   = chat_prompt(user_message, level, history)
    raw_text = _call_ollama(prompt, temperature=0.7, timeout=60)

    pathway = None
    if "PATHWAY:" in raw_text:
        try:
            path_line = [l for l in raw_text.split("\n") if "PATHWAY:" in l][0]
            path_str  = path_line.replace("PATHWAY:", "").strip()
            pathway   = [t.strip().strip("[]'\"") for t in path_str.split(",")]
            reply     = "\n".join([l for l in raw_text.split("\n") if "PATHWAY:" not in l]).strip()
        except Exception:
            reply = raw_text
    else:
        reply = raw_text

    return {"reply": reply, "pathway": pathway}


# ════════════════════════════════════════════════════════
#  4. GENERATE QUIZ — with fast 30s timeout + fallback
# ════════════════════════════════════════════════════════
def generate_quiz(topic: str, level: str = "intermediate", num_questions: int = 5) -> list:
    """Returns list of question dicts. Falls back to hardcoded if Ollama is slow."""
    try:
        prompt   = quiz_prompt(topic, level, num_questions)
        raw_text = _call_ollama(prompt, temperature=0.3, timeout=30)  # fast 30s timeout
        data     = _extract_json(raw_text)

        if isinstance(data, dict):
            qs = data.get("questions", [])
        elif isinstance(data, list):
            qs = data
        else:
            qs = []

        # Validate each question has required fields
        valid = []
        for q in qs:
            if all(k in q for k in ["question", "options", "correct_index"]):
                if len(q["options"]) >= 2:
                    valid.append(q)

        if valid:
            return valid[:num_questions]

        # JSON parsed but no valid questions — fallback
        return get_fallback_questions(topic, num_questions)

    except Exception as e:
        print(f"[Quiz generation failed: {e}] — using fallback questions")
        return get_fallback_questions(topic, num_questions)


# ════════════════════════════════════════════════════════
#  5. GET RECOMMENDATIONS
# ════════════════════════════════════════════════════════
def get_recommendations(scores: list, level: str = "intermediate") -> list:
    try:
        prompt   = recommendation_prompt(scores, level)
        raw_text = _call_ollama(prompt, temperature=0.4, timeout=45)
        data     = _extract_json(raw_text)
        if isinstance(data, dict):
            return data.get("recommendations", [])
        elif isinstance(data, list):
            return data
        return []
    except Exception:
        return []
