"""
Model-Based AI Detection
-------------------------
Uses the RoBERTa model fine-tuned by OpenAI to detect GPT-generated text.
This is the same underlying approach used by GPTZero and other commercial tools.

Model: roberta-base-openai-detector
Source: https://huggingface.co/roberta-base-openai-detector
Trained on: WebText (human) vs GPT-2 outputs

Important limitation: trained primarily on GPT-2 era text.
Works well on GPT-3/4 output but may underestimate newer models.
This is a known limitation documented by the model authors.
"""

from transformers import pipeline
import streamlit as st


# ── Load model (cached so it only downloads once) ─────────────────────────────
# @st.cache_resource tells Streamlit: load this once, reuse forever.
# Without this, the 500MB model would reload on every button click.

@st.cache_resource(show_spinner="Loading AI detection model (first run only)...")
def load_model():
    """
    Load the RoBERTa detector pipeline.
    Downloads ~500MB on first run, then uses local cache.
    """
    return pipeline(
        "text-classification",
        model="roberta-base-openai-detector",
        truncation=True,
        max_length=512,
    )


def analyse_with_model(text: str) -> dict:
    """
    Run the RoBERTa model on the input text.

    The model returns:
    - label: "LABEL_0" (human) or "LABEL_1" (AI/fake)
    - score: confidence 0.0 to 1.0

    We chunk long texts (model max = 512 tokens) and average results.

    Returns:
        ai_probability: 0.0 to 1.0
        confidence: how certain the model is
        verdict: human-readable label
        chunks_analysed: how many chunks were processed
        warning: any caveats about reliability
    """
    words = text.split()

    if len(words) < 50:
        return {
            "ai_probability": None,
            "verdict": "Too short",
            "confidence": None,
            "chunks_analysed": 0,
            "warning": "Need at least 50 words for model analysis."
        }

    # Split into chunks of ~400 words with 50-word overlap
    # Overlap helps avoid missing signals at chunk boundaries
    chunk_size = 400
    overlap = 50
    chunks = []

    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
        if i + overlap >= len(words):
            break

    classifier = load_model()
    ai_scores = []

    for chunk in chunks:
        try:
            result = classifier(chunk)[0]
            label = result["label"]
            score = result["score"]

            # LABEL_1 = Fake/AI, LABEL_0 = Real/Human
            if label == "LABEL_1":
                ai_scores.append(score)
            else:
                ai_scores.append(1.0 - score)

        except Exception:
            continue

    if not ai_scores:
        return {
            "ai_probability": None,
            "verdict": "Analysis failed",
            "confidence": None,
            "chunks_analysed": 0,
            "warning": "Model could not process this text."
        }

    ai_probability = sum(ai_scores) / len(ai_scores)

    # Confidence = how consistently the chunks agreed
    if len(ai_scores) > 1:
        mean = ai_probability
        variance = sum((s - mean) ** 2 for s in ai_scores) / len(ai_scores)
        std = variance ** 0.5
        if std < 0.10:
            confidence = "High"
        elif std < 0.20:
            confidence = "Moderate"
        else:
            confidence = "Low — mixed signals across text"
    else:
        confidence = "Moderate"

    # Verdict
    if ai_probability >= 0.75:
        verdict = "⚠️ Likely AI-Generated"
    elif ai_probability >= 0.45:
        verdict = "🔍 Uncertain — Mixed Signals"
    else:
        verdict = "✅ Likely Human-Written"

    # Warning for edge cases
    warning = None
    if len(words) < 150:
        warning = "Short text — results less reliable. Aim for 150+ words."
    if confidence == "Low — mixed signals across text":
        warning = (warning or "") + " Text appears mixed — some sections more AI-like than others."

    return {
        "ai_probability": round(ai_probability, 3),
        "verdict": verdict,
        "confidence": confidence,
        "chunks_analysed": len(ai_scores),
        "warning": warning,
    }