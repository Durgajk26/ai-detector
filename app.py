"""
AI & Plagiarism Detector
-------------------------
A tool for educators to analyse student submissions for
AI-generated content and plagiarism.

Built with Streamlit, HuggingFace Transformers, NLTK, and scikit-learn.
"""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import streamlit as st
import pandas as pd

from detector.ai_detection import analyse_text
from detector import extract_text, remove_bibliography, remove_quotations

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI & Plagiarism Detector",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 AI & Plagiarism Detector")
st.caption("A tool for educators to analyse student submissions.")
st.divider()

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🤖 AI Writing Detector", "📄 Plagiarism / Similarity Checker"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — AI DETECTOR
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Detect AI-Generated Writing")
    st.write(
        "Paste text or upload a file. The tool uses a RoBERTa model trained "
        "by OpenAI to estimate AI authorship, supported by linguistic signal analysis."
    )

    st.warning(
        "⚠️ **Important:** No AI detector is 100% accurate. "
        "Well-structured human writing can score high. "
        "Formal academic essays may be flagged incorrectly. "
        "Use results as one signal among many — never as proof."
    )

    st.info(
        "📝 **Note for educators:** Formal academic writing naturally shares "
        "statistical features with AI text. A high score on a well-written "
        "essay is not evidence of AI use. Always read the full signal breakdown."
    )

    # ── Input ─────────────────────────────────────────────────────────────────
    input_method = st.radio(
        "Input method:", ["Paste text", "Upload file"], horizontal=True
    )

    text_input = ""

    if input_method == "Paste text":
        text_input = st.text_area(
            "Paste the student's text here:",
            height=250,
            placeholder="Paste at least 150 words for reliable results..."
        )
    else:
        uploaded = st.file_uploader(
            "Upload a .txt, .pdf, or .docx file:",
            type=["txt", "pdf", "docx"]
        )
        if uploaded:
            text_input = extract_text(uploaded)
            st.success(f"✅ Extracted {len(text_input.split())} words from {uploaded.name}")
            with st.expander("Preview extracted text"):
                st.write(text_input[:1000] + ("..." if len(text_input) > 1000 else ""))

    # ── Cleaning options ──────────────────────────────────────────────────────
    st.write("**Before analysing, exclude:**")
    col_a, col_b = st.columns(2)
    with col_a:
        exclude_bibliography = st.checkbox(
            "📚 Bibliography / References section",
            value=True,
        )
    with col_b:
        exclude_quotes = st.checkbox(
            "💬 Direct quotations",
            value=True,
        )

    # ── Analyse ───────────────────────────────────────────────────────────────
    if st.button("🔍 Analyse Text", type="primary", disabled=not text_input.strip()):

        cleaned_text = text_input
        removed_notes = []

        if exclude_bibliography:
            before = len(cleaned_text)
            cleaned_text = remove_bibliography(cleaned_text)
            if len(cleaned_text) < before:
                removed_notes.append("✂️ Bibliography removed")

        if exclude_quotes:
            before = len(cleaned_text)
            cleaned_text = remove_quotations(cleaned_text)
            if len(cleaned_text) < before:
                removed_notes.append("✂️ Quotations removed")

        for note in removed_notes:
            st.caption(note)

        with st.spinner("Running model analysis and linguistic checks..."):
            from detector.model_detection import analyse_with_model

            model_result  = analyse_with_model(cleaned_text)
            signal_result = analyse_text(cleaned_text)

        st.divider()

        # ── PRIMARY: Model result ─────────────────────────────────────────────
        st.subheader("🤖 Model Verdict (RoBERTa)")

        if model_result["ai_probability"] is None:
            st.error(model_result["warning"])
        else:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    "AI Probability",
                    f"{int(model_result['ai_probability'] * 100)}%"
                )
            with col2:
                st.metric("Confidence", model_result["confidence"])
            with col3:
                st.metric("Text Chunks Analysed", model_result["chunks_analysed"])

            prob = model_result["ai_probability"]
            if prob >= 0.75:
                st.error(f"**{model_result['verdict']}**")
            elif prob >= 0.45:
                st.warning(f"**{model_result['verdict']}**")
            else:
                st.success(f"**{model_result['verdict']}**")

            st.progress(prob)
            st.caption("0% = Likely Human · 100% = Likely AI — Primary signal, higher accuracy")

            if model_result["warning"]:
                st.warning(f"⚠️ {model_result['warning']}")

        # ── SECONDARY: Linguistic signals ─────────────────────────────────────
        st.subheader("📊 Supporting Linguistic Signals")
        st.caption(
            "These signals support the model verdict. "
            "They are less accurate alone but explain why the text may look AI-like."
        )

        if signal_result["score"] is None:
            st.info("Text too short for linguistic analysis.")
        else:
            sig_col1, sig_col2 = st.columns(2)

            with sig_col1:
                st.metric(
                    "Statistical AI Score",
                    f"{int(signal_result['score'] * 100)}%",
                    help="Based on burstiness, TTR, sentence length, paragraph uniformity"
                )
            with sig_col2:
                st.metric("Word Count", signal_result["word_count"])

            signals_df = pd.DataFrame(
                signal_result["signals"].items(),
                columns=["Signal", "Value"]
            )
            st.dataframe(signals_df, use_container_width=True, hide_index=True)

            with st.expander("📋 What each signal found"):
                for note in signal_result["explanation"]:
                    st.write(f"• {note}")

        # ── How to interpret ──────────────────────────────────────────────────
        st.divider()
        with st.expander("ℹ️ How to interpret these results"):
            st.write("""
**Model verdict** is your primary signal. It uses a machine learning model
trained on real human vs AI text — more reliable than statistics alone.

**Linguistic signals** show *which features* of the text triggered the analysis.
Use these to understand *why* a score is high — not as a verdict in themselves.

**When to be cautious:**
- Formal academic essays often score high even when human-written
- Short texts (under 150 words) are unreliable
- Mixed documents (some AI, some human) may show moderate scores
- Non-native English speakers sometimes write in patterns similar to AI

**What to do with a high score:**
- Read the text yourself — does it feel generic or lack personal voice?
- Check the linguistic signals — are multiple signals firing, or just one?
- Consider asking the student to explain their argument verbally
- Never use this score alone as evidence of misconduct
            """)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — PLAGIARISM CHECKER
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Plagiarism & Source Checker")
    st.write(
        "Upload or paste a single document. The tool checks for internal "
        "repetition, near-duplicate sentences, and searches key phrases "
        "online to find matching sources — no second file needed."
    )

    st.warning(
        "⚠️ **Important:** Web matches may have innocent explanations "
        "(shared sources, common academic phrases). Always read the matched "
        "snippets before drawing conclusions."
    )

    # ── Input ─────────────────────────────────────────────────────────────────
    p_input_method = st.radio(
        "Input method:",
        ["Paste text", "Upload file"],
        horizontal=True,
        key="p_input"
    )

    p_text = ""

    if p_input_method == "Paste text":
        p_text = st.text_area(
            "Paste the student's text here:",
            height=250,
            key="p_text_area",
            placeholder="Paste at least 100 words for a reliable result..."
        )
    else:
        p_file = st.file_uploader(
            "Upload a .txt, .pdf, or .docx file:",
            type=["txt", "pdf", "docx"],
            key="p_file"
        )
        if p_file:
            p_text = extract_text(p_file)
            st.success(f"✅ Extracted {len(p_text.split())} words from {p_file.name}")
            with st.expander("Preview extracted text"):
                st.write(p_text[:1000] + ("..." if len(p_text) > 1000 else ""))

    n_sentences = st.slider(
        "Number of sentences to search online:",
        min_value=2, max_value=8, value=4,
        help="More sentences = more thorough but slower (each search takes ~1 second)"
    )

    if st.button("🔍 Check for Plagiarism", type="primary", disabled=not p_text.strip()):

        with st.spinner("Checking... this may take 10-20 seconds while searching the web 🌐"):
            from detector.plagiarism import full_plagiarism_check
            report = full_plagiarism_check(p_text)

        # ── Overall score ─────────────────────────────────────────────────────
        st.divider()
        risk_pct = int(report["overall_risk"] * 100)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Overall Risk Score", f"{risk_pct}%")
        with col2:
            st.metric("Repeated Phrases Found", len(report["repeated_phrases"]))
        with col3:
            st.metric("Web Matches Found", len(report["web"]["flagged"]))

        if report["overall_risk"] >= 0.60:
            st.error(f"**{report['verdict']}**")
        elif report["overall_risk"] >= 0.35:
            st.warning(f"**{report['verdict']}**")
        else:
            st.success(f"**{report['verdict']}**")

        st.progress(report["overall_risk"])

        # ── Web matches ───────────────────────────────────────────────────────
        st.subheader("🌐 Web Similarity Results")

        if report["web"]["flagged"]:
            for match in report["web"]["flagged"]:
                with st.expander(
                    f"🔗 {match['title'][:70]} — {match['match_pct']}% word overlap"
                ):
                    st.write(f"**Searched phrase:** _{match['source_sentence']}_")
                    st.write(f"**Matched URL:** {match['url']}")
                    st.write(f"**Snippet:** {match['snippet']}")
                    st.write(f"**Word overlap:** {match['match_pct']}%")
        else:
            st.success("✅ No significant web matches found for the searched phrases.")

        with st.expander("View all web results (including low-match)"):
            for match in report["web"]["all_matches"]:
                st.write(f"**{match['match_pct']}%** — [{match['title']}]({match['url']})")
                st.caption(f"Query: _{match['query']}_")
                st.caption(f"Snippet: {match['snippet'][:200]}")
                st.divider()

        # ── Internal repetition ───────────────────────────────────────────────
        st.subheader("🔁 Internal Repetition")

        if report["repeated_phrases"]:
            st.write("These phrases appear multiple times within the document:")
            for item in report["repeated_phrases"][:5]:
                st.write(f"• **\"{item['phrase']}\"** — appears {item['count']} times")
        else:
            st.success("✅ No significant repeated phrases found.")

        # ── Similar sentences ─────────────────────────────────────────────────
        st.subheader("♻️ Near-Duplicate Sentences")
        st.caption("Sentences within the document that are very similar to each other.")

        if report["similar_sentences"]:
            for pair in report["similar_sentences"]:
                with st.expander(f"⚠️ {pair['similarity']}% similar pair"):
                    st.write(f"**Sentence A:** {pair['sentence_1']}")
                    st.write(f"**Sentence B:** {pair['sentence_2']}")
        else:
            st.success("✅ No near-duplicate sentences found.")

        # ── Sentences searched ────────────────────────────────────────────────
        with st.expander("📋 Sentences searched online"):
            for i, s in enumerate(report["web"]["searched"], 1):
                st.write(f"{i}. _{s}_")