"""
Plagiarism Detection Engine
-----------------------------
Single-document analysis combining:
1. Internal repetition detection (self-plagiarism / copy-paste)
2. Web similarity search using DuckDuckGo (no API key needed)

Designed to work like Turnitin — one document in, risk report out.
"""

import re
import time
from collections import Counter

import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from duckduckgo_search import DDGS

nltk.download("punkt",        quiet=True)
nltk.download("punkt_tab",    quiet=True)
nltk.download("stopwords",    quiet=True)


# ── INTERNAL REPETITION ───────────────────────────────────────────────────────

def find_repeated_phrases(text: str, min_words: int = 5, min_repeats: int = 2) -> list[dict]:
    """
    Find phrases of `min_words` or more words that appear multiple times
    in the same document.

    This catches:
    - Copy-pasted sentences within the essay
    - Repeated conclusions or introductions
    - Padding (repeating the same point in different sections)

    Returns a list of dicts: {phrase, count, locations}
    """
    # Split into overlapping n-grams of `min_words` words
    words = text.split()
    phrase_positions = {}

    for i in range(len(words) - min_words + 1):
        phrase = " ".join(words[i:i + min_words]).lower()
        # Strip punctuation from phrase for matching
        clean = re.sub(r'[^\w\s]', '', phrase)
        if len(clean.split()) < min_words:
            continue
        if clean not in phrase_positions:
            phrase_positions[clean] = []
        phrase_positions[clean].append(i)

    repeated = [
        {
            "phrase": phrase,
            "count": len(positions),
            "word_position": positions[0]
        }
        for phrase, positions in phrase_positions.items()
        if len(positions) >= min_repeats
    ]

    # Sort by count descending, return top 10
    repeated.sort(key=lambda x: x["count"], reverse=True)
    return repeated[:10]


def check_sentence_repetition(text: str) -> list[dict]:
    """
    Find near-duplicate sentences using TF-IDF cosine similarity.
    Catches sentences that are paraphrases of each other — common
    in padded or AI-assisted essays.

    Returns pairs of similar sentences with their similarity score.
    """
    sentences = [s.strip() for s in sent_tokenize(text) if len(s.split()) > 8]

    if len(sentences) < 3:
        return []

    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        return []

    similarity = cosine_similarity(matrix)
    pairs = []

    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            score = float(similarity[i][j])
            if score >= 0.75:  # 75%+ similar = flag
                pairs.append({
                    "sentence_1": sentences[i][:150],
                    "sentence_2": sentences[j][:150],
                    "similarity": round(score * 100, 1)
                })

    pairs.sort(key=lambda x: x["similarity"], reverse=True)
    return pairs[:8]


# ── WEB SIMILARITY ────────────────────────────────────────────────────────────

def extract_key_sentences(text: str, n: int = 5) -> list[str]:
    """
    Extract the most "unique" sentences to search online.
    We use TF-IDF to find sentences with the rarest, most distinctive words —
    these are the best candidates for finding copied sources.

    We skip very short sentences and ones that are just transitions.
    """
    sentences = [s.strip() for s in sent_tokenize(text) if len(s.split()) >= 10]

    if not sentences:
        return []

    if len(sentences) <= n:
        return sentences

    # Use TF-IDF to score each sentence by how distinctive its words are
    vectorizer = TfidfVectorizer(stop_words="english", max_features=500)
    try:
        matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        return sentences[:n]

    # Score each sentence = sum of its TF-IDF weights
    scores = matrix.sum(axis=1).A1
    top_indices = scores.argsort()[-n:][::-1]

    return [sentences[i] for i in sorted(top_indices)]


def search_web_for_sentence(sentence: str) -> list[dict]:
    """
    Search DuckDuckGo for a sentence and return matching results.
    Uses exact phrase search (quotes) to find direct matches.

    Returns list of {title, url, snippet, match_score}
    """
    # Take first 10 words for the search query — longer queries return fewer results
    words = sentence.split()[:10]
    query = " ".join(words)

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(
                f'"{query}"',   # exact phrase search
                max_results=3
            ))

        matches = []
        for r in results:
            # Calculate rough match score based on how many words from our
            # sentence appear in the snippet
            snippet = (r.get("body") or "").lower()
            sentence_words = set(sentence.lower().split())
            stop = set(stopwords.words("english"))
            content_words = sentence_words - stop

            if not content_words:
                match_pct = 0
            else:
                found = sum(1 for w in content_words if w in snippet)
                match_pct = round((found / len(content_words)) * 100, 1)

            matches.append({
                "title":    r.get("title", "Unknown"),
                "url":      r.get("href", ""),
                "snippet":  (r.get("body") or "")[:300],
                "query":    sentence[:100],
                "match_pct": match_pct,
            })

        return matches

    except Exception:
        # DuckDuckGo can rate-limit — fail gracefully
        return []


def check_web_similarity(text: str, n_sentences: int = 5) -> dict:
    """
    Main web similarity check.
    Extracts key sentences, searches each one, collects results.

    Returns:
        searched: list of sentences we searched
        matches: all web matches found
        flagged: matches with high word overlap
        risk_score: 0.0 to 1.0
    """
    key_sentences = extract_key_sentences(text, n=n_sentences)

    all_matches = []
    flagged = []

    for i, sentence in enumerate(key_sentences):
        results = search_web_for_sentence(sentence)
        for r in results:
            r["source_sentence"] = sentence[:120]
            all_matches.append(r)
            if r["match_pct"] >= 40:
                flagged.append(r)

        # Polite delay to avoid rate limiting
        if i < len(key_sentences) - 1:
            time.sleep(0.8)

    # Risk score: based on proportion of sentences that got flagged matches
    if not key_sentences:
        risk_score = 0.0
    else:
        flagged_sentences = len(set(m["source_sentence"] for m in flagged))
        risk_score = round(flagged_sentences / len(key_sentences), 2)

    return {
        "searched": key_sentences,
        "all_matches": all_matches,
        "flagged": flagged,
        "risk_score": risk_score,
    }


# ── COMBINED REPORT ───────────────────────────────────────────────────────────

def full_plagiarism_check(text: str) -> dict:
    """
    Run all plagiarism checks and return a combined report.
    """
    repeated_phrases   = find_repeated_phrases(text)
    similar_sentences  = check_sentence_repetition(text)
    web_results        = check_web_similarity(text)

    # Overall risk score = weighted combination
    internal_risk = min(1.0, (len(repeated_phrases) * 0.1 + len(similar_sentences) * 0.15))
    web_risk      = web_results["risk_score"]

    overall_risk = round((internal_risk * 0.35) + (web_risk * 0.65), 2)

    if overall_risk >= 0.60:
        verdict = "🚨 High Plagiarism Risk"
    elif overall_risk >= 0.35:
        verdict = "⚠️ Moderate Risk — Review Recommended"
    else:
        verdict = "✅ Low Plagiarism Risk"

    return {
        "overall_risk":       overall_risk,
        "verdict":            verdict,
        "repeated_phrases":   repeated_phrases,
        "similar_sentences":  similar_sentences,
        "web":                web_results,
    }