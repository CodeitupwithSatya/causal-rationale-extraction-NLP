"""
Computes per-call structured features from the (cleaned) transcripts, to be
used for corpus-level statistical pattern mining (e.g. logistic regression /
SHAP against the escalation/refund/churn labels).
"""

import argparse
import json
import re
import statistics
from pathlib import Path

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

REPETITION_PHRASES = [
    "already told you",
    "i already said",
    "as i mentioned",
    "for the third time",
    "how many times",
    "i said this before",
    "again um",
    "like i said",
]

APOLOGY_WORDS = ["sorry", "apolog"]  # matches "apologize"/"apology"/"apologies"

STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", 
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", 
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their", 
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that", 
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being", 
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", 
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", 
    "at", "by", "for", "with", "about", "against", "between", "into", "through", 
    "during", "before", "after", "above", "below", "to", "from", "up", "down", 
    "in", "out", "on", "off", "over", "under", "again", "further", "then", 
    "once", "here", "there", "when", "where", "why", "how", "all", "any", 
    "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", 
    "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", 
    "will", "just", "don", "should", "now"
}

_analyzer = SentimentIntensityAnalyzer()


def word_count(text: str) -> int:
    return len(text.split())


def linear_slope(y_values: list[float]) -> float:
    """Simple least-squares slope of y_values against their index 0..n-1.
    Returns 0.0 for fewer than 2 points (slope is undefined otherwise)."""
    n = len(y_values)
    if n < 2:
        return 0.0
    x_values = list(range(n))
    x_mean = sum(x_values) / n
    y_mean = sum(y_values) / n
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_values, y_values))
    denominator = sum((x - x_mean) ** 2 for x in x_values)
    return numerator / denominator if denominator != 0 else 0.0


def turns_are_similar(text_a: str, text_b: str, threshold: float = 0.5) -> bool:
    """Cheap repeated-question detector: normalized token overlap (Jaccard)
    excluding common stopwords to prevent false positives."""
    tokens_a = set(re.findall(r"[a-z']+", text_a.lower())) - STOPWORDS
    tokens_b = set(re.findall(r"[a-z']+", text_b.lower())) - STOPWORDS
    
    if not tokens_a or not tokens_b:
        return False
        
    overlap = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
    return overlap >= threshold


def count_repeated_customer_turns(customer_texts: list[str]) -> int:
    """Count customer turns that closely repeat an EARLIER customer turn in
    the same call - a proxy for "customer had to ask again"."""
    repeated = 0
    for i in range(1, len(customer_texts)):
        for j in range(i):
            if turns_are_similar(customer_texts[i], customer_texts[j]):
                repeated += 1
                break
    return repeated


def extract_features(transcript: dict) -> dict:
    conversation = transcript["conversation"]

    agent_turns = [t for t in conversation if t["speaker"].lower() == "agent"]
    customer_turns = [t for t in conversation if t["speaker"].lower() == "customer"]
    agent_texts = [t["text"] for t in agent_turns]
    customer_texts = [t["text"] for t in customer_turns]
    full_text_lower = " ".join(t["text"] for t in conversation).lower()

    # --- turn dynamics ---
    num_turns = len(conversation)
    num_agent_turns = len(agent_turns)
    num_customer_turns = len(customer_turns)
    customer_turn_ratio = num_customer_turns / num_turns if num_turns else 0.0

    agent_word_counts = [word_count(t) for t in agent_texts]
    customer_word_counts = [word_count(t) for t in customer_texts]
    avg_agent_turn_len = statistics.mean(agent_word_counts) if agent_word_counts else 0.0
    avg_customer_turn_len = statistics.mean(customer_word_counts) if customer_word_counts else 0.0

    # --- repetition / friction signals ---
    repetition_phrase_count = sum(full_text_lower.count(p) for p in REPETITION_PHRASES)
    repeated_customer_turns = count_repeated_customer_turns(customer_texts)
    customer_question_count = sum(1 for t in customer_texts if "?" in t)
    apology_count = sum(1 for t in agent_texts if any(w in t.lower() for w in APOLOGY_WORDS))
    
    pause_count = full_text_lower.count("(pause)") + full_text_lower.count("...")

    # --- sentiment trajectory ---
    customer_sentiments = [
        _analyzer.polarity_scores(t)["compound"] for t in customer_texts
    ] or [0.0]

    sentiment_first = customer_sentiments[0]
    sentiment_last = customer_sentiments[-1]
    sentiment_mean = statistics.mean(customer_sentiments)
    sentiment_min = min(customer_sentiments)
    sentiment_volatility = (
        statistics.pstdev(customer_sentiments) if len(customer_sentiments) > 1 else 0.0
    )
    sentiment_slope = linear_slope(customer_sentiments)
    negative_customer_turn_count = sum(1 for s in customer_sentiments if s <= -0.3)
    
    sentiment_delta = sentiment_last - sentiment_first

    return {
        "transcript_id": transcript["transcript_id"],
        "intent": transcript.get("intent"),
        "num_turns": num_turns,
        "num_agent_turns": num_agent_turns,
        "num_customer_turns": num_customer_turns,
        "customer_turn_ratio": round(customer_turn_ratio, 4),
        "avg_agent_turn_len_words": round(avg_agent_turn_len, 2),
        "avg_customer_turn_len_words": round(avg_customer_turn_len, 2),
        "pause_count": pause_count,
        "repetition_phrase_count": repetition_phrase_count,
        "repeated_customer_turns": repeated_customer_turns,
        "customer_question_count": customer_question_count,
        "agent_apology_count": apology_count,
        "sentiment_first": round(sentiment_first, 4),
        "sentiment_last": round(sentiment_last, 4),
        "sentiment_delta": round(sentiment_delta, 4),
        "sentiment_mean": round(sentiment_mean, 4),
        "sentiment_min": round(sentiment_min, 4),
        "sentiment_volatility": round(sentiment_volatility, 4),
        "sentiment_slope": round(sentiment_slope, 6),
        "negative_customer_turn_count": negative_customer_turn_count,
    }


def load_jsonl(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]


def build_label_lookup(labels_path: str, verified_path: str | None) -> dict:
    """For each transcript_id, resolve the best available label per event:
    LLM-verified verdict if present, else the keyword "fired" flag."""
    keyword_labels = {l["transcript_id"]: l["labels"] for l in load_jsonl(labels_path)}
    verified_labels = load_jsonl(verified_path) if verified_path else []

    verified_lookup: dict[str, dict[str, bool]] = {}
    for v in verified_labels:
        verified_lookup[v["transcript_id"]] = {
            r["event"]: r["occurred"] for r in v["verification"]
        }

    resolved = {}
    for tid, events in keyword_labels.items():
        resolved[tid] = {}
        for event_name, event_data in events.items():
            if tid in verified_lookup and event_name in verified_lookup[tid]:
                resolved[tid][event_name] = verified_lookup[tid][event_name]
            else:
                resolved[tid][event_name] = event_data["fired"]

    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcripts", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--verified", default=None, help="Optional llm_verified_labels.jsonl")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    transcripts = json.loads(Path(args.transcripts).read_text(encoding="utf-8"))
    label_lookup = build_label_lookup(args.labels, args.verified)

    with open(args.output, "w", encoding="utf-8") as f:
        for transcript in transcripts:
            features = extract_features(transcript)
            labels = label_lookup.get(transcript["transcript_id"], {})
            features["label_escalation"] = labels.get("escalation", False)
            features["label_refund"] = labels.get("refund", False)
            features["label_churn"] = labels.get("churn", False)
            f.write(json.dumps(features) + "\n")

    print(f"Extracted features for {len(transcripts)} transcripts -> {args.output}")
    if args.verified is None:
        print("NOTE: --verified not provided - labels fall back to raw keyword "
              "flags, which you've already shown are noisy for escalation. "
              "Re-run with --verified once the LLM verification pass finishes "
              "for corrected labels.")


if __name__ == "__main__":
    main()