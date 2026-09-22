"""
keyword_labeling.py
"""

import argparse
import json
from pathlib import Path

from keyword_rules import EVENT_RULES

def find_matches(conversation: list[dict], keywords: list[str], speaker_scope: str) -> list[dict]:
    """Return evidence spans: turns whose text contains any of the keywords and matches speaker scope."""
    evidence = []
    for turn_idx, turn in enumerate(conversation):
        # Enforce speaker scope to prevent false positives
        if speaker_scope != "any" and turn.get("speaker", "").lower() != speaker_scope.lower():
            continue

        text_lower = turn.get("text", "").lower()
        for kw in keywords:
            if kw in text_lower:
                evidence.append(
                    {
                        "turn_index": turn_idx,
                        "speaker": turn["speaker"],
                        "matched_keyword": kw,
                        "text": turn["text"],
                    }
                )
                break  # one match per turn is enough evidence
    return evidence

def label_transcript(transcript: dict) -> dict:
    conversation = transcript.get("conversation", [])
    labels = {}

    for event_name, rule in EVENT_RULES.items():
        evidence = find_matches(conversation, rule["keywords"], rule["speaker_scope"])
        labels[event_name] = {
            "fired": len(evidence) > 0,
            "evidence": evidence,
        }

    return {
        "transcript_id": transcript.get("transcript_id"),
        "intent": transcript.get("intent"),
        "reason_for_call": transcript.get("reason_for_call"),
        "labels": labels,
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to cleaned transcripts JSON")
    parser.add_argument("--output", required=True, help="Path to write labels JSONL")
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))

    counts = {event: 0 for event in EVENT_RULES}
    with open(args.output, "w", encoding="utf-8") as f:
        for transcript in data:
            result = label_transcript(transcript)
            for event_name in EVENT_RULES:
                if result["labels"][event_name]["fired"]:
                    counts[event_name] += 1
            f.write(json.dumps(result) + "\n")

    print(f"Total transcripts labeled: {len(data)}")
    for event_name, count in counts.items():
        pct = 100 * count / len(data)
        print(f"  {event_name}: {count} ({pct:.1f}%)")
    print(f"Labels written to: {args.output}")

if __name__ == "__main__":
    main()