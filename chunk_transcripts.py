"""
chunk_transcripts.py

Prepares transcripts for the embedding/FAISS retrieval layer by splitting
each call into overlapping windows of consecutive turns ("chunks").

Why windows, not single turns: a lone turn is often uninterpretable out of
context (e.g. a customer's "yes, please do" means nothing without the
preceding agent turn), so a single-turn chunk would retrieve poorly and cite
badly. A whole-call chunk goes too far the other way - you'd lose the
ability to point at a SPECIFIC span, which the problem statement explicitly
asks for ("surface the specific dialogue spans"). A sliding window is the
middle ground: small enough to be a precise, citable span; large enough to
be self-contained.

Each chunk keeps its exact (start_turn_index, end_turn_index) so any chunk
retrieved later can be traced back to the exact lines of the original
transcript - that traceability is what makes evidence citations verifiable
rather than just an LLM's paraphrase.

Each chunk also carries the call's intent and event labels (escalation/
refund/churn - using LLM-verified labels when available, else the keyword
fallback) so retrieval can be pre-filtered by topic/event before semantic
search runs - this is what makes a query like "escalations in billing
discussions" tractable: filter to intent~=billing AND label_escalation=True,
THEN do semantic search within that subset, rather than searching the whole
320k-chunk corpus for every query.

Usage:
    python chunk_transcripts.py \
        --transcripts cleaned_transcripts.json \
        --labels labels.jsonl \
        --verified llm_verified_labels.jsonl \
        --output chunks.jsonl \
        --window-size 4 --stride 2
"""

import argparse
import json
from pathlib import Path

DEFAULT_WINDOW_SIZE = 4
DEFAULT_STRIDE = 2


def load_jsonl(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]


def build_label_lookup(labels_path: str, verified_path: str | None) -> dict:
    """Same resolution logic as feature_extractor.py: LLM-verified verdict
    where available, else the raw keyword 'fired' flag."""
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


def format_chunk_text(turns: list[dict]) -> str:
    """Speaker-labeled text block, e.g. 'Customer: ...\\nAgent: ...' - this is
    what actually gets embedded, so keeping speaker labels lets the embedding
    model (and later, the LLM reading retrieved evidence) tell who said what."""
    return "\n".join(f"{t['speaker']}: {t['text']}" for t in turns)


def chunk_transcript(transcript: dict, window_size: int, stride: int) -> list[dict]:
    conversation = transcript["conversation"]
    n = len(conversation)
    chunks = []

    if n <= window_size:
        # Short call: one chunk covering the whole thing, no windowing needed.
        window_ranges = [(0, n)]
    else:
        window_ranges = []
        start = 0
        while start < n:
            end = min(start + window_size, n)
            window_ranges.append((start, end))
            if end == n:
                break
            start += stride

    for start, end in window_ranges:
        turns = conversation[start:end]
        chunks.append(
            {
                "chunk_id": f"{transcript['transcript_id']}_t{start}-{end}",
                "transcript_id": transcript["transcript_id"],
                "start_turn_index": start,
                "end_turn_index": end - 1,
                "text": format_chunk_text(turns),
                "intent": transcript.get("intent"),
                "reason_for_call": transcript.get("reason_for_call"),
            }
        )

    return chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcripts", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--verified", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    args = parser.parse_args()

    if args.stride > args.window_size:
        raise ValueError("--stride should not exceed --window-size, or chunks will skip turns.")

    transcripts = json.loads(Path(args.transcripts).read_text(encoding="utf-8"))
    label_lookup = build_label_lookup(args.labels, args.verified)

    total_chunks = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for transcript in transcripts:
            chunks = chunk_transcript(transcript, args.window_size, args.stride)
            labels = label_lookup.get(transcript["transcript_id"], {})
            for chunk in chunks:
                chunk["label_escalation"] = labels.get("escalation", False)
                chunk["label_refund"] = labels.get("refund", False)
                chunk["label_churn"] = labels.get("churn", False)
                f.write(json.dumps(chunk) + "\n")
                total_chunks += 1

    print(f"Transcripts: {len(transcripts)}")
    print(f"Chunks written: {total_chunks} (avg {total_chunks/len(transcripts):.1f} per call)")
    print(f"Output: {args.output}")
    if args.verified is None:
        print("NOTE: --verified not provided - chunk labels fall back to raw keyword "
              "flags. Re-run once the full LLM verification finishes so retrieval "
              "filtering (e.g. 'escalations in billing') uses corrected labels.")


if __name__ == "__main__":
    main()