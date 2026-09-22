

import argparse
import json
import time
from pathlib import Path

from groq import Groq

MODEL = "openai/gpt-oss-120b"
REQUESTS_PER_MINUTE = 25  # stay under the 30 RPM free-tier cap with margin
SECONDS_BETWEEN_CALLS = 60.0 / REQUESTS_PER_MINUTE
MAX_RETRIES = 5

EVENT_DEFINITIONS = {
    "escalation": (
        "The call was actually escalated/transferred to a supervisor or "
        "higher tier during THIS conversation, or the customer explicitly "
        "and successfully demanded one. Do NOT count: generic statements "
        "about escalation rates in general, an agent claiming issues "
        "'rarely escalate', or a customer/agent explicitly declining or "
        "ruling out escalation (negation)."
    ),
    "refund": (
        "A refund was actually requested by the customer or "
        "offered/committed to by the agent as an outcome of THIS call. "
        "Do NOT count: purely abstract explanation of refund policy with "
        "no request or commitment tied to this customer's situation."
    ),
    "churn": (
        "The customer expressed genuine intent to leave/cancel their "
        "account or switch to a COMPETITOR company. Do NOT count: "
        "switching between tiers/plans/deductibles within the SAME "
        "company, or canceling a single booking/order/claim without any "
        "signal of leaving the company altogether."
    ),
}

SYSTEM_PROMPT = """You are a careful annotator verifying automatically flagged \
business-event labels on call-center transcripts. For each candidate event \
listed, decide whether it genuinely occurred in this specific conversation, \
using the provided definition. Keyword-based pre-filtering is often wrong \
(negation, hypothetical talk, meta-commentary, discussion of an unrelated \
kind of "switch" or "cancel") - your job is to correct those mistakes.

Respond with ONLY a JSON object, no other text, in this exact shape:
{
  "results": [
    {
      "event": "<event name>",
      "occurred": true or false,
      "supporting_turn_indices": [<int>, ...],
      "justification": "<one short sentence>"
    }
  ]
}
"""


def build_user_prompt(transcript: dict, candidate_events: list[str]) -> str:
    lines = []
    for i, turn in enumerate(transcript["conversation"]):
        lines.append(f"[{i}] {turn['speaker']}: {turn['text']}")
    conversation_text = "\n".join(lines)

    definitions_text = "\n".join(
        f"- {event}: {EVENT_DEFINITIONS[event]}" for event in candidate_events
    )

    return f"""Candidate events to verify for this call:
{definitions_text}

Transcript (turn index in brackets):
{conversation_text}

Return the JSON verification result for each candidate event listed above."""


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def load_transcripts_by_id(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {t["transcript_id"]: t for t in data}


def call_llm(client: Groq, transcript: dict, candidate_events: list[str]) -> dict:
    user_prompt = build_user_prompt(transcript, candidate_events)

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            wait = min(60, 2 ** attempt * 2)
            print(f"    [retry {attempt+1}/{MAX_RETRIES}] error: {e} - waiting {wait}s")
            time.sleep(wait)

    raise RuntimeError(f"Failed after {MAX_RETRIES} retries for {transcript['transcript_id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, help="Path to keyword labels.jsonl")
    parser.add_argument("--transcripts", required=True, help="Path to cleaned transcripts JSON")
    parser.add_argument("--output", required=True, help="Path to write verified labels JSONL")
    parser.add_argument("--limit", type=int, default=None, help="Only process first N (for testing)")
    args = parser.parse_args()

    client = Groq()  # reads GROQ_API_KEY from environment

    labels = load_jsonl(args.labels)
    transcripts = load_transcripts_by_id(args.transcripts)

    # Only transcripts flagged for at least one event need LLM verification
    to_process = []
    for l in labels:
        flagged_events = [e for e in EVENT_DEFINITIONS if l["labels"][e]["fired"]]
        if flagged_events:
            to_process.append((l["transcript_id"], flagged_events))

    if args.limit:
        to_process = to_process[: args.limit]

    # Resume support: skip transcript_ids already in the output file
    already_done = set()
    output_path = Path(args.output)
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            already_done.add(json.loads(line)["transcript_id"])
        print(f"Resuming: {len(already_done)} transcripts already verified.")

    remaining = [(tid, events) for tid, events in to_process if tid not in already_done]
    print(f"Total flagged: {len(to_process)} | already done: {len(already_done)} | "
          f"remaining: {len(remaining)}")
    est_minutes = len(remaining) / REQUESTS_PER_MINUTE
    print(f"Estimated time at {REQUESTS_PER_MINUTE} req/min: {est_minutes:.1f} minutes\n")

    with open(output_path, "a", encoding="utf-8") as f:
        for i, (transcript_id, candidate_events) in enumerate(remaining):
            transcript = transcripts[transcript_id]
            start = time.time()

            result = call_llm(client, transcript, candidate_events)
            record = {"transcript_id": transcript_id, "verification": result["results"]}
            f.write(json.dumps(record) + "\n")
            f.flush()

            if (i + 1) % 50 == 0:
                print(f"  [{i+1}/{len(remaining)}] verified")

            elapsed = time.time() - start
            if elapsed < SECONDS_BETWEEN_CALLS:
                time.sleep(SECONDS_BETWEEN_CALLS - elapsed)

    print(f"\nDone. Verified labels written to: {args.output}")


if __name__ == "__main__":
    main()