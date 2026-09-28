"""
conversational_query.py

Task 2 - Conversational Follow-Up and Contextual Response Generation.

Each CLI invocation is a fresh process, so conversation state (prior
queries/answers/filters) is persisted to a small JSON "session file" between
turns - pass the SAME --session path across a conversation to keep context.

Approach: query rewriting (a.k.a. "condense question" - the standard
technique in conversational RAG). A follow-up like "why does that happen?"
or "what about billing instead?" is not retrievable on its own - it depends
on what was asked before. So before running retrieval:

  1. If session history exists, send the follow-up + recent history to the
     LLM and ask it to rewrite the follow-up into a fully self-contained,
     standalone query (resolving pronouns/references).
  2. Run the EXACT SAME retrieval pipeline as rag_query.py on the rewritten
     query - no new retrieval logic needed.
  3. Pass the previous turn's answer as light context to the final synthesis
     call, so the model can build on it ("expand on the apology-count
     finding") rather than starting from scratch or repeating itself
     verbatim.
  4. --event/--intent filters carry forward from the previous turn if not
     explicitly given again, since a follow-up usually stays on the same
     topic unless it says otherwise.

Usage:
    # First turn - same as rag_query.py, but pass --session to start persisting
    python conversational_query.py --session sessions/demo.json \
        --index data/faiss.index --meta data/chunk_metadata.json --chunks data/chunks.jsonl \
        --query "Why are escalations happening on hotel cleanliness calls?" --event escalation

    # Follow-up - same --session, no need to repeat --event/--intent if unchanged
    python conversational_query.py --session sessions/demo.json \
        --index data/faiss.index --meta data/chunk_metadata.json --chunks data/chunks.jsonl \
        --query "Can you give me more examples of that?"

    # Follow-up that changes topic - override --event/--intent explicitly
    python conversational_query.py --session sessions/demo.json \
        --index data/faiss.index --meta data/chunk_metadata.json --chunks data/chunks.jsonl \
        --query "What about churn instead?" --event churn
"""

import argparse
import json
from pathlib import Path

import faiss
from groq import Groq
from sentence_transformers import SentenceTransformer

from rag_query import (
    EMBEDDING_MODEL,
    LLM_MODEL,
    embed_query,
    load_chunk_text_lookup,
    load_metadata,
    load_stats_summary,
    print_result,
    search_and_filter,
)

REWRITE_SYSTEM_PROMPT = """You rewrite a follow-up question into a fully \
self-contained, standalone query by resolving pronouns and implicit \
references using the conversation history provided. The rewritten query \
must make sense with NO prior context - someone reading only your output \
should understand exactly what is being asked.

If the follow-up is already fully self-contained (e.g. it introduces a \
completely new topic with no references to prior turns), return it \
unchanged.

Output ONLY the rewritten query text. No explanation, no quotes, no JSON."""

CONVERSATIONAL_SYSTEM_PROMPT = """You are analyzing call-center transcripts \
to answer a business question about why certain outcomes (escalations, \
refunds, churn) happen, as part of an ONGOING conversation. You are given:

1. The PREVIOUS ANSWER you gave, for context - if this follow-up asks you to \
expand on, clarify, or dig deeper into something from it, build on it rather \
than repeating it verbatim or starting over.
2. CORPUS-LEVEL STATISTICAL EVIDENCE (if provided): aggregate patterns found \
across many calls.
3. PER-CALL EVIDENCE SPANS: real excerpts from specific calls, each with a \
transcript ID and turn range.

Rules:
- Base your answer ONLY on the evidence provided. Do not invent details, \
quotes, calls, or statistics not shown to you.
- Prefer NEW evidence spans over ones already cited in the previous answer, \
unless the follow-up specifically asks to revisit a previously-cited call.
- Every claim about a specific call must cite its transcript ID. Every claim \
about an aggregate pattern must be attributed to the statistical evidence.
- Distinguish correlation from causation.
- If the evidence is thin, absent, or contradictory, say so.

Respond with ONLY a JSON object in this exact shape:
{
  "answer": "<2-4 sentence direct answer to the follow-up, building on context appropriately>",
  "contributing_factors": [
    {"factor": "<short name>", "explanation": "<1-2 sentences>", "supporting_transcript_ids": ["<id>", ...], "statistical_support": "<or empty string>"}
  ],
  "evidence": [
    {"transcript_id": "<id>", "turn_range": "<start>-<end>", "relevance": "<1 sentence>"}
  ],
  "confidence": "<low|medium|high>",
  "caveat": "<1 sentence on correlation-vs-causation / sample limitations>"
}
"""


def load_session(path: str) -> dict:
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"turns": []}


def save_session(path: str, session: dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(session, indent=2), encoding="utf-8")


def format_history(session: dict, max_turns: int = 3) -> str:
    """Recent turns only - full history isn't needed to resolve references,
    and keeping it short keeps the rewrite call fast and cheap."""
    recent = session["turns"][-max_turns:]
    blocks = []
    for i, turn in enumerate(recent):
        blocks.append(f"Q{i+1}: {turn['standalone_query']}")
        blocks.append(f"A{i+1} (summary): {turn['answer']['answer']}")
    return "\n".join(blocks)


def rewrite_query(client: Groq, session: dict, follow_up: str) -> str:
    if not session["turns"]:
        return follow_up  # first turn - nothing to resolve against

    history_text = format_history(session)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Conversation history:\n{history_text}\n\nFollow-up: {follow_up}"},
        ],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def build_conversational_prompt(query: str, results: list[dict], text_lookup: dict,
                                 stats_summary: str | None, previous_answer: dict | None) -> str:
    evidence_blocks = []
    for r in results:
        text = text_lookup.get(r["chunk_id"], "[text unavailable]")
        evidence_blocks.append(
            f"--- Evidence: transcript_id={r['transcript_id']} "
            f"turns={r['start_turn']}-{r['end_turn']} intent={r['intent']} "
            f"(similarity={r['score']:.3f}) ---\n{text}"
        )
    evidence_text = "\n\n".join(evidence_blocks)

    prev_block = ""
    if previous_answer:
        prev_block = f"PREVIOUS ANSWER (for context):\n{json.dumps(previous_answer, indent=2)}\n\n"

    stats_block = f"CORPUS-LEVEL STATISTICAL EVIDENCE:\n{stats_summary}\n\n" if stats_summary else ""

    return (
        f"{prev_block}Current query: {query}\n\n"
        f"{stats_block}PER-CALL EVIDENCE SPANS:\n\n{evidence_text}\n\n"
        f"Answer the current query using only the evidence above, following the required JSON format."
    )


def call_conversational_llm(client: Groq, query: str, results: list[dict], text_lookup: dict,
                             stats_summary: str | None, previous_answer: dict | None) -> dict:
    user_prompt = build_conversational_prompt(query, results, text_lookup, stats_summary, previous_answer)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": CONVERSATIONAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="Path to session JSON file (created if new)")
    parser.add_argument("--index", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--event", choices=["escalation", "refund", "churn"], default=None)
    parser.add_argument("--intent", default=None)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--stats", default=None)
    args = parser.parse_args()

    session = load_session(args.session)
    client = Groq()

    # Rewrite the follow-up into a standalone query using conversation history.
    standalone_query = rewrite_query(client, session, args.query)
    if standalone_query != args.query:
        print(f"Rewrote follow-up:\n  original:   {args.query}\n  standalone: {standalone_query}\n")

    # Carry forward filters from the previous turn unless explicitly overridden.
    last_turn = session["turns"][-1] if session["turns"] else None
    event = args.event if args.event is not None else (last_turn["event"] if last_turn else None)
    intent = args.intent if args.intent is not None else (last_turn["intent"] if last_turn else None)

    print("Loading index, metadata, and chunk text...")
    index = faiss.read_index(args.index)
    metadata = load_metadata(args.meta)
    text_lookup = load_chunk_text_lookup(args.chunks)
    stats_summary = load_stats_summary(args.stats, event)

    print("Loading embedding model...")
    embed_model = SentenceTransformer(EMBEDDING_MODEL)
    query_vector = embed_query(embed_model, standalone_query)
    results = search_and_filter(index, metadata, query_vector, event, intent, args.top_k)

    if not results:
        print("No matching evidence found - try loosening --event/--intent filters.")
        return

    previous_answer = last_turn["answer"] if last_turn else None
    print(f"Found {len(results)} distinct calls as evidence. Querying LLM...")
    result = call_conversational_llm(client, standalone_query, results, text_lookup, stats_summary, previous_answer)
    print_result(result)

    session["turns"].append({
        "query": args.query,
        "standalone_query": standalone_query,
        "event": event,
        "intent": intent,
        "answer": result,
        "evidence_transcript_ids": [r["transcript_id"] for r in results],
    })
    save_session(args.session, session)
    print(f"\n(session saved to {args.session}, {len(session['turns'])} turn(s) so far)")


if __name__ == "__main__":
    main()