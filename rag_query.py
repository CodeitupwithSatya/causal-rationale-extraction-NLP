"""
rag_query.py

The query-time pipeline for Task 1 (Query-Driven Evidence-Based Causal
Explanation). Given a natural-language query:

  1. Embed the query with the SAME model used to build the index
     (all-MiniLM-L6-v2) - a different model would put the query in an
     incompatible vector space.
  2. Optionally filter candidates by event label and/or intent BEFORE
     ranking, so "escalations in billing discussions" actually restricts to
     label_escalation=True AND intent-matching chunks, rather than just
     hoping semantic similarity happens to find them.
  3. Rank by cosine similarity (dot product of normalized vectors).
  4. Deduplicate: because chunks overlap 75% (window=4, stride=2), the raw
     top-N is usually 3-4 near-identical windows from the SAME call. Keep
     only the single best-scoring chunk per transcript_id, so the LLM sees
     evidence from several DIFFERENT calls, not repeats of one.
  5. Hand the deduplicated evidence to an LLM (Groq, openai/gpt-oss-120b -
     same model as the label verification step) with a strict grounding
     prompt: cite only the provided spans, no fabricated quotes, and
     explicitly separate correlation from causation.

Setup:
    pip install sentence-transformers faiss-cpu groq
    export GROQ_API_KEY="your-key-here"

Usage:
    python rag_query.py \
        --index data/faiss.index --meta data/chunk_metadata.json \
        --chunks data/chunks.jsonl \
        --query "Why are escalations happening on calls?" \
        --event escalation --top-k 6

    # Topic-scoped query, matching the problem statement's own example:
    python rag_query.py --index data/faiss.index --meta data/chunk_metadata.json \
        --chunks data/chunks.jsonl \
        --query "What conversational patterns lead to escalations in billing discussions?" \
        --event escalation --intent "Fee Complaints"
"""

import argparse
import json
from pathlib import Path

import faiss
import numpy as np
from groq import Groq
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"  # same model used in llm_verify_labels.py
CANDIDATE_POOL_SIZE = 40  # fetch this many before dedup when NO filters are active
# With event/intent filters, post-filtering the nearest 40 chunks would usually
# leave nothing (a narrow filter matches only a small slice of the 329k chunks),
# so search a much larger pool. A flat index makes this cheap.
FILTERED_POOL_SIZE = 5000

SYSTEM_PROMPT = """You are analyzing call-center transcripts to answer a \
business question about why certain outcomes (escalations, refunds, churn) \
happen. You are given TWO kinds of evidence:

1. CORPUS-LEVEL STATISTICAL EVIDENCE (if provided): a summary of patterns \
found by fitting models (logistic regression, random forest + SHAP) across \
many calls in this dataset. This tells you WHAT correlates with the event \
across a large sample - it is aggregate, not about any single call.
2. PER-CALL EVIDENCE SPANS: real excerpts from specific calls, each with a \
transcript ID and turn range. This shows SPECIFIC instances of the pattern.

Rules:
- Base your answer ONLY on the evidence provided. Do not invent details, \
quotes, calls, or statistics not shown to you.
- Combine both evidence types where possible: state the aggregate pattern, \
then point to specific calls that illustrate it.
- Every claim about a specific call must cite its transcript ID. Every claim \
about an aggregate pattern must be attributed to the statistical evidence, \
not presented as if it were your own general knowledge.
- Distinguish correlation from causation: state what you observe, and be \
explicit that this is a pattern found in a sample, not proof of a universal \
causal mechanism.
- If the evidence is thin, absent, or contradictory, say so rather than \
overstating confidence.

Respond with ONLY a JSON object in this exact shape:
{
  "answer": "<2-4 sentence direct answer to the query>",
  "contributing_factors": [
    {"factor": "<short name>", "explanation": "<1-2 sentences>", "supporting_transcript_ids": ["<id>", ...], "statistical_support": "<cite the stat evidence if this factor appears there, else empty string>"}
  ],
  "evidence": [
    {"transcript_id": "<id>", "turn_range": "<start>-<end>", "relevance": "<1 sentence: why this span matters>"}
  ],
  "confidence": "<low|medium|high, based on amount and consistency of evidence>",
  "caveat": "<1 sentence on correlation-vs-causation / sample limitations>"
}
"""


def load_metadata(path: str) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_chunk_text_lookup(chunks_path: str) -> dict:
    lookup = {}
    for line in Path(chunks_path).read_text(encoding="utf-8").splitlines():
        chunk = json.loads(line)
        lookup[chunk["chunk_id"]] = chunk["text"]
    return lookup


def embed_query(model: SentenceTransformer, query: str) -> np.ndarray:
    vector = model.encode([query])
    vector = np.ascontiguousarray(vector.astype("float32"))
    faiss.normalize_L2(vector)
    return vector


def search_and_filter(
    index: faiss.Index,
    metadata: list[dict],
    query_vector: np.ndarray,
    event: str | None,
    intent: str | None,
    top_k: int,
) -> list[dict]:
    pool_size = FILTERED_POOL_SIZE if (event or intent) else CANDIDATE_POOL_SIZE
    scores, ids = index.search(query_vector, min(pool_size, index.ntotal))

    candidates = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue
        meta = metadata[idx]
        if event and not meta.get(f"label_{event}", False):
            continue
        if intent and meta.get("intent") != intent:
            continue
        candidates.append({**meta, "score": float(score)})

    # Deduplicate: keep only the best-scoring chunk per transcript_id, since
    # overlapping windows from the same call otherwise dominate the results.
    best_per_transcript: dict[str, dict] = {}
    for c in candidates:
        tid = c["transcript_id"]
        if tid not in best_per_transcript or c["score"] > best_per_transcript[tid]["score"]:
            best_per_transcript[tid] = c

    deduped = sorted(best_per_transcript.values(), key=lambda c: c["score"], reverse=True)
    return deduped[:top_k]


def load_stats_summary(stats_path: str | None, event: str | None) -> str | None:
    if not stats_path or not event:
        return None
    stats = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    event_result = stats.get("events", {}).get(event)
    if not event_result or event_result.get("skipped"):
        return None
    return event_result["summary_text"]


def build_user_prompt(query: str, results: list[dict], text_lookup: dict, stats_summary: str | None) -> str:
    evidence_blocks = []
    for r in results:
        text = text_lookup.get(r["chunk_id"], "[text unavailable]")
        evidence_blocks.append(
            f"--- Evidence: transcript_id={r['transcript_id']} "
            f"turns={r['start_turn']}-{r['end_turn']} intent={r['intent']} "
            f"(similarity={r['score']:.3f}) ---\n{text}"
        )
    evidence_text = "\n\n".join(evidence_blocks)

    stats_block = ""
    if stats_summary:
        stats_block = f"CORPUS-LEVEL STATISTICAL EVIDENCE:\n{stats_summary}\n\n"

    return f"""Query: {query}

{stats_block}PER-CALL EVIDENCE SPANS:

{evidence_text}

Answer the query using only the evidence above, following the required JSON format."""


def call_llm(client: Groq, query: str, results: list[dict], text_lookup: dict, stats_summary: str | None) -> dict:
    user_prompt = build_user_prompt(query, results, text_lookup, stats_summary)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def print_result(result: dict):
    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(result["answer"])

    print("\nCONTRIBUTING FACTORS:")
    for f in result.get("contributing_factors", []):
        ids = ", ".join(f.get("supporting_transcript_ids", []))
        print(f"  - {f['factor']}: {f['explanation']} [calls: {ids}]")
        if f.get("statistical_support"):
            print(f"      statistical support: {f['statistical_support']}")

    print("\nEVIDENCE CITED:")
    for e in result.get("evidence", []):
        print(f"  - [{e['transcript_id']} turns {e['turn_range']}] {e['relevance']}")

    print(f"\nConfidence: {result.get('confidence', 'n/a')}")
    print(f"Caveat: {result.get('caveat', 'n/a')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--event", choices=["escalation", "refund", "churn"], default=None)
    parser.add_argument("--intent", default=None)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--stats", default=None,
                         help="Optional path to pattern_mining.py --output JSON, "
                              "for corpus-level statistical evidence in the answer")
    args = parser.parse_args()

    print("Loading index, metadata, and chunk text...")
    index = faiss.read_index(args.index)
    metadata = load_metadata(args.meta)
    text_lookup = load_chunk_text_lookup(args.chunks)
    stats_summary = load_stats_summary(args.stats, args.event)
    if args.stats and not stats_summary:
        print("NOTE: --stats provided but no usable summary found for this event "
              "(missing from file, or --event not set) - proceeding with retrieval evidence only.")

    print("Loading embedding model...")
    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    query_vector = embed_query(embed_model, args.query)
    results = search_and_filter(index, metadata, query_vector, args.event, args.intent, args.top_k)

    if not results:
        print("No matching evidence found - try loosening --event/--intent filters.")
        return

    print(f"Found {len(results)} distinct calls as evidence (deduplicated). Querying LLM...")
    client = Groq()
    result = call_llm(client, args.query, results, text_lookup, stats_summary)
    print_result(result)


if __name__ == "__main__":
    main()