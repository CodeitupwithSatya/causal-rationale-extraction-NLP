
import argparse
import json
import random
from pathlib import Path


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--verified", required=True)
    parser.add_argument("--n_examples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    keyword_labels = {l["transcript_id"]: l for l in load_jsonl(args.labels)}
    verified = load_jsonl(args.verified)

    events = ["escalation", "refund", "churn"]
    keyword_true_count = {e: 0 for e in events}
    llm_confirmed_count = {e: 0 for e in events}
    overturned_examples = {e: [] for e in events}

    for v in verified:
        tid = v["transcript_id"]
        kw = keyword_labels[tid]["labels"]
        for result in v["verification"]:
            event = result["event"]
            if kw[event]["fired"]:
                keyword_true_count[event] += 1
                if result["occurred"]:
                    llm_confirmed_count[event] += 1
                else:
                    overturned_examples[event].append(
                        {
                            "transcript_id": tid,
                            "matched_keyword": kw[event]["evidence"][0]["matched_keyword"],
                            "matched_text": kw[event]["evidence"][0]["text"],
                            "llm_justification": result["justification"],
                        }
                    )

    print("=== Keyword vs LLM-verified counts ===\n")
    for e in events:
        kw_n = keyword_true_count[e]
        llm_n = llm_confirmed_count[e]
        if kw_n == 0:
            continue
        pct_overturned = 100 * (kw_n - llm_n) / kw_n
        print(f"{e}:")
        print(f"  keyword-flagged: {kw_n}")
        print(f"  LLM-confirmed:   {llm_n}")
        print(f"  overturned:      {kw_n - llm_n} ({pct_overturned:.1f}%)\n")

    print("=== Sample overturned examples (keyword said True, LLM said False) ===\n")
    for e in events:
        examples = overturned_examples[e]
        sample = random.sample(examples, min(args.n_examples, len(examples)))
        print(f"--- {e} ---")
        for ex in sample:
            print(f"  [{ex['transcript_id']}] matched '{ex['matched_keyword']}' in: "
                  f"\"{ex['matched_text'][:100]}...\"")
            print(f"    LLM: {ex['llm_justification']}")
        print()


if __name__ == "__main__":
    main()