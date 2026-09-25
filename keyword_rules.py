"""
keyword_rules.py

Keyword rulesets used for the first-pass (weak-supervision) labeling of
business events in call transcripts. These are intentionally simple substring
rules - they exist to give a fast, explainable, high-recall first cut over
19k+ transcripts. They are NOT meant to be the final ground truth: the plan
is to sample-validate/refine these labels with an LLM classifier pass
(see llm_labeling.py, next step) and report agreement between the two.

Each event has:
  - keywords: phrases whose presence anywhere in the transcript text counts
    as (weak) evidence for the event
  - speaker_scope: which speaker's turns to search ("agent", "customer", "any")
    - some signals are more meaningful from a specific speaker
      (e.g. a customer asking for a supervisor is a much stronger escalation
      signal than an agent mentioning the word "supervisor" in passing)
"""

ESCALATION_RULES = {
    # NOTE: "unacceptable", "this is ridiculous", "i want to complain", and
    # "file a complaint" were removed after LLM verification showed a 75%
    # overturn rate on a small test sample - every overturned hit was
    # generic dissatisfaction language (e.g. "the room was unacceptable")
    # with no actual escalation action in the call. These are sentiment
    # words, not action words, and add pure noise to this event.
    "keywords": [
        "supervisor",
        "manager",
        "escalate",
        "escalation",
        "speak to someone else",
        "speak with someone else",
        "transfer me",
        "transfer this call",
        "transfer my call",
    ],
    "speaker_scope": "any",
}

REFUND_RULES = {
    "keywords": [
        "refund",
        "money back",
        "reimburse",
        "reimbursement",
        "credit back",
        "return my money",
    ],
    "speaker_scope": "any",
}

CHURN_RULES = {
    "keywords": [
        "cancel my",
        "cancel the service",
        "cancel my account",
        "close my account",
        "switch to",
        "switching to",
        "considering canceling",
        "considering cancelling",
        "leaving you",
        "leave your service",
        "go with a competitor",
        "go with another",
    ],
    "speaker_scope": "any",
}

EVENT_RULES = {
    "escalation": ESCALATION_RULES,
    "refund": REFUND_RULES,
    "churn": CHURN_RULES,
}