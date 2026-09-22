"""
keyword_rules.py
"""

ESCALATION_RULES = {
    "keywords": [
        "speak to a supervisor",
        "speak to a manager",
        "transfer me to a supervisor",
        "transfer me to a manager",
        "escalate this",
        "file a complaint",
        "unacceptable",
    ],
    "speaker_scope": "Customer", 
}

REFUND_RULES = {
    "keywords": [
        # Customer requests
        "i want a refund",
        "can i get my money back",
        "return my money",
        # Agent commitments
        "process a refund",
        "you'll be refunded",
        "issue a refund",
        "processed your refund"
    ],
    "speaker_scope": "any", 
}

CHURN_RULES = {
    "keywords": [
        "cancel my",
        "cancel the service",
        "close my account",
        "switching to",
        "go with a competitor",
        "leave your service",
        "considering canceling"
    ],
    "speaker_scope": "Customer", 
}

EVENT_RULES = {
    "escalation": ESCALATION_RULES,
    "refund": REFUND_RULES,
    "churn": CHURN_RULES,
}