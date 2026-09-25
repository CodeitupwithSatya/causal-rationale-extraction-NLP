"""
pattern_mining.py

The "global evidence" layer: for each business event (escalation/refund/
churn), fits two models against the structured conversational-dynamics
features (from feature_extractor.py) and reports feature importance from
both:

  1. Logistic Regression (standardized features) - interpretable, signed
     coefficients / odds ratios, assumes roughly linear effects.
  2. Random Forest + SHAP - captures non-linear effects/interactions LR
     would miss.

Reporting BOTH matters: where they agree, that's a robust pattern worth
citing with confidence in the causal explanation. Where they disagree, the
relationship is probably non-linear or driven by interactions - worth
flagging rather than papering over with just one method's numbers.

Intent (call topic) is deliberately NOT one of the model's input features by
default - including it would make results partly circular (e.g. the
"Churn Prediction" intent trivially correlates with the churn label; that's
not an interesting behavioral pattern). Instead, use --intent-filter to run
this analysis on a SPECIFIC topic subset, which is exactly what queries like
"what patterns lead to escalations in billing discussions" need.

Also reports 5-fold cross-validated ROC-AUC for both models, so you have an
honest number for "how predictive are conversational dynamics ALONE" - if
this is only ~0.55-0.6, that's a real and reportable finding: it means
retrieval/LLM-read evidence is doing most of the causal work, and structured
features are a supporting signal, not the whole story.

Usage:
    pip install scikit-learn shap

    python pattern_mining.py --features features.jsonl --event escalation

    # Topic-scoped analysis (e.g. matches an intent value from your dataset)
    python pattern_mining.py --features features.jsonl --event escalation \
        --intent-filter "Delay Management"

    # All three events at once
    python pattern_mining.py --features features.jsonl --event all
"""

import argparse
import json
from pathlib import Path

import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "num_turns",
    "num_agent_turns",
    "num_customer_turns",
    "customer_turn_ratio",
    "avg_agent_turn_len_words",
    "avg_customer_turn_len_words",
    "repetition_phrase_count",
    "repeated_customer_turns",
    "customer_question_count",
    "agent_apology_count",
    "sentiment_first",
    "sentiment_last",
    "sentiment_mean",
    "sentiment_min",
    "sentiment_volatility",
    "sentiment_slope",
    "negative_customer_turn_count",
]

EVENTS = ["escalation", "refund", "churn"]


def load_features(path: str, intent_filter: str | None) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    if intent_filter:
        before = len(rows)
        rows = [r for r in rows if r.get("intent") == intent_filter]
        print(f"Intent filter '{intent_filter}': {len(rows)}/{before} transcripts match")
        if not rows:
            raise ValueError(
                f"No transcripts matched intent '{intent_filter}'. "
                "Check the exact spelling against your dataset's intent values."
            )
    return rows


def build_matrix(rows: list[dict], event: str) -> tuple[np.ndarray, np.ndarray]:
    X = np.array([[r[col] for col in FEATURE_COLUMNS] for r in rows], dtype=float)
    y = np.array([1 if r[f"label_{event}"] else 0 for r in rows], dtype=int)
    return X, y


def run_logistic_regression(X: np.ndarray, y: np.ndarray) -> list[tuple[str, float, float]]:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(class_weight="balanced", max_iter=2000)
    model.fit(X_scaled, y)

    results = []
    for name, coef in zip(FEATURE_COLUMNS, model.coef_[0]):
        odds_ratio = float(np.exp(coef))
        results.append((name, float(coef), odds_ratio))
    results.sort(key=lambda r: abs(r[1]), reverse=True)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    auc_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring="roc_auc")
    return results, auc_scores


def run_random_forest_shap(X: np.ndarray, y: np.ndarray, shap_sample_size: int = 2000) -> list[tuple[str, float]]:
    model = RandomForestClassifier(
        n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1, max_depth=12
    )
    model.fit(X, y)

    # SHAP importance only needs a representative sample - computing it over
    # the full corpus (19k+ rows) is unnecessarily slow and gives the same
    # answer as a few thousand rows would.
    rng = np.random.default_rng(42)
    if len(X) > shap_sample_size:
        idx = rng.choice(len(X), size=shap_sample_size, replace=False)
        X_shap = X[idx]
    else:
        X_shap = X

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_shap, check_additivity=False)
    # shap_values shape for binary RF: (n_samples, n_features, 2) or (n_samples, n_features)
    # depending on shap version - handle both, taking the positive class.
    if isinstance(shap_values, list):
        values_for_positive_class = shap_values[1]
    elif shap_values.ndim == 3:
        values_for_positive_class = shap_values[:, :, 1]
    else:
        values_for_positive_class = shap_values

    mean_abs_shap = np.abs(values_for_positive_class).mean(axis=0)
    results = list(zip(FEATURE_COLUMNS, mean_abs_shap.tolist()))
    results.sort(key=lambda r: r[1], reverse=True)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    auc_scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    return results, auc_scores


def analyze_event(rows: list[dict], event: str):
    X, y = build_matrix(rows, event)
    positive_rate = y.mean()
    print(f"\n{'='*60}")
    print(f"EVENT: {event}  (n={len(y)}, positive rate={positive_rate:.1%})")
    print(f"{'='*60}")

    if y.sum() < 10 or (len(y) - y.sum()) < 10:
        print("Too few positive/negative examples in this subset to model reliably. Skipping.")
        return

    lr_results, lr_auc = run_logistic_regression(X, y)
    rf_results, rf_auc = run_random_forest_shap(X, y)

    print(f"\nLogistic Regression - 5-fold CV ROC-AUC: {lr_auc.mean():.3f} (+/- {lr_auc.std():.3f})")
    print("Top features (standardized coefficient, odds ratio):")
    for name, coef, odds_ratio in lr_results[:8]:
        direction = "increases" if coef > 0 else "decreases"
        print(f"  {name:32s} coef={coef:+.3f}  odds_ratio={odds_ratio:.2f}  ({direction} odds)")

    print(f"\nRandom Forest + SHAP - 5-fold CV ROC-AUC: {rf_auc.mean():.3f} (+/- {rf_auc.std():.3f})")
    print("Top features (mean |SHAP value|):")
    for name, importance in rf_results[:8]:
        print(f"  {name:32s} mean|SHAP|={importance:.4f}")

    lr_top5 = {name for name, _, _ in lr_results[:5]}
    rf_top5 = {name for name, _ in rf_results[:5]}
    agreement = lr_top5 & rf_top5
    print(f"\nAgreement in top-5 features between methods: {sorted(agreement)}")
    if len(agreement) <= 1:
        print("  -> Low agreement: the pattern here is likely non-linear/interaction-driven, "
              "or the signal is weak. Report both sets rather than picking one.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True)
    parser.add_argument("--event", required=True, choices=EVENTS + ["all"])
    parser.add_argument("--intent-filter", default=None, help="Restrict to one intent category")
    args = parser.parse_args()

    rows = load_features(args.features, args.intent_filter)
    events_to_run = EVENTS if args.event == "all" else [args.event]

    for event in events_to_run:
        analyze_event(rows, event)


if __name__ == "__main__":
    main()