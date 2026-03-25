from __future__ import annotations

import json

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

def build_trial_prompt(row: dict) -> str:
    return (
        "Classify trial success.\n\n"
        f"Trial ID: {row.get('trial_id', '')}\n"
        f"Phase: {row.get('phase', '')}\n"
        f"Disease: {row.get('disease', '')}\n"
        f"Intervention: {row.get('intervention', '')}\n"
        f"Summary: {row.get('summary', '')}\n\n"
        'Return JSON with fields: {"label": 0|1, "score": 0..1, "rationale": "..."}'
    )


def parse_trial_prediction(raw_text: str) -> dict:
    parsed = json.loads(raw_text)
    label = int(parsed["label"])
    score = float(parsed["score"])
    if label not in (0, 1):
        raise ValueError("label must be 0 or 1")
    score = max(0.0, min(1.0, score))
    return {
        "label": label,
        "score": score,
        "rationale": str(parsed.get("rationale", "")),
        "raw_prediction": raw_text,
    }


def compute_trial_metrics(y_true, y_pred, y_score) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    metrics = {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "brier": float(brier_score_loss(y_true, y_score)),
    }

    if len(set(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_score))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics.update(
        {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        }
    )
    return metrics
