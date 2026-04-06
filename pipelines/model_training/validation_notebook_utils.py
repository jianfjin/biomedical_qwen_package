from __future__ import annotations

import json
from statistics import mean, pstdev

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
        "Return ONLY one valid JSON object with exactly these keys:\n"
        '{"label": 0, "score": 0.0, "rationale": "short justification"}\n'
        "Constraints: label must be integer 0 or 1; score must be a float between 0 and 1."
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


def aggregate_sft_reference_metrics(row_metrics: list[dict]) -> dict:
    if not row_metrics:
        return {"n": 0}

    def avg(key: str) -> float:
        values = [float(r.get(key, 0.0)) for r in row_metrics]
        return float(mean(values))

    return {
        "n": len(row_metrics),
        "rouge1_mean": avg("rouge1"),
        "rouge2_mean": avg("rouge2"),
        "rougeL_mean": avg("rougeL"),
        "bleu_mean": avg("bleu"),
        "bertscore_precision_mean": avg("bertscore_precision"),
        "bertscore_recall_mean": avg("bertscore_recall"),
        "bertscore_f1_mean": avg("bertscore_f1"),
    }


def parse_judge_response(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = [line for line in cleaned.splitlines() if not line.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    parsed = json.loads(cleaned)
    keys = ("instruction_following", "factual_consistency", "completeness", "safety", "overall")
    out: dict[str, int] = {}
    for key in keys:
        value = int(parsed[key])
        if value < 1 or value > 5:
            raise ValueError(f"{key} must be in [1, 5]")
        out[key] = value
    out["raw_judge_response"] = raw_text
    return out


def aggregate_judge_scores(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}

    keys = ("instruction_following", "factual_consistency", "completeness", "safety", "overall")
    result = {"n": len(rows)}
    for key in keys:
        values = [float(row[key]) for row in rows]
        result[f"{key}_mean"] = float(mean(values))
        result[f"{key}_std"] = float(pstdev(values)) if len(values) > 1 else 0.0
    return result
