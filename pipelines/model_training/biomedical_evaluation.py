"""
Biomedical evaluation utilities:
1) PubMedQA evaluation (yes / no / maybe)
2) Trial-success classification evaluation (binary)

Example usage:
python biomedical_evaluation.py \
    --task pubmedqa \
    --predictions pubmedqa_predictions.jsonl \
    --labels pubmedqa_labels.jsonl

python biomedical_evaluation.py \
    --task trial_success \
    --predictions trial_predictions.csv \
    --labels trial_labels.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
)

PUBMEDQA_LABELS = {"yes", "no", "maybe"}


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {e}") from e
    return rows


def load_csv(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def normalize_pubmedqa_answer(text: str) -> str:
    text = text.strip().lower()
    for label in ("yes", "no", "maybe"):
        if re.search(rf"\b{label}\b", text):
            return label
    return text


def evaluate_pubmedqa(pred_rows: List[dict], label_rows: List[dict]) -> Dict[str, float]:
    pred_map = {str(r["id"]): normalize_pubmedqa_answer(str(r["prediction"])) for r in pred_rows}
    gold_map = {str(r["id"]): normalize_pubmedqa_answer(str(r["label"])) for r in label_rows}

    common_ids = sorted(set(pred_map) & set(gold_map))
    if not common_ids:
        raise ValueError("No overlapping ids between predictions and labels.")

    y_true = [gold_map[i] for i in common_ids]
    y_pred = [pred_map[i] for i in common_ids]

    unknown = [p for p in y_pred if p not in PUBMEDQA_LABELS]
    if unknown:
        raise ValueError(f"Found invalid PubMedQA predictions: {unknown[:5]}")

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=["yes", "no", "maybe"], average="macro", zero_division=0
    )

    return {
        "n": len(common_ids),
        "accuracy": acc,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
    }


def evaluate_trial_success(pred_rows: List[dict], label_rows: List[dict]) -> Dict[str, float]:
    pred_map = {str(r["id"]): r for r in pred_rows}
    gold_map = {str(r["id"]): r for r in label_rows}

    common_ids = sorted(set(pred_map) & set(gold_map))
    if not common_ids:
        raise ValueError("No overlapping ids between predictions and labels.")

    y_true = []
    y_pred = []
    y_score = []

    for i in common_ids:
        gold = int(float(gold_map[i]["label"]))
        pred_label = int(float(pred_map[i]["prediction"]))
        score = float(pred_map[i].get("score", pred_label))
        y_true.append(gold)
        y_pred.append(pred_label)
        y_score.append(score)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    metrics = {
        "n": len(common_ids),
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier": brier_score_loss(y_true, y_score),
    }

    if len(set(y_true)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
        metrics["pr_auc"] = average_precision_score(y_true, y_score)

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["pubmedqa", "trial_success"], required=True)
    parser.add_argument("--predictions", required=True, help="Path to JSONL or CSV predictions.")
    parser.add_argument("--labels", required=True, help="Path to JSONL or CSV labels.")
    args = parser.parse_args()

    pred_path = Path(args.predictions)
    label_path = Path(args.labels)

    pred_rows = load_jsonl(pred_path) if pred_path.suffix.lower() == ".jsonl" else load_csv(pred_path)
    label_rows = load_jsonl(label_path) if label_path.suffix.lower() == ".jsonl" else load_csv(label_path)

    if args.task == "pubmedqa":
        metrics = evaluate_pubmedqa(pred_rows, label_rows)
    else:
        metrics = evaluate_trial_success(pred_rows, label_rows)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
