from __future__ import annotations

import json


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
