#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

EVIDENCE_INSTRUCTION = "Assess the evidence strength of this clinical trial using only the provided trial record."
SUPPORTED_LABELS = ("low", "moderate", "uncertain")
EVIDENCE_LABEL_RE = re.compile(r"^\s*Evidence strength:\s*([^\r\n]+)", flags=re.IGNORECASE)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebalance CTIS SFT evidence-strength rows.")
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=Path("data/dataset/euclinicaltrials/sft_train.jsonl"),
        help="Input SFT training JSONL file.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path("data/dataset/euclinicaltrials/sft_train_rebalanced.jsonl"),
        help="Output rebalanced SFT training JSONL file.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("data/dataset/euclinicaltrials/sft_rebalance_manifest.json"),
        help="Output rebalance manifest JSON.",
    )
    parser.add_argument("--target-low", type=float, default=0.25)
    parser.add_argument("--target-moderate", type=float, default=0.35)
    parser.add_argument("--target-uncertain", type=float, default=0.40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def validate_target_ratios(*, target_low: float, target_moderate: float, target_uncertain: float) -> None:
    targets = {
        "low": target_low,
        "moderate": target_moderate,
        "uncertain": target_uncertain,
    }
    for label, value in targets.items():
        if value < 0:
            raise ValueError(f"Target ratio for {label} must be >= 0.")
    total = sum(targets.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Target ratios must sum to 1.0, got {total:.6f}.")


def validate_row_schema(row: object, line_no: int) -> dict[str, str]:
    if not isinstance(row, dict):
        raise ValueError(f"Line {line_no}: JSON row must be an object.")
    required = ("instruction", "input", "output")
    missing = [key for key in required if key not in row]
    if missing:
        raise ValueError(f"Line {line_no}: missing required keys: {', '.join(missing)}.")
    validated: dict[str, str] = {}
    for key in required:
        value = row[key]
        if not isinstance(value, str):
            raise ValueError(f"Line {line_no}: key '{key}' must be a string.")
        validated[key] = value
    return validated


def load_jsonl_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {path}")
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_no}: invalid JSON ({exc.msg}).") from exc
            rows.append(validate_row_schema(parsed, line_no))
    if not rows:
        raise ValueError(f"Input JSONL has no non-empty rows: {path}")
    return rows


def extract_evidence_label(output: str) -> str:
    match = EVIDENCE_LABEL_RE.search(output)
    if not match:
        raise ValueError("Missing evidence label line. Expected 'Evidence strength: <label>'.")
    label = match.group(1).strip().lower()
    if label not in SUPPORTED_LABELS:
        raise ValueError(f"Unsupported evidence label: {label}. Expected one of: {', '.join(SUPPORTED_LABELS)}.")
    return label


def partition_rows(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    fixed_rows: list[dict[str, str]] = []
    evidence_rows: list[dict[str, str]] = []
    for row in rows:
        if row["instruction"] == EVIDENCE_INSTRUCTION:
            evidence_rows.append(row)
        else:
            fixed_rows.append(row)
    return fixed_rows, evidence_rows


def _compute_target_counts(
    *,
    before_counts: dict[str, int],
    target_ratios: dict[str, float],
) -> dict[str, int]:
    limiting_total = min(
        before_counts[label] / target_ratios[label]
        for label in SUPPORTED_LABELS
        if target_ratios[label] > 0
    )
    total_target = int(limiting_total)
    if total_target <= 0:
        raise ValueError("Target total evidence rows computed to zero; check label counts and target ratios.")

    counts: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for label in SUPPORTED_LABELS:
        ratio = target_ratios[label]
        raw = total_target * ratio
        base = int(raw)
        capped = min(base, before_counts[label])
        counts[label] = capped
        remainders.append((raw - base, label))

    assigned = sum(counts.values())
    remaining = total_target - assigned
    if remaining > 0:
        # Largest remainder method with capacity checks.
        for _, label in sorted(remainders, key=lambda item: item[0], reverse=True):
            if remaining == 0:
                break
            capacity = before_counts[label] - counts[label]
            if capacity <= 0:
                continue
            take = min(capacity, remaining)
            counts[label] += take
            remaining -= take

    return counts


def select_rebalanced_evidence_rows(
    evidence_rows: list[dict[str, str]],
    *,
    target_low: float,
    target_moderate: float,
    target_uncertain: float,
    seed: int,
) -> tuple[list[dict[str, str]], dict[str, object]]:
    if not evidence_rows:
        raise ValueError("No evidence rows found for rebalancing.")

    target_ratios = {
        "low": target_low,
        "moderate": target_moderate,
        "uncertain": target_uncertain,
    }
    validate_target_ratios(
        target_low=target_ratios["low"],
        target_moderate=target_ratios["moderate"],
        target_uncertain=target_ratios["uncertain"],
    )

    rows_by_label: dict[str, list[dict[str, str]]] = {label: [] for label in SUPPORTED_LABELS}
    for row in evidence_rows:
        label = extract_evidence_label(row["output"])
        rows_by_label[label].append(row)

    before_counts = {label: len(rows_by_label[label]) for label in SUPPORTED_LABELS}
    for label in SUPPORTED_LABELS:
        if target_ratios[label] > 0 and before_counts[label] == 0:
            raise ValueError(
                f"Cannot rebalance with target ratio for '{label}' > 0 because no rows with label '{label}' exist."
            )

    target_counts = _compute_target_counts(before_counts=before_counts, target_ratios=target_ratios)

    rng = random.Random(seed)
    selected_ids: set[int] = set()
    for label in SUPPORTED_LABELS:
        rows = rows_by_label[label]
        k = target_counts[label]
        if k > len(rows):
            raise ValueError(f"Target count for '{label}' exceeds available rows.")
        if k == len(rows):
            chosen = rows
        else:
            chosen = rng.sample(rows, k)
        selected_ids.update(id(row) for row in chosen)

    selected_rows = [row for row in evidence_rows if id(row) in selected_ids]
    after_counts = {label: 0 for label in SUPPORTED_LABELS}
    for row in selected_rows:
        after_counts[extract_evidence_label(row["output"])] += 1

    metadata: dict[str, object] = {
        "before_counts": before_counts,
        "after_counts": after_counts,
        "target_ratios": target_ratios,
        "target_counts": target_counts,
        "dropped_counts": {
            label: before_counts[label] - after_counts[label]
            for label in SUPPORTED_LABELS
        },
        "selected_evidence_rows": len(selected_rows),
        "input_evidence_rows": len(evidence_rows),
    }
    return selected_rows, metadata


def build_rebalanced_rows(
    all_rows: list[dict[str, str]],
    selected_evidence_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    selected_ids = {id(row) for row in selected_evidence_rows}
    out: list[dict[str, str]] = []
    for row in all_rows:
        if row["instruction"] != EVIDENCE_INSTRUCTION or id(row) in selected_ids:
            out.append(row)
    return out


def write_jsonl_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_manifest(path: Path, manifest: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def preflight_outputs(*, output_jsonl: Path, manifest_path: Path, overwrite: bool) -> None:
    existing = [path for path in (output_jsonl, manifest_path) if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Output files already exist. Pass --overwrite to replace them. "
            + ", ".join(str(path) for path in existing)
        )


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        validate_target_ratios(
            target_low=args.target_low,
            target_moderate=args.target_moderate,
            target_uncertain=args.target_uncertain,
        )
        preflight_outputs(
            output_jsonl=args.output_jsonl,
            manifest_path=args.manifest_path,
            overwrite=args.overwrite,
        )

        rows = load_jsonl_rows(args.input_jsonl)
        fixed_rows, evidence_rows = partition_rows(rows)
        selected_evidence_rows, stats = select_rebalanced_evidence_rows(
            evidence_rows,
            target_low=args.target_low,
            target_moderate=args.target_moderate,
            target_uncertain=args.target_uncertain,
            seed=args.seed,
        )
        out_rows = build_rebalanced_rows(rows, selected_evidence_rows)
        write_jsonl_rows(args.output_jsonl, out_rows)

        manifest = {
            "input_jsonl": str(args.input_jsonl),
            "output_jsonl": str(args.output_jsonl),
            "manifest_path": str(args.manifest_path),
            "seed": args.seed,
            "target_ratios": {
                "low": args.target_low,
                "moderate": args.target_moderate,
                "uncertain": args.target_uncertain,
            },
            "total_rows_before": len(rows),
            "total_rows_after": len(out_rows),
            "non_evidence_rows_before": len(fixed_rows),
            "non_evidence_rows_after": len([row for row in out_rows if row["instruction"] != EVIDENCE_INSTRUCTION]),
            "before_counts": stats["before_counts"],
            "after_counts": stats["after_counts"],
            "target_counts": stats["target_counts"],
            "dropped_counts": stats["dropped_counts"],
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_manifest(args.manifest_path, manifest)
        return 0
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover
        print(f"Rebalance failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
