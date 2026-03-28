#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

EVIDENCE_INSTRUCTION = "Assess the evidence strength of this clinical trial using only the provided trial record."
SUPPORTED_LABELS = ("low", "moderate", "uncertain")
EVIDENCE_LABEL_RE = re.compile(r"^\s*Evidence strength:\s*([^\r\n]+)", flags=re.IGNORECASE)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebalance AACT SFT evidence-strength rows.")
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=Path("data/dataset/clinicaltrials/sft_train.jsonl"),
        help="Input SFT training JSONL file.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path("data/dataset/clinicaltrials/sft_train_rebalanced.jsonl"),
        help="Output rebalanced SFT training JSONL file.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("data/dataset/clinicaltrials/sft_rebalance_manifest.json"),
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
    active_labels = [
        label
        for label in SUPPORTED_LABELS
        if target_ratios[label] > 0 and before_counts[label] > 0
    ]
    if not active_labels:
        raise ValueError("No evidence labels are available to rebalance.")

    active_target_sum = sum(target_ratios[label] for label in active_labels)
    normalized_ratios = {
        label: (target_ratios[label] / active_target_sum if label in active_labels else 0.0)
        for label in SUPPORTED_LABELS
    }

    limiting_total = min(
        before_counts[label] / normalized_ratios[label]
        for label in active_labels
    )
    total_target = int(limiting_total)
    if total_target <= 0:
        raise ValueError("Target total evidence rows computed to zero; check label counts and target ratios.")

    counts: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for label in SUPPORTED_LABELS:
        ratio = normalized_ratios[label]
        raw = total_target * ratio
        base = int(raw)
        capped = min(base, before_counts[label])
        counts[label] = capped
        remainders.append((raw - base, label))

    assigned = sum(counts.values())
    remaining = total_target - assigned
    if remaining > 0:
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
        rows_by_label[extract_evidence_label(row["output"])].append(row)

    before_counts = {label: len(rows_by_label[label]) for label in SUPPORTED_LABELS}

    target_counts = _compute_target_counts(before_counts=before_counts, target_ratios=target_ratios)
    selected_rows: list[dict[str, str]] = []
    for label in SUPPORTED_LABELS:
        rows = rows_by_label[label]
        k = target_counts[label]
        if k == len(rows):
            selected_rows.extend(rows)
            continue
        # Deterministic sample by stable hash score and seed.
        ranked = sorted(
            rows,
            key=lambda row: hashlib.sha1(f"{seed}|{row['input']}|{row['output']}".encode("utf-8")).hexdigest(),
        )
        selected_rows.extend(ranked[:k])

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


def preflight_outputs(*, output_jsonl: Path, manifest_path: Path, overwrite: bool) -> None:
    existing = [path for path in (output_jsonl, manifest_path) if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Output files already exist. Pass --overwrite to replace them. "
            + ", ".join(str(path) for path in existing)
        )


def _iter_rows_with_line(
    path: Path,
):
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_no}: invalid JSON ({exc.msg}).") from exc
            row = validate_row_schema(parsed, line_no)
            yield line_no, raw_line, row


def scan_counts(input_path: Path) -> tuple[int, int, dict[str, int]]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")
    total_rows = 0
    non_evidence_rows = 0
    before_counts = {label: 0 for label in SUPPORTED_LABELS}
    for _line_no, _raw_line, row in _iter_rows_with_line(input_path):
        total_rows += 1
        if row["instruction"] != EVIDENCE_INSTRUCTION:
            non_evidence_rows += 1
            continue
        label = extract_evidence_label(row["output"])
        before_counts[label] += 1
    if total_rows == 0:
        raise ValueError(f"Input JSONL has no non-empty rows: {input_path}")
    if sum(before_counts.values()) == 0:
        raise ValueError("No evidence rows found for rebalancing.")
    return total_rows, non_evidence_rows, before_counts


def _score_line(seed: int, line_no: int, row: dict[str, str]) -> int:
    digest = hashlib.sha1(f"{seed}|{line_no}|{row['input']}|{row['output']}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def select_evidence_line_numbers(
    input_path: Path,
    *,
    target_counts: dict[str, int],
    seed: int,
) -> set[int]:
    heaps: dict[str, list[tuple[int, int]]] = {label: [] for label in SUPPORTED_LABELS}
    for line_no, _raw_line, row in _iter_rows_with_line(input_path):
        if row["instruction"] != EVIDENCE_INSTRUCTION:
            continue
        label = extract_evidence_label(row["output"])
        k = target_counts[label]
        if k <= 0:
            continue
        score = _score_line(seed, line_no, row)
        entry = (-score, line_no)
        heap = heaps[label]
        if len(heap) < k:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)

    selected: set[int] = set()
    for label in SUPPORTED_LABELS:
        for _neg_score, line_no in heaps[label]:
            selected.add(line_no)
    return selected


def write_rebalanced_jsonl(
    input_path: Path,
    output_path: Path,
    *,
    selected_evidence_line_numbers: set[int],
) -> tuple[int, dict[str, int]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    after_counts = {label: 0 for label in SUPPORTED_LABELS}
    with output_path.open("w", encoding="utf-8") as out:
        for line_no, raw_line, row in _iter_rows_with_line(input_path):
            if row["instruction"] != EVIDENCE_INSTRUCTION:
                out.write(raw_line if raw_line.endswith("\n") else raw_line + "\n")
                written += 1
                continue
            if line_no in selected_evidence_line_numbers:
                out.write(raw_line if raw_line.endswith("\n") else raw_line + "\n")
                written += 1
                after_counts[extract_evidence_label(row["output"])] += 1
    return written, after_counts


def write_manifest(path: Path, manifest: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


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

        total_rows_before, non_evidence_rows_before, before_counts = scan_counts(args.input_jsonl)
        target_counts = _compute_target_counts(
            before_counts=before_counts,
            target_ratios={
                "low": args.target_low,
                "moderate": args.target_moderate,
                "uncertain": args.target_uncertain,
            },
        )
        selected_lines = select_evidence_line_numbers(
            args.input_jsonl,
            target_counts=target_counts,
            seed=args.seed,
        )
        total_rows_after, after_counts = write_rebalanced_jsonl(
            args.input_jsonl,
            args.output_jsonl,
            selected_evidence_line_numbers=selected_lines,
        )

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
            "total_rows_before": total_rows_before,
            "total_rows_after": total_rows_after,
            "non_evidence_rows_before": non_evidence_rows_before,
            "non_evidence_rows_after": total_rows_after - sum(after_counts.values()),
            "before_counts": before_counts,
            "after_counts": after_counts,
            "target_counts": target_counts,
            "dropped_counts": {
                label: before_counts[label] - after_counts[label]
                for label in SUPPORTED_LABELS
            },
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
