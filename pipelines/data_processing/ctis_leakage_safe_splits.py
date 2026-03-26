#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

SFT_INSTRUCTION_EXTRACT = "Extract the key clinical trial attributes in a concise structured format."
SFT_INSTRUCTION_SUMMARIZE = (
    "Summarize this clinical trial for a biomedical researcher. "
    "Include disease, intervention, phase, study type, key outcomes, and major caveats."
)
SFT_INSTRUCTION_ASSESS = (
    "Assess the evidence strength of this clinical trial using only the provided trial record."
)

REQUIRED_COLUMNS = {
    "Trial number",
    "Protocol code",
    "Title of the trial",
    "Overall trial status",
    "Medical conditions",
    "Trial phase",
    "Product",
    "Primary endpoint",
    "Secondary endpoints",
    "Number of participants enrolled",
    "Start date",
    "End date",
    "Last updated",
}

OUTPUT_FILES = (
    "sft_train.jsonl",
    "sft_valid.jsonl",
    "trial_success_train.csv",
    "trial_success_valid.csv",
    "trial_success_test.csv",
    "split_manifest.json",
)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build leakage-safe CTIS SFT and trial_success datasets.")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("data/source/CTIS_trials.csv"),
        help="Path to CTIS_trials.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/dataset/euclinicaltrials"),
        help="Output directory for split artifacts.",
    )
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--split-mode", choices=["time", "random"], default="time")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-task-mix", choices=["extract", "mixed"], default="mixed")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(asctime)s | %(levelname)s | %(message)s")


def clean_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.upper() == "N/A":
        return ""
    return " ".join(text.split())


def parse_ctis_date(value: str) -> str | None:
    text = clean_text(value)
    if not text:
        return None
    try:
        return datetime.strptime(text, "%d/%m/%Y").strftime("%Y-%m-%d")
    except ValueError:
        return None


def resolve_split_date(end_date: str, last_updated: str, start_date: str) -> str | None:
    for candidate in (end_date, last_updated, start_date):
        parsed = parse_ctis_date(candidate)
        if parsed:
            return parsed
    return None


def map_status_to_label(status: str) -> int | None:
    normalized = clean_text(status).lower()
    if not normalized:
        return None

    positive_exact = {"ended", "completed"}
    negative_exact = {
        "not authorised",
        "temporarily halted",
        "suspended",
        "revoked",
        "expired",
        "terminated",
        "withdrawn",
    }

    if normalized in positive_exact:
        return 1
    if normalized in negative_exact:
        return 0

    if "terminated" in normalized or "withdrawn" in normalized:
        return 0
    if normalized.startswith("ended"):
        return 1
    return None


def validate_required_columns(header_columns: set[str]) -> None:
    missing = sorted(REQUIRED_COLUMNS - header_columns)
    if missing:
        raise ValueError(f"Input CSV missing required columns: {', '.join(missing)}")


def load_ctis_rows(input_csv: Path) -> list[dict[str, str]]:
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")
    with input_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        validate_required_columns(fieldnames)
        return [dict(row) for row in reader]


def _normalize_trial_id_base(row: dict[str, str], row_index: int) -> str:
    trial_number = clean_text(row.get("Trial number"))
    if trial_number:
        return trial_number
    protocol = clean_text(row.get("Protocol code"))
    if protocol:
        return f"protocol::{protocol}"
    title = clean_text(row.get("Title of the trial"))
    if title:
        compact = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        if compact:
            return f"title::{compact[:48]}"
    return f"row::{row_index + 1}"


def build_trial_master_rows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    canonical: list[dict[str, object]] = []
    seen_ids: dict[str, int] = {}

    for index, row in enumerate(rows):
        base = _normalize_trial_id_base(row, index)
        n = seen_ids.get(base, 0) + 1
        seen_ids[base] = n
        trial_id = base if n == 1 else f"{base}__{n}"

        status = clean_text(row.get("Overall trial status"))
        phase = clean_text(row.get("Trial phase"))
        disease = clean_text(row.get("Medical conditions"))
        intervention = clean_text(row.get("Product"))
        primary_endpoint = clean_text(row.get("Primary endpoint"))
        secondary_endpoints = clean_text(row.get("Secondary endpoints"))
        title = clean_text(row.get("Title of the trial"))
        enrollment = clean_text(row.get("Number of participants enrolled"))
        sponsor_type = clean_text(row.get("Sponsor type"))
        trial_region = clean_text(row.get("Trial region"))

        outcomes = "; ".join(part for part in [primary_endpoint, secondary_endpoints] if part)
        summary_parts = [title]
        if primary_endpoint:
            summary_parts.append(f"Primary endpoint: {primary_endpoint}")
        if secondary_endpoints:
            summary_parts.append(f"Secondary endpoints: {secondary_endpoints}")
        summary = " ".join(part for part in summary_parts if part)

        start_date = parse_ctis_date(clean_text(row.get("Start date") or ""))
        end_date = parse_ctis_date(clean_text(row.get("End date") or ""))
        last_updated = parse_ctis_date(clean_text(row.get("Last updated") or ""))
        split_date = resolve_split_date(
            end_date=clean_text(row.get("End date") or ""),
            last_updated=clean_text(row.get("Last updated") or ""),
            start_date=clean_text(row.get("Start date") or ""),
        )

        canonical.append(
            {
                "trial_id": trial_id,
                "title": title,
                "status": status,
                "phase": phase,
                "disease": disease,
                "intervention": intervention,
                "summary": summary,
                "study_type": sponsor_type or trial_region,
                "enrollment": enrollment,
                "outcomes": outcomes,
                "start_date": start_date or "",
                "end_date": end_date or "",
                "last_updated": last_updated or "",
                "split_date": split_date,
                "label": map_status_to_label(status),
            }
        )
    return canonical


def assign_time_splits(
    canonical_rows: list[dict[str, object]],
    valid_ratio: float,
    test_ratio: float,
) -> dict[str, list[str]]:
    if valid_ratio < 0 or test_ratio < 0 or (valid_ratio + test_ratio) >= 1:
        raise ValueError("valid_ratio and test_ratio must be >= 0 and sum to < 1.")

    ordered = sorted(
        canonical_rows,
        key=lambda row: (
            clean_text(row.get("split_date")) == "",
            clean_text(row.get("split_date")) or "9999-12-31",
            clean_text(row.get("trial_id")),
        ),
    )
    trial_ids = [clean_text(row.get("trial_id")) for row in ordered]
    n = len(trial_ids)
    n_test = int(n * test_ratio)
    n_valid = int(n * valid_ratio)

    test_ids = trial_ids[-n_test:] if n_test > 0 else []
    valid_ids = trial_ids[-(n_test + n_valid) : -n_test] if n_valid > 0 else []
    train_ids = trial_ids[: n - n_valid - n_test]
    return {"train": train_ids, "valid": valid_ids, "test": test_ids}


def assign_random_splits(
    canonical_rows: list[dict[str, object]],
    valid_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[str]]:
    if valid_ratio < 0 or test_ratio < 0 or (valid_ratio + test_ratio) >= 1:
        raise ValueError("valid_ratio and test_ratio must be >= 0 and sum to < 1.")

    trial_ids = [clean_text(row.get("trial_id")) for row in canonical_rows]
    trial_ids = sorted(trial_ids)
    rng = random.Random(seed)
    rng.shuffle(trial_ids)

    n = len(trial_ids)
    n_test = int(n * test_ratio)
    n_valid = int(n * valid_ratio)
    test_ids = trial_ids[:n_test]
    valid_ids = trial_ids[n_test : n_test + n_valid]
    train_ids = trial_ids[n_test + n_valid :]
    return {"train": train_ids, "valid": valid_ids, "test": test_ids}


def write_split_ids(out_dir: Path, split_ids: dict[str, list[str]]) -> dict[str, int]:
    split_dir = out_dir / "split_ids"
    split_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "valid", "test"):
        ids = split_ids[split_name]
        target = split_dir / f"{split_name}_trial_ids.txt"
        target.write_text("\n".join(ids) + ("\n" if ids else ""), encoding="utf-8")
    return {split: len(ids) for split, ids in split_ids.items()}


def write_trial_success_csvs(
    out_dir: Path,
    canonical_rows: list[dict[str, object]],
    split_ids: dict[str, list[str]],
) -> dict[str, int]:
    row_by_id = {str(row["trial_id"]): row for row in canonical_rows}
    headers = [
        "trial_id",
        "label",
        "phase",
        "disease",
        "intervention",
        "summary",
        "study_type",
        "enrollment",
        "outcomes",
        "start_date",
        "end_date",
        "status",
    ]
    counts: dict[str, int] = {}
    for split_name in ("train", "valid", "test"):
        path = out_dir / f"trial_success_{split_name}.csv"
        count = 0
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=headers)
            writer.writeheader()
            for trial_id in sorted(split_ids[split_name]):
                row = row_by_id.get(trial_id)
                if row is None:
                    continue
                label = row.get("label")
                if label not in (0, 1):
                    continue
                writer.writerow(
                    {
                        "trial_id": trial_id,
                        "label": int(label),
                        "phase": clean_text(row.get("phase")),
                        "disease": clean_text(row.get("disease")),
                        "intervention": clean_text(row.get("intervention")),
                        "summary": clean_text(row.get("summary")),
                        "study_type": clean_text(row.get("study_type")),
                        "enrollment": clean_text(row.get("enrollment")),
                        "outcomes": clean_text(row.get("outcomes")),
                        "start_date": clean_text(row.get("start_date")),
                        "end_date": clean_text(row.get("end_date")),
                        "status": clean_text(row.get("status")),
                    }
                )
                count += 1
        counts[split_name] = count
    return counts


def build_sft_input(row: dict[str, object]) -> str:
    return "\n".join(
        [
            f"Trial ID: {clean_text(row.get('trial_id'))}",
            f"Title: {clean_text(row.get('title'))}",
            f"Status: {clean_text(row.get('status'))}",
            f"Phase: {clean_text(row.get('phase'))}",
            f"Disease: {clean_text(row.get('disease'))}",
            f"Intervention: {clean_text(row.get('intervention'))}",
            f"Enrollment: {clean_text(row.get('enrollment'))}",
            "",
            "Summary:",
            clean_text(row.get("summary")),
            "",
            "Outcomes:",
            clean_text(row.get("outcomes")),
        ]
    ).strip()


def build_sft_output_extract(row: dict[str, object]) -> str:
    return "\n".join(
        [
            f"Disease: {clean_text(row.get('disease'))}",
            f"Intervention: {clean_text(row.get('intervention'))}",
            f"Phase: {clean_text(row.get('phase'))}",
            f"Status: {clean_text(row.get('status'))}",
            f"Outcomes: {clean_text(row.get('outcomes'))}",
            f"Enrollment: {clean_text(row.get('enrollment'))}",
        ]
    ).strip()


def build_sft_output_summarize(row: dict[str, object]) -> str:
    return "\n".join(
        [
            f"Trial focus: {clean_text(row.get('title'))}",
            f"Disease area: {clean_text(row.get('disease'))}",
            f"Intervention: {clean_text(row.get('intervention'))}",
            f"Phase: {clean_text(row.get('phase'))}",
            f"Study type: {clean_text(row.get('study_type'))}",
            f"Status: {clean_text(row.get('status'))}",
            f"Enrollment: {clean_text(row.get('enrollment'))}",
            f"Key outcomes: {clean_text(row.get('outcomes'))}",
            f"Summary: {clean_text(row.get('summary'))}",
            "Caveats: Use the trial record only; no external efficacy claims are implied.",
        ]
    ).strip()


def build_sft_output_assess(row: dict[str, object]) -> str:
    label = row.get("label")
    evidence = "uncertain"
    if label == 1:
        evidence = "moderate"
    elif label == 0:
        evidence = "low"
    return "\n".join(
        [
            f"Evidence strength: {evidence}",
            "Reasoning:",
            f"1. Trial status: {clean_text(row.get('status')) or 'unknown'}.",
            f"2. Phase: {clean_text(row.get('phase')) or 'unknown'}.",
            f"3. Study type: {clean_text(row.get('study_type')) or 'unknown'}.",
            f"4. Enrollment: {clean_text(row.get('enrollment')) or 'unknown'}.",
            f"5. Disease/intervention context: {clean_text(row.get('disease'))} | {clean_text(row.get('intervention'))}.",
            f"6. Outcomes field: {clean_text(row.get('outcomes')) or 'not available'}.",
            "Caveat: This is a heuristic assessment from registry fields, not a clinical judgment.",
        ]
    ).strip()


def write_sft_jsonl(
    out_dir: Path,
    canonical_rows: list[dict[str, object]],
    split_ids: dict[str, list[str]],
    task_mix: str,
) -> dict[str, int]:
    row_by_id = {str(row["trial_id"]): row for row in canonical_rows}
    counts: dict[str, int] = {"train": 0, "valid": 0}

    for split_name, file_name in (("train", "sft_train.jsonl"), ("valid", "sft_valid.jsonl")):
        path = out_dir / file_name
        with path.open("w", encoding="utf-8") as handle:
            for trial_id in sorted(split_ids[split_name]):
                row = row_by_id.get(trial_id)
                if row is None:
                    continue
                summary = clean_text(row.get("summary"))
                if not summary:
                    continue
                prompt_input = build_sft_input(row)
                tasks = [(SFT_INSTRUCTION_EXTRACT, build_sft_output_extract(row))]
                if task_mix == "mixed":
                    tasks.extend(
                        [
                            (SFT_INSTRUCTION_SUMMARIZE, build_sft_output_summarize(row)),
                            (SFT_INSTRUCTION_ASSESS, build_sft_output_assess(row)),
                        ]
                    )
                for instruction, output in tasks:
                    payload = {"instruction": instruction, "input": prompt_input, "output": output}
                    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    counts[split_name] += 1
    return counts


def write_manifest(out_dir: Path, manifest: dict[str, object]) -> None:
    (out_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def preflight_output_paths(out_dir: Path, overwrite: bool) -> None:
    paths = [out_dir / name for name in OUTPUT_FILES] + [
        out_dir / "split_ids" / "train_trial_ids.txt",
        out_dir / "split_ids" / "valid_trial_ids.txt",
        out_dir / "split_ids" / "test_trial_ids.txt",
    ]
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Output files already exist. Pass --overwrite to replace them. "
            f"Examples: {', '.join(str(p) for p in existing[:3])}"
        )


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        preflight_output_paths(args.out_dir, args.overwrite)

        raw_rows = load_ctis_rows(args.input_csv)
        canonical_rows = build_trial_master_rows(raw_rows)
        if not canonical_rows:
            raise ValueError("Input CSV has no rows after loading.")

        if args.split_mode == "time":
            split_ids = assign_time_splits(
                canonical_rows,
                valid_ratio=args.valid_ratio,
                test_ratio=args.test_ratio,
            )
        else:
            split_ids = assign_random_splits(
                canonical_rows,
                valid_ratio=args.valid_ratio,
                test_ratio=args.test_ratio,
                seed=args.seed,
            )

        split_sizes = write_split_ids(args.out_dir, split_ids)
        trial_success_counts = write_trial_success_csvs(args.out_dir, canonical_rows, split_ids)
        sft_counts = write_sft_jsonl(args.out_dir, canonical_rows, split_ids, args.sft_task_mix)

        label_values = [row.get("label") for row in canonical_rows]
        labeled = [value for value in label_values if value in (0, 1)]
        if not labeled:
            raise ValueError(
                "No labeled rows were produced from CTIS status mapping. Check status mapping rules."
            )

        manifest = {
            "input_csv": str(args.input_csv),
            "split_mode": args.split_mode,
            "seed": args.seed,
            "valid_ratio": args.valid_ratio,
            "test_ratio": args.test_ratio,
            "sft_task_mix": args.sft_task_mix,
            "total_trials": len(canonical_rows),
            "labeled_trials": len(labeled),
            "positive_trials": sum(1 for value in labeled if value == 1),
            "negative_trials": sum(1 for value in labeled if value == 0),
            "split_sizes": split_sizes,
            "trial_success_rows": trial_success_counts,
            "sft_rows": sft_counts,
            "files": {
                "sft_train": "sft_train.jsonl",
                "sft_valid": "sft_valid.jsonl",
                "trial_success_train": "trial_success_train.csv",
                "trial_success_valid": "trial_success_valid.csv",
                "trial_success_test": "trial_success_test.csv",
                "split_ids_dir": "split_ids",
            },
        }
        write_manifest(args.out_dir, manifest)
        logging.info("Done. Wrote CTIS leakage-safe datasets to %s", args.out_dir)
        return 0
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

