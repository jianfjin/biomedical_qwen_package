#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import logging
import os
import random
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import duckdb

REQUIRED_FILES = [
    "studies.txt",
    "brief_summaries.txt",
    "detailed_descriptions.txt",
    "eligibilities.txt",
    "conditions.txt",
    "interventions.txt",
    "outcomes.txt",
]

SFT_INSTRUCTION_EXTRACT = "Extract the key clinical trial attributes in a concise structured format."
SFT_INSTRUCTION_SUMMARIZE = (
    "Summarize this clinical trial for a biomedical researcher. "
    "Include disease, intervention, phase, study type, key outcomes, and major caveats."
)
SFT_INSTRUCTION_ASSESS = (
    "Assess the evidence strength of this clinical trial using only the provided trial record."
)

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build leakage-safe AACT SFT and trial_success datasets.")
    p.add_argument("--input", required=True, type=Path, help="AACT ZIP or extracted folder")
    p.add_argument("--out-dir", required=True, type=Path, help="Output directory")
    p.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--valid-ratio", type=float, default=0.1)
    p.add_argument("--test-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-mode", choices=["random", "time"], default="time")
    p.add_argument("--sft-task-mix", choices=["extract", "mixed"], default="mixed")
    p.add_argument("--sft-max-trials", type=int, default=200000)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()

def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(asctime)s | %(levelname)s | %(message)s")

def detect_zip_member_map(zip_path: Path) -> Dict[str, str]:
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if not m.endswith("/")]
        by_base: Dict[str, str] = {}
        for m in members:
            base = Path(m).name
            if base in REQUIRED_FILES and base not in by_base:
                by_base[base] = m
        missing = [f for f in REQUIRED_FILES if f not in by_base]
        if missing:
            raise FileNotFoundError(f"ZIP missing required files: {missing}")
        return by_base

def extract_required_from_zip(zip_path: Path, dest: Path, max_workers: int) -> Dict[str, Path]:
    member_map = detect_zip_member_map(zip_path)
    dest.mkdir(parents=True, exist_ok=True)

    def extract_one(item: Tuple[str, str]) -> Tuple[str, Path]:
        base, member = item
        out_path = dest / base
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open(member) as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
        return base, out_path

    results: Dict[str, Path] = {}
    with futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for base, out_path in ex.map(extract_one, member_map.items()):
            results[base] = out_path
    return results

def detect_folder_files(folder: Path) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    for name in REQUIRED_FILES:
        p = folder / name
        if p.exists():
            found[name] = p
    if len(found) == len(REQUIRED_FILES):
        return found
    for p in folder.rglob("*.txt"):
        if p.name in REQUIRED_FILES and p.name not in found:
            found[p.name] = p
    missing = [f for f in REQUIRED_FILES if f not in found]
    if missing:
        raise FileNotFoundError(f"Folder missing required files: {missing}")
    return found

def resolve_input(input_path: Path, threads: int) -> Tuple[Dict[str, Path], Optional[Path]]:
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        stage = Path(tempfile.mkdtemp(prefix="aact_split_stage_"))
        return extract_required_from_zip(input_path, stage, max_workers=max(1, min(threads, len(REQUIRED_FILES)))), stage
    if input_path.is_dir():
        return detect_folder_files(input_path), None
    raise FileNotFoundError(f"Input must be ZIP or folder: {input_path}")

def create_connection(threads: int) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    con.execute(f"PRAGMA threads={threads}")
    return con

def create_views(con: duckdb.DuckDBPyConnection, table_paths: Dict[str, Path]) -> None:
    for filename, path in table_paths.items():
        view = filename.replace(".txt", "")
        con.execute(f'''
        CREATE OR REPLACE VIEW {view} AS
        SELECT *
        FROM read_csv_auto(
            '{path.as_posix()}',
            delim='|',
            header=true,
            quote='"',
            escape='"',
            all_varchar=true,
            nullstr='',
            ignore_errors=false
        )
        ''')
        logging.info("Loaded %s", filename)

def quote_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'

def get_table_columns(con: duckdb.DuckDBPyConnection, table_name: str) -> Dict[str, str]:
    rows = con.execute(f"PRAGMA table_info('{table_name}')").fetchall()
    return {str(row[1]).lower(): str(row[1]) for row in rows}

def create_trial_master(con: duckdb.DuckDBPyConnection) -> None:
    con.execute('''
    CREATE OR REPLACE TABLE cond_agg AS
    SELECT
        nct_id,
        string_agg(DISTINCT trim(name), '; ' ORDER BY trim(name)) AS conditions
    FROM conditions
    WHERE coalesce(trim(name), '') <> ''
    GROUP BY nct_id
    ''')
    con.execute('''
    CREATE OR REPLACE TABLE int_agg AS
    SELECT
        nct_id,
        string_agg(DISTINCT trim(name), '; ' ORDER BY trim(name)) AS interventions
    FROM interventions
    WHERE coalesce(trim(name), '') <> ''
    GROUP BY nct_id
    ''')
    outcome_columns = get_table_columns(con, "outcomes")
    outcome_text_column = None
    for candidate in [
        "measure",
        "title",
        "description",
        "outcome",
        "param_value",
        "time_frame",
        "param_type",
        "units_analyzed",
        "outcome_type",
    ]:
        if candidate in outcome_columns:
            outcome_text_column = outcome_columns[candidate]
            break

    if outcome_text_column is None:
        logging.warning("No textual outcome column found in outcomes table; trial_master.outcomes will be empty.")
        con.execute('''
        CREATE OR REPLACE TABLE outcome_agg AS
        SELECT
            nct_id,
            '' AS outcomes
        FROM outcomes
        GROUP BY nct_id
        ''')
    else:
        outcome_col = quote_ident(outcome_text_column)
        logging.info("Using outcomes.%s to build outcome_agg.", outcome_text_column)
        con.execute(f'''
        CREATE OR REPLACE TABLE outcome_agg AS
        SELECT
            nct_id,
            string_agg(DISTINCT trim({outcome_col}), '; ' ORDER BY trim({outcome_col}))
                FILTER (WHERE coalesce(trim({outcome_col}), '') <> '') AS outcomes
        FROM outcomes
        GROUP BY nct_id
        ''')
    con.execute('''
    CREATE OR REPLACE TABLE trial_master AS
    SELECT
        s.nct_id,
        nullif(trim(s.brief_title), '') AS brief_title,
        nullif(trim(s.official_title), '') AS official_title,
        upper(nullif(trim(s.overall_status), '')) AS overall_status,
        nullif(trim(s.phase), '') AS phase,
        nullif(trim(s.study_type), '') AS study_type,
        nullif(trim(s.enrollment), '') AS enrollment,
        nullif(trim(s.start_date), '') AS start_date,
        nullif(trim(s.completion_date), '') AS completion_date,
        nullif(trim(bs.description), '') AS brief_summary,
        nullif(trim(dd.description), '') AS detailed_description,
        nullif(trim(e.criteria), '') AS eligibility_criteria,
        coalesce(ca.conditions, '') AS conditions,
        coalesce(ia.interventions, '') AS interventions,
        coalesce(oa.outcomes, '') AS outcomes,
        CASE
            WHEN upper(nullif(trim(s.overall_status), '')) = 'COMPLETED' THEN 1
            WHEN upper(nullif(trim(s.overall_status), '')) IN ('TERMINATED', 'WITHDRAWN', 'SUSPENDED') THEN 0
            ELSE NULL
        END AS label,
        coalesce(nullif(trim(bs.description), ''), nullif(trim(dd.description), '')) AS summary_text
    FROM studies s
    LEFT JOIN brief_summaries bs USING (nct_id)
    LEFT JOIN detailed_descriptions dd USING (nct_id)
    LEFT JOIN eligibilities e USING (nct_id)
    LEFT JOIN cond_agg ca USING (nct_id)
    LEFT JOIN int_agg ia USING (nct_id)
    LEFT JOIN outcome_agg oa USING (nct_id)
    ''')
    logging.info("Created trial_master.")

def write_split_ids(con: duckdb.DuckDBPyConnection, out_dir: Path, split_mode: str, valid_ratio: float, test_ratio: float, seed: int) -> Dict[str, int]:
    if split_mode == "time":
        ids = [r[0] for r in con.execute('''
            SELECT nct_id
            FROM trial_master
            WHERE label IS NOT NULL
            ORDER BY completion_date NULLS LAST, start_date NULLS LAST, nct_id
        ''').fetchall()]
    else:
        ids = [r[0] for r in con.execute('''
            SELECT nct_id
            FROM trial_master
            WHERE label IS NOT NULL
            ORDER BY nct_id
        ''').fetchall()]
        rng = random.Random(seed)
        rng.shuffle(ids)

    n = len(ids)
    n_test = int(n * test_ratio)
    n_valid = int(n * valid_ratio)

    if split_mode == "random":
        test_ids = ids[:n_test]
        valid_ids = ids[n_test:n_test + n_valid]
        train_ids = ids[n_test + n_valid:]
    else:
        test_ids = ids[-n_test:] if n_test > 0 else []
        valid_ids = ids[-(n_test + n_valid):-n_test] if n_valid > 0 else []
        train_ids = ids[: n - n_valid - n_test]

    splits = {"train": train_ids, "valid": valid_ids, "test": test_ids}
    split_dir = out_dir / "split_ids"
    split_dir.mkdir(parents=True, exist_ok=True)

    for name, values in splits.items():
        (split_dir / f"{name}_nct_ids.txt").write_text("\n".join(values) + ("\n" if values else ""), encoding="utf-8")
        tmp = out_dir / f"_{name}_ids.csv"
        tmp.write_text("nct_id\n" + "\n".join(values) + ("\n" if values else ""), encoding="utf-8")
        con.execute(f"CREATE OR REPLACE TABLE split_{name}_ids AS SELECT * FROM read_csv_auto('{tmp.as_posix()}', header=true, all_varchar=true)")
        tmp.unlink(missing_ok=True)

    return {k: len(v) for k, v in splits.items()}

def write_trial_success_csvs(con: duckdb.DuckDBPyConnection, out_dir: Path) -> Dict[str, int]:
    counts = {}
    for split in ["train", "valid", "test"]:
        out_path = out_dir / f"trial_success_{split}.csv"
        con.execute(f'''
        COPY (
            SELECT
                tm.nct_id AS trial_id,
                tm.label,
                coalesce(tm.phase, 'Unknown') AS phase,
                tm.conditions AS disease,
                tm.interventions AS intervention,
                coalesce(tm.summary_text, '') AS summary,
                coalesce(tm.study_type, '') AS study_type,
                coalesce(tm.enrollment, '') AS enrollment,
                coalesce(tm.outcomes, '') AS outcomes,
                coalesce(tm.start_date, '') AS start_date,
                coalesce(tm.completion_date, '') AS completion_date,
                coalesce(tm.overall_status, '') AS overall_status
            FROM trial_master tm
            INNER JOIN split_{split}_ids s ON tm.nct_id = s.nct_id
            WHERE tm.label IS NOT NULL
        ) TO '{out_path.as_posix()}' (HEADER, DELIMITER ',')
        ''')
        counts[split] = int(con.execute(f'''
            SELECT count(*)
            FROM trial_master tm
            INNER JOIN split_{split}_ids s ON tm.nct_id = s.nct_id
            WHERE tm.label IS NOT NULL
        ''').fetchone()[0])
    return counts

def clean_multiline(text: Optional[str]) -> str:
    if text is None:
        return ""
    return " ".join(str(text).split()).strip()

def build_input(row: tuple) -> str:
    (
        nct_id, brief_title, official_title, overall_status, phase, study_type, enrollment,
        conditions, interventions, brief_summary, detailed_description, eligibility_criteria, outcomes
    ) = row
    return "\n".join([
        f"NCT ID: {clean_multiline(nct_id)}",
        f"Title: {clean_multiline(brief_title)}",
        f"Official Title: {clean_multiline(official_title)}",
        f"Phase: {clean_multiline(phase)}",
        f"Status: {clean_multiline(overall_status)}",
        f"Study Type: {clean_multiline(study_type)}",
        f"Enrollment: {clean_multiline(enrollment)}",
        f"Conditions: {clean_multiline(conditions)}",
        f"Interventions: {clean_multiline(interventions)}",
        "",
        "Brief Summary:",
        clean_multiline(brief_summary),
        "",
        "Detailed Description:",
        clean_multiline(detailed_description),
        "",
        "Eligibility Criteria:",
        clean_multiline(eligibility_criteria),
        "",
        "Outcomes:",
        clean_multiline(outcomes),
    ]).strip()

def build_output_extract(row: tuple) -> str:
    (_, _, _, overall_status, phase, _, enrollment, conditions, interventions, _, _, _, outcomes) = row
    return "\n".join([
        f"Disease: {clean_multiline(conditions)}",
        f"Intervention: {clean_multiline(interventions)}",
        f"Phase: {clean_multiline(phase)}",
        f"Status: {clean_multiline(overall_status)}",
        f"Outcomes: {clean_multiline(outcomes)}",
        f"Enrollment: {clean_multiline(enrollment)}",
    ]).strip()

def build_output_summarize(row: tuple) -> str:
    (_, brief_title, _, overall_status, phase, study_type, enrollment, conditions, interventions,
     brief_summary, detailed_description, _, outcomes) = row
    summary_source = clean_multiline(brief_summary) or clean_multiline(detailed_description)
    return "\n".join([
        f"Trial focus: {clean_multiline(brief_title)}",
        f"Disease area: {clean_multiline(conditions)}",
        f"Intervention: {clean_multiline(interventions)}",
        f"Phase: {clean_multiline(phase)}",
        f"Study type: {clean_multiline(study_type)}",
        f"Status: {clean_multiline(overall_status)}",
        f"Enrollment: {clean_multiline(enrollment)}",
        f"Key outcomes: {clean_multiline(outcomes)}",
        f"Summary: {summary_source}",
        "Caveats: Use the trial record only; no external efficacy claims are implied.",
    ]).strip()

def build_output_assess(row: tuple) -> str:
    (_, _, _, overall_status, phase, study_type, enrollment, conditions, interventions, _, _, _, outcomes) = row
    status = clean_multiline(overall_status)
    strength = "uncertain"
    if status == "COMPLETED":
        strength = "moderate"
    elif status in {"TERMINATED", "WITHDRAWN", "SUSPENDED"}:
        strength = "low"
    return "\n".join([
        f"Evidence strength: {strength}",
        "Reasoning:",
        f"1. Trial status: {status or 'unknown'}.",
        f"2. Phase: {clean_multiline(phase) or 'unknown'}.",
        f"3. Study type: {clean_multiline(study_type) or 'unknown'}.",
        f"4. Enrollment: {clean_multiline(enrollment) or 'unknown'}.",
        f"5. Disease/intervention context: {clean_multiline(conditions)} | {clean_multiline(interventions)}.",
        f"6. Reported outcomes field: {clean_multiline(outcomes) or 'not available'}.",
        "Caveat: This is a heuristic assessment from registry fields, not a clinical judgment.",
    ]).strip()

def iter_sft_rows(con: duckdb.DuckDBPyConnection, split: str, max_trials: int) -> Iterable[tuple]:
    sql = f'''
    SELECT
        tm.nct_id, tm.brief_title, tm.official_title, tm.overall_status, tm.phase, tm.study_type,
        tm.enrollment, tm.conditions, tm.interventions, tm.brief_summary, tm.detailed_description,
        tm.eligibility_criteria, tm.outcomes
    FROM trial_master tm
    INNER JOIN split_{split}_ids s ON tm.nct_id = s.nct_id
    WHERE coalesce(tm.summary_text, '') <> ''
    ORDER BY tm.nct_id
    '''
    if max_trials and max_trials > 0:
        sql += f" LIMIT {int(max_trials)}"
    rel = con.sql(sql)
    while True:
        batch = rel.fetchmany(10000)
        if not batch:
            break
        for row in batch:
            yield row

def write_sft_jsonl(con: duckdb.DuckDBPyConnection, out_path: Path, split: str, task_mix: str, max_trials: int) -> int:
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for row in iter_sft_rows(con, split, max_trials):
            input_text = build_input(row)
            tasks = [(SFT_INSTRUCTION_EXTRACT, build_output_extract(row))]
            if task_mix == "mixed":
                tasks.extend([
                    (SFT_INSTRUCTION_SUMMARIZE, build_output_summarize(row)),
                    (SFT_INSTRUCTION_ASSESS, build_output_assess(row)),
                ])
            for instruction, output in tasks:
                f.write(json.dumps({"instruction": instruction, "input": input_text, "output": output}, ensure_ascii=False) + "\n")
                count += 1
    return count

def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        args.out_dir / "sft_train.jsonl",
        args.out_dir / "sft_valid.jsonl",
        args.out_dir / "trial_success_train.csv",
        args.out_dir / "trial_success_valid.csv",
        args.out_dir / "trial_success_test.csv",
        args.out_dir / "split_manifest.json",
    ]
    if any(p.exists() for p in outputs) and not args.overwrite:
        raise FileExistsError("Some output files already exist. Use --overwrite.")

    stage = None
    try:
        table_paths, stage = resolve_input(args.input, args.threads)
        con = create_connection(args.threads)
        create_views(con, table_paths)
        create_trial_master(con)

        split_sizes = write_split_ids(
            con, args.out_dir,
            split_mode=args.split_mode,
            valid_ratio=args.valid_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed
        )
        trial_counts = write_trial_success_csvs(con, args.out_dir)

        sft_train_rows = write_sft_jsonl(
            con, args.out_dir / "sft_train.jsonl",
            split="train", task_mix=args.sft_task_mix, max_trials=args.sft_max_trials
        )

        if args.sft_max_trials == 0:
            valid_max = 0
        else:
            denom = max(1e-9, (1 - args.valid_ratio - args.test_ratio))
            valid_max = max(1, int(args.sft_max_trials * args.valid_ratio / denom))

        sft_valid_rows = write_sft_jsonl(
            con, args.out_dir / "sft_valid.jsonl",
            split="valid", task_mix=args.sft_task_mix, max_trials=valid_max
        )

        stats = con.execute('''
            SELECT
                count(*) AS total_trials,
                count(*) FILTER (WHERE label IS NOT NULL) AS labeled_trials,
                count(*) FILTER (WHERE label = 1) AS positive_trials,
                count(*) FILTER (WHERE label = 0) AS negative_trials
            FROM trial_master
        ''').fetchone()

        manifest = {
            "input": str(args.input),
            "split_mode": args.split_mode,
            "seed": args.seed,
            "valid_ratio": args.valid_ratio,
            "test_ratio": args.test_ratio,
            "sft_task_mix": args.sft_task_mix,
            "sft_max_trials": args.sft_max_trials,
            "total_trials": int(stats[0]),
            "labeled_trials": int(stats[1]),
            "positive_trials": int(stats[2]),
            "negative_trials": int(stats[3]),
            "nct_id_split_sizes": split_sizes,
            "trial_success_rows": trial_counts,
            "sft_rows": {"train": int(sft_train_rows), "valid": int(sft_valid_rows)},
            "files": {
                "sft_train": "sft_train.jsonl",
                "sft_valid": "sft_valid.jsonl",
                "trial_success_train": "trial_success_train.csv",
                "trial_success_valid": "trial_success_valid.csv",
                "trial_success_test": "trial_success_test.csv",
                "split_ids_dir": "split_ids"
            }
        }
        (args.out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        logging.info("Done. Wrote leakage-safe datasets to %s", args.out_dir)
        return 0
    finally:
        if stage and stage.exists():
            shutil.rmtree(stage, ignore_errors=True)

if __name__ == "__main__":
    raise SystemExit(main())
