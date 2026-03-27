#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Iterable, Optional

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
    p = argparse.ArgumentParser()
    p.add_argument("--aact-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--sft-limit", type=int, default=200_000)
    p.add_argument("--sft-task-mix", choices=["extract", "mixed"], default="mixed")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()

def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(asctime)s | %(levelname)s | %(message)s")

def validate_inputs(aact_dir: Path) -> None:
    missing = [name for name in REQUIRED_FILES if not (aact_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required AACT files in {aact_dir}: {', '.join(missing)}")

def safe_unlink(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} already exists. Use --overwrite to replace it.")
        path.unlink()

def create_connection(threads: int) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    if threads and threads > 0:
        con.execute(f"PRAGMA threads={threads}")
    return con

def create_raw_views(con: duckdb.DuckDBPyConnection, aact_dir: Path) -> None:
    for filename in REQUIRED_FILES:
        view_name = filename.replace(".txt", "")
        full_path = (aact_dir / filename).as_posix().replace("'", "''")
        sql = f"""
        CREATE OR REPLACE VIEW {view_name} AS
        SELECT *
        FROM read_csv_auto(
            '{full_path}',
            delim='|',
            header=true,
            quote='"', 
            escape='"',
            nullstr='',
            all_varchar=true,
            ignore_errors=false
        );
        """
        con.execute(sql)
        logging.info("Loaded view: %s", view_name)

def create_aggregates(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
    CREATE OR REPLACE TABLE cond_agg AS
    SELECT nct_id,
           string_agg(DISTINCT trim(name), '; ' ORDER BY trim(name)) AS conditions
    FROM conditions
    WHERE coalesce(trim(name), '') <> ''
    GROUP BY nct_id
    """)
    con.execute("""
    CREATE OR REPLACE TABLE int_agg AS
    SELECT nct_id,
           string_agg(DISTINCT trim(name), '; ' ORDER BY trim(name)) AS interventions
    FROM interventions
    WHERE coalesce(trim(name), '') <> ''
    GROUP BY nct_id
    """)
    con.execute("""
    CREATE OR REPLACE TABLE outcome_agg AS
    SELECT nct_id,
           string_agg(DISTINCT trim(coalesce(measure, '')), '; ' ORDER BY trim(coalesce(measure, '')))
             FILTER (WHERE coalesce(trim(measure), '') <> '') AS outcomes
    FROM outcomes
    GROUP BY nct_id
    """)
    logging.info("Created aggregate tables.")

def create_trial_master(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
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
        ca.conditions,
        ia.interventions,
        oa.outcomes,
        CASE
            WHEN upper(nullif(trim(s.overall_status), '')) IN ('COMPLETED') THEN 1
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
    """)
    logging.info("Created trial_master table.")

def write_outputs(con: duckdb.DuckDBPyConnection, out_dir: Path, overwrite: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    master_path = out_dir / "trial_master.parquet"
    csv_path = out_dir / "trial_success_from_aact.csv"
    jsonl_path = out_dir / "biomed_sft_from_aact.jsonl"
    for path in (master_path, csv_path, jsonl_path):
        safe_unlink(path, overwrite)
    con.execute(f"COPY trial_master TO '{master_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    con.execute(f"""
    COPY (
        SELECT
            nct_id AS trial_id,
            label,
            coalesce(phase, 'Unknown') AS phase,
            coalesce(conditions, '') AS disease,
            coalesce(interventions, '') AS intervention,
            coalesce(summary_text, '') AS summary
        FROM trial_master
        WHERE label IS NOT NULL
    ) TO '{csv_path.as_posix()}' (HEADER, DELIMITER ',')
    """)
    logging.info("Wrote %s and %s", master_path, csv_path)
    return master_path, csv_path, jsonl_path

def clean_multiline(text: Optional[str]) -> str:
    if text is None:
        return ""
    return " ".join(str(text).split()).strip()

def build_input(row: tuple) -> str:
    (
        nct_id, brief_title, official_title, overall_status, phase, study_type, enrollment,
        conditions, interventions, brief_summary, detailed_description, eligibility_criteria, outcomes
    ) = row
    fields = [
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
    ]
    return "\n".join(fields).strip()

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
    label = "uncertain"
    if status == "COMPLETED":
        label = "moderate"
    elif status in {"TERMINATED", "WITHDRAWN", "SUSPENDED"}:
        label = "low"
    return "\n".join([
        f"Evidence strength: {label}",
        "Reasoning:",
        f"1. Trial status: {status or 'unknown'}.",
        f"2. Phase: {clean_multiline(phase) or 'unknown'}.",
        f"3. Study type: {clean_multiline(study_type) or 'unknown'}.",
        f"4. Enrollment: {clean_multiline(enrollment) or 'unknown'}.",
        f"5. Disease/intervention context: {clean_multiline(conditions)} | {clean_multiline(interventions)}.",
        f"6. Reported outcomes field: {clean_multiline(outcomes) or 'not available'}.",
        "Caveat: This is a heuristic assessment from registry fields, not a clinical judgment.",
    ]).strip()

def iter_master_rows(con: duckdb.DuckDBPyConnection, limit: int = 0) -> Iterable[tuple]:
    sql = """
    SELECT
        nct_id, brief_title, official_title, overall_status, phase, study_type, enrollment,
        conditions, interventions, brief_summary, detailed_description, eligibility_criteria, outcomes
    FROM trial_master
    WHERE coalesce(summary_text, '') <> ''
    """
    if limit and limit > 0:
        sql += f" LIMIT {int(limit)}"
    rel = con.sql(sql)
    while True:
        batch = rel.fetchmany(10000)
        if not batch:
            break
        for row in batch:
            yield row

def write_sft_jsonl(con: duckdb.DuckDBPyConnection, out_path: Path, limit: int, task_mix: str) -> int:
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for row in iter_master_rows(con, limit):
            input_text = build_input(row)
            task_defs = [(SFT_INSTRUCTION_EXTRACT, build_output_extract(row))]
            if task_mix == "mixed":
                task_defs.extend([
                    (SFT_INSTRUCTION_SUMMARIZE, build_output_summarize(row)),
                    (SFT_INSTRUCTION_ASSESS, build_output_assess(row)),
                ])
            for instruction, output in task_defs:
                f.write(json.dumps({"instruction": instruction, "input": input_text, "output": output}, ensure_ascii=False) + "\n")
                count += 1
    logging.info("Wrote %s (%s rows)", out_path, count)
    return count

def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    try:
        validate_inputs(args.aact_dir)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        con = create_connection(args.threads)
        create_raw_views(con, args.aact_dir)
        create_aggregates(con)
        create_trial_master(con)
        master_path, csv_path, jsonl_path = write_outputs(con, args.out_dir, args.overwrite)
        row_count = write_sft_jsonl(con, jsonl_path, args.sft_limit, args.sft_task_mix)
        logging.info("Done.")
        logging.info("trial_master.parquet: %s", master_path)
        logging.info("trial_success_from_aact.csv: %s", csv_path)
        logging.info("biomed_sft_from_aact.jsonl: %s (%d records)", jsonl_path, row_count)
        return 0
    except Exception as exc:
        logging.exception("Pipeline failed: %s", exc)
        return 1

if __name__ == "__main__":
    sys.exit(main())
