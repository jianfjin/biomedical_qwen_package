#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
import zipfile
from dataclasses import dataclass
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

@dataclass
class InputResolution:
    input_type: str
    source_path: Path
    release_id: str
    table_paths: Dict[str, Path]
    staging_dir: Optional[Path] = None

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build biomedical datasets from AACT ZIP or folder input.")
    p.add_argument("--input", required=True, type=Path, help="AACT ZIP file or extracted folder.")
    p.add_argument("--out-dir", required=True, type=Path, help="Output root directory.")
    p.add_argument("--sft-limit", type=int, default=200_000, help="Max number of source trials for SFT generation (0 = no limit).")
    p.add_argument("--sft-task-mix", choices=["extract", "mixed"], default="mixed")
    p.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--overwrite-release", action="store_true", help="Overwrite an existing release directory if present.")
    p.add_argument("--overwrite-latest", action="store_true", help="Copy latest outputs to <out-dir>/latest, replacing existing files.")
    p.add_argument("--force", action="store_true", help="Rebuild even if this release was already processed.")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()

def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(asctime)s | %(levelname)s | %(message)s")

def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def short_hash(text: str, n: int = 12) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]

def load_state(state_path: Path) -> dict:
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {"releases": {}}

def save_state(state_path: Path, state: dict) -> None:
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

def detect_zip_member_map(zip_path: Path) -> Dict[str, str]:
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if not m.endswith("/")]
        by_base = {}
        for m in members:
            base = Path(m).name
            if base in REQUIRED_FILES and base not in by_base:
                by_base[base] = m
        missing = [f for f in REQUIRED_FILES if f not in by_base]
        if missing:
            prefixes = sorted({Path(m).parts[0] for m in members if Path(m).parts})
            raise FileNotFoundError(
                f"ZIP is missing required files: {missing}. Detected top-level entries/prefixes: {prefixes[:20]}"
            )
        return by_base

def extract_members_parallel(zip_path: Path, member_map: Dict[str, str], dest_dir: Path, max_workers: int) -> Dict[str, Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)

    def extract_one(item: Tuple[str, str]) -> Tuple[str, Path]:
        base, member = item
        out_path = dest_dir / base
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
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Input folder not found: {folder}")
    found: Dict[str, Path] = {}
    for name in REQUIRED_FILES:
        p = folder / name
        if p.exists():
            found[name] = p
    if len(found) == len(REQUIRED_FILES):
        return found
    for p in folder.rglob("*.txt"):
        base = p.name
        if base in REQUIRED_FILES and base not in found:
            found[base] = p
    missing = [f for f in REQUIRED_FILES if f not in found]
    if missing:
        raise FileNotFoundError(f"Folder input is missing required files: {missing}")
    return found

def compute_release_id_for_zip(zip_path: Path) -> str:
    sig = f"{zip_path.name}|{zip_path.stat().st_size}|{int(zip_path.stat().st_mtime)}|{sha256_file(zip_path)[:16]}"
    stem = zip_path.stem.replace(" ", "_")
    return f"{stem}_{short_hash(sig, 10)}"

def compute_release_id_for_folder(folder: Path, table_paths: Dict[str, Path]) -> str:
    parts = []
    for name in sorted(table_paths):
        p = table_paths[name]
        st = p.stat()
        parts.append(f"{name}|{st.st_size}|{int(st.st_mtime)}")
    sig = "|".join(parts)
    stem = folder.name.replace(" ", "_")
    return f"{stem}_{short_hash(sig, 10)}"

def resolve_input(input_path: Path, threads: int) -> InputResolution:
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        member_map = detect_zip_member_map(input_path)
        stage = Path(tempfile.mkdtemp(prefix="aact_stage_"))
        table_paths = extract_members_parallel(input_path, member_map, stage, max_workers=max(1, min(threads, len(member_map))))
        release_id = compute_release_id_for_zip(input_path)
        return InputResolution("zip", input_path, release_id, table_paths, stage)
    elif input_path.is_dir():
        table_paths = detect_folder_files(input_path)
        release_id = compute_release_id_for_folder(input_path, table_paths)
        return InputResolution("folder", input_path, release_id, table_paths, None)
    else:
        raise FileNotFoundError(f"Input must be a ZIP file or folder: {input_path}")

def cleanup_resolution(resolution: InputResolution) -> None:
    if resolution.staging_dir and resolution.staging_dir.exists():
        shutil.rmtree(resolution.staging_dir, ignore_errors=True)

def create_connection(threads: int) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    if threads > 0:
        con.execute(f"PRAGMA threads={threads}")
    return con

def create_raw_views(con: duckdb.DuckDBPyConnection, table_paths: Dict[str, Path]) -> None:
    for filename, full_path in table_paths.items():
        view_name = filename.replace(".txt", "")
        escaped = full_path.as_posix().replace("'", "''")
        sql = f"""
        CREATE OR REPLACE VIEW {view_name} AS
        SELECT *
        FROM read_csv_auto(
            '{escaped}',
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
        logging.info("Loaded view: %s from %s", view_name, full_path)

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
    logging.info("Created trial_master.")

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
    ])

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
    ])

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
    ])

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
    return count

def write_release_outputs(con: duckdb.DuckDBPyConnection, release_dir: Path, sft_limit: int, sft_task_mix: str) -> dict:
    release_dir.mkdir(parents=True, exist_ok=True)
    trial_master = release_dir / "trial_master.parquet"
    trial_success = release_dir / "trial_success_from_aact.csv"
    sft_jsonl = release_dir / "biomed_sft_from_aact.jsonl"
    con.execute(f"COPY trial_master TO '{trial_master.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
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
    ) TO '{trial_success.as_posix()}' (HEADER, DELIMITER ',')
    """)
    sft_rows = write_sft_jsonl(con, sft_jsonl, sft_limit, sft_task_mix)
    counts = con.execute("""
        SELECT
            count(*) AS total_trials,
            count(*) FILTER (WHERE label IS NOT NULL) AS labeled_trials,
            count(*) FILTER (WHERE label = 1) AS positive_trials,
            count(*) FILTER (WHERE label = 0) AS negative_trials
        FROM trial_master
    """).fetchone()
    return {
        "trial_master": str(trial_master),
        "trial_success_csv": str(trial_success),
        "sft_jsonl": str(sft_jsonl),
        "sft_rows": int(sft_rows),
        "total_trials": int(counts[0]),
        "labeled_trials": int(counts[1]),
        "positive_trials": int(counts[2]),
        "negative_trials": int(counts[3]),
    }

def copy_latest(release_dir: Path, out_dir: Path) -> None:
    latest_dir = out_dir / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)
    for name in ["trial_master.parquet", "trial_success_from_aact.csv", "biomed_sft_from_aact.jsonl", "manifest.json"]:
        src = release_dir / name
        if src.exists():
            shutil.copy2(src, latest_dir / name)

def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.out_dir / "pipeline_state.json"
    state = load_state(state_path)
    resolution: Optional[InputResolution] = None
    try:
        resolution = resolve_input(args.input, args.threads)
        logging.info("Resolved input as %s release_id=%s", resolution.input_type, resolution.release_id)
        if resolution.release_id in state["releases"] and not args.force:
            logging.info("Release already processed: %s", resolution.release_id)
            logging.info("Existing release_dir: %s", state["releases"][resolution.release_id]["release_dir"])
            return 0
        release_dir = args.out_dir / resolution.release_id
        if release_dir.exists():
            if not args.overwrite_release:
                raise FileExistsError(f"{release_dir} already exists. Use --overwrite-release to replace it.")
            shutil.rmtree(release_dir)
        con = create_connection(args.threads)
        create_raw_views(con, resolution.table_paths)
        create_aggregates(con)
        create_trial_master(con)
        output_meta = write_release_outputs(con, release_dir, args.sft_limit, args.sft_task_mix)
        manifest = {
            "release_id": resolution.release_id,
            "input_type": resolution.input_type,
            "source_path": str(resolution.source_path),
            "tables": {k: str(v) for k, v in resolution.table_paths.items()},
            "threads": args.threads,
            "sft_limit": args.sft_limit,
            "sft_task_mix": args.sft_task_mix,
            **output_meta,
        }
        (release_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        state["releases"][resolution.release_id] = {
            "release_dir": str(release_dir),
            "source_path": str(resolution.source_path),
            "input_type": resolution.input_type,
            "manifest": str(release_dir / "manifest.json"),
        }
        save_state(state_path, state)
        if args.overwrite_latest:
            copy_latest(release_dir, args.out_dir)
        logging.info("Done. Release written to %s", release_dir)
        return 0
    except Exception as exc:
        logging.exception("Pipeline failed: %s", exc)
        return 1
    finally:
        if resolution is not None:
            cleanup_resolution(resolution)

if __name__ == "__main__":
    sys.exit(main())
