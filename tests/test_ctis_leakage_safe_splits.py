from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

from pipelines.data_processing.ctis_leakage_safe_splits import (
    assign_time_splits,
    build_trial_master_rows,
    load_ctis_rows,
    main,
    map_status_to_label,
    resolve_split_date,
    validate_required_columns,
    write_manifest,
    write_sft_jsonl,
    write_split_ids,
    write_trial_success_csvs,
)


FIXTURE_CSV = Path("tests/fixtures/ctis_trials_small.csv")


class TmpCaseMixin:
    def case_dir(self, name: str) -> Path:
        path = Path("tests/_tmp/ctis_pipeline") / name
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True, exist_ok=True)
        return path


class TestCtisCoreRules(unittest.TestCase):
    def test_map_status_completed_is_positive(self):
        self.assertEqual(map_status_to_label("Completed"), 1)

    def test_map_status_ended_is_positive(self):
        self.assertEqual(map_status_to_label("Ended"), 1)

    def test_map_status_terminated_is_negative(self):
        self.assertEqual(map_status_to_label("Terminated"), 0)

    def test_map_status_unknown_is_none(self):
        self.assertIsNone(map_status_to_label("Authorised, recruitment pending"))

    def test_resolve_split_date_prefers_end_date(self):
        value = resolve_split_date(end_date="15/03/2026", last_updated="20/03/2026", start_date="10/03/2026")
        self.assertEqual(value, "2026-03-15")

    def test_resolve_split_date_fallback_to_last_updated(self):
        value = resolve_split_date(end_date="", last_updated="20/03/2026", start_date="10/03/2026")
        self.assertEqual(value, "2026-03-20")


def _row(trial_id: str, split_date: str) -> dict[str, str]:
    return {"trial_id": trial_id, "split_date": split_date}


class TestSplitBoundaries(unittest.TestCase):
    def test_assign_time_splits_has_no_overlap(self):
        rows = [_row(f"T{i:03d}", f"2026-01-{i:02d}") for i in range(1, 21)]
        splits = assign_time_splits(rows, valid_ratio=0.1, test_ratio=0.1)
        self.assertEqual(len(set(splits["train"]) & set(splits["valid"])), 0)
        self.assertEqual(len(set(splits["train"]) & set(splits["test"])), 0)
        self.assertEqual(len(set(splits["valid"]) & set(splits["test"])), 0)

    def test_assign_time_splits_uses_latest_for_test(self):
        rows = [_row(f"T{i:03d}", f"2026-01-{i:02d}") for i in range(1, 11)]
        splits = assign_time_splits(rows, valid_ratio=0.2, test_ratio=0.2)
        self.assertEqual(splits["test"], ["T009", "T010"])


class TestInputValidation(unittest.TestCase):
    def test_validate_required_columns_raises_with_missing(self):
        with self.assertRaises(ValueError):
            validate_required_columns({"Trial number", "Overall trial status"})


class TestCanonicalRows(unittest.TestCase):
    def test_build_trial_master_rows_sets_label_and_split_date(self):
        rows = [
            {
                "Trial number": "X-001",
                "Protocol code": "PROTO-X",
                "Title of the trial": "A trial",
                "Overall trial status": "Completed",
                "Medical conditions": "Condition",
                "Trial phase": "Phase II",
                "Product": "Drug A",
                "Primary endpoint": "Primary",
                "Secondary endpoints": "Secondary",
                "Number of participants enrolled": "100",
                "Start date": "01/03/2026",
                "End date": "10/03/2026",
                "Last updated": "12/03/2026",
                "Sponsor type": "Hospital",
                "Trial region": "EEA",
            }
        ]
        out = build_trial_master_rows(rows)
        self.assertEqual(out[0]["label"], 1)
        self.assertEqual(out[0]["split_date"], "2026-03-10")


class TestWriters(unittest.TestCase, TmpCaseMixin):
    def test_write_split_ids_and_trial_success(self):
        out_dir = self.case_dir("writer_case")
        try:
            raw_rows = load_ctis_rows(FIXTURE_CSV)
            canonical = build_trial_master_rows(raw_rows)
            splits = assign_time_splits(canonical, valid_ratio=0.2, test_ratio=0.2)
            split_sizes = write_split_ids(out_dir, splits)
            trial_counts = write_trial_success_csvs(out_dir, canonical, splits)

            self.assertEqual(sum(split_sizes.values()), len(canonical))
            self.assertTrue((out_dir / "split_ids" / "train_trial_ids.txt").exists())
            self.assertTrue((out_dir / "trial_success_train.csv").exists())
            self.assertTrue((out_dir / "trial_success_valid.csv").exists())
            self.assertTrue((out_dir / "trial_success_test.csv").exists())
            self.assertGreaterEqual(trial_counts["train"], 1)

            header = (out_dir / "trial_success_train.csv").read_text(encoding="utf-8").splitlines()[0]
            self.assertIn("trial_id", header)
            self.assertIn("label", header)
            self.assertIn("phase", header)
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

    def test_write_sft_and_manifest(self):
        out_dir = self.case_dir("manifest_case")
        try:
            raw_rows = load_ctis_rows(FIXTURE_CSV)
            canonical = build_trial_master_rows(raw_rows)
            splits = assign_time_splits(canonical, valid_ratio=0.2, test_ratio=0.2)

            sft_counts = write_sft_jsonl(out_dir, canonical, splits, task_mix="extract")
            manifest = {"split_sizes": {"train": 6, "valid": 2, "test": 2}, "sft_rows": sft_counts}
            write_manifest(out_dir, manifest)

            self.assertTrue((out_dir / "sft_train.jsonl").exists())
            self.assertTrue((out_dir / "sft_valid.jsonl").exists())
            self.assertTrue((out_dir / "split_manifest.json").exists())
            loaded = json.loads((out_dir / "split_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("split_sizes", loaded)
            self.assertIn("sft_rows", loaded)
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)


class TestCliEndToEnd(unittest.TestCase, TmpCaseMixin):
    def test_main_end_to_end_fixture(self):
        out_dir = self.case_dir("cli_case")
        try:
            exit_code = main(
                [
                    "--input-csv",
                    str(FIXTURE_CSV),
                    "--out-dir",
                    str(out_dir),
                    "--valid-ratio",
                    "0.2",
                    "--test-ratio",
                    "0.2",
                    "--split-mode",
                    "time",
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue((out_dir / "split_manifest.json").exists())
            self.assertTrue((out_dir / "sft_train.jsonl").exists())
            self.assertTrue((out_dir / "trial_success_test.csv").exists())
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

    def test_overwrite_guard(self):
        out_dir = self.case_dir("overwrite_case")
        try:
            first = main(
                [
                    "--input-csv",
                    str(FIXTURE_CSV),
                    "--out-dir",
                    str(out_dir),
                    "--valid-ratio",
                    "0.2",
                    "--test-ratio",
                    "0.2",
                    "--split-mode",
                    "time",
                ]
            )
            second = main(
                [
                    "--input-csv",
                    str(FIXTURE_CSV),
                    "--out-dir",
                    str(out_dir),
                    "--valid-ratio",
                    "0.2",
                    "--test-ratio",
                    "0.2",
                    "--split-mode",
                    "time",
                ]
            )
            overwrite = main(
                [
                    "--input-csv",
                    str(FIXTURE_CSV),
                    "--out-dir",
                    str(out_dir),
                    "--valid-ratio",
                    "0.2",
                    "--test-ratio",
                    "0.2",
                    "--split-mode",
                    "time",
                    "--overwrite",
                ]
            )
            self.assertEqual(first, 0)
            self.assertEqual(second, 2)
            self.assertEqual(overwrite, 0)
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

