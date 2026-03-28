from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.data_processing.rebalance_aact_sft import (
    EVIDENCE_INSTRUCTION,
    extract_evidence_label,
    main,
    partition_rows,
    select_rebalanced_evidence_rows,
)


def _evidence_row(idx: int, label: str) -> dict[str, str]:
    return {
        "instruction": EVIDENCE_INSTRUCTION,
        "input": f"Trial ID: NCT{idx:08d}\nStatus: mock",
        "output": f"Evidence strength: {label}\nReasoning:\n1. mock",
    }


def _extract_row(idx: int) -> dict[str, str]:
    return {
        "instruction": "Extract the key clinical trial attributes in a concise structured format.",
        "input": f"Trial ID: NCT{idx:08d}",
        "output": "Disease: mock",
    }


class TestParsing(unittest.TestCase):
    def test_extract_evidence_label_reads_prefix(self):
        output = "Evidence strength: moderate\nReasoning:\n1. status"
        self.assertEqual(extract_evidence_label(output), "moderate")

    def test_extract_evidence_label_rejects_unknown(self):
        with self.assertRaises(ValueError):
            extract_evidence_label("Evidence strength: high")

    def test_partition_rows_separates_evidence(self):
        rows = [
            _extract_row(1),
            _evidence_row(1, "low"),
        ]
        fixed_rows, evidence_rows = partition_rows(rows)
        self.assertEqual(len(fixed_rows), 1)
        self.assertEqual(len(evidence_rows), 1)


class TestSelection(unittest.TestCase):
    def test_rebalance_is_deterministic_for_seed(self):
        evidence_rows = (
            [_evidence_row(i, "uncertain") for i in range(100, 110)]
            + [_evidence_row(i, "moderate") for i in range(200, 206)]
            + [_evidence_row(i, "low") for i in range(300, 304)]
        )
        selected_a, meta_a = select_rebalanced_evidence_rows(
            evidence_rows,
            target_low=0.25,
            target_moderate=0.35,
            target_uncertain=0.40,
            seed=42,
        )
        selected_b, meta_b = select_rebalanced_evidence_rows(
            evidence_rows,
            target_low=0.25,
            target_moderate=0.35,
            target_uncertain=0.40,
            seed=42,
        )
        self.assertEqual(selected_a, selected_b)
        self.assertEqual(meta_a["after_counts"], meta_b["after_counts"])

    def test_rebalance_moves_distribution_toward_target(self):
        evidence_rows = (
            [_evidence_row(i, "uncertain") for i in range(100, 130)]
            + [_evidence_row(i, "moderate") for i in range(200, 212)]
            + [_evidence_row(i, "low") for i in range(300, 306)]
        )
        selected, meta = select_rebalanced_evidence_rows(
            evidence_rows,
            target_low=0.25,
            target_moderate=0.35,
            target_uncertain=0.40,
            seed=7,
        )
        self.assertLess(len(selected), len(evidence_rows))
        total = sum(meta["after_counts"].values())
        self.assertGreater(total, 0)
        self.assertAlmostEqual(meta["after_counts"]["low"] / total, 0.25, delta=0.06)
        self.assertAlmostEqual(meta["after_counts"]["moderate"] / total, 0.35, delta=0.06)
        self.assertAlmostEqual(meta["after_counts"]["uncertain"] / total, 0.40, delta=0.06)

    def test_rebalance_handles_missing_label_class(self):
        evidence_rows = (
            [_evidence_row(i, "moderate") for i in range(200, 220)]
            + [_evidence_row(i, "low") for i in range(300, 306)]
        )
        selected, meta = select_rebalanced_evidence_rows(
            evidence_rows,
            target_low=0.25,
            target_moderate=0.35,
            target_uncertain=0.40,
            seed=7,
        )
        self.assertGreater(len(selected), 0)
        self.assertEqual(meta["after_counts"]["uncertain"], 0)
        self.assertLessEqual(meta["after_counts"]["low"], 6)
        self.assertLessEqual(meta["after_counts"]["moderate"], 20)


class TestCliEndToEnd(unittest.TestCase):
    def setUp(self):
        self._tmp = Path(tempfile.mkdtemp(prefix="rebalance_aact_"))

    def tearDown(self):
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _write_input(self) -> Path:
        rows = []
        for idx in range(10):
            rows.append(_extract_row(idx))
            rows.append(
                {
                    "instruction": "Summarize this clinical trial for a biomedical researcher. Include disease, intervention, phase, study type, key outcomes, and major caveats.",
                    "input": f"Trial ID: NCT{idx:08d}",
                    "output": "Summary: mock",
                }
            )

        for idx in range(30):
            rows.append(_evidence_row(1000 + idx, "uncertain"))
        for idx in range(12):
            rows.append(_evidence_row(2000 + idx, "moderate"))
        for idx in range(6):
            rows.append(_evidence_row(3000 + idx, "low"))

        input_path = self._tmp / "sft_train.jsonl"
        with input_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return input_path

    def test_main_writes_outputs_and_preserves_non_evidence_rows(self):
        input_path = self._write_input()
        output_path = self._tmp / "sft_train_rebalanced.jsonl"
        manifest_path = self._tmp / "sft_rebalance_manifest.json"

        code = main(
            [
                "--input-jsonl",
                str(input_path),
                "--output-jsonl",
                str(output_path),
                "--manifest-path",
                str(manifest_path),
                "--seed",
                "42",
            ]
        )
        self.assertEqual(code, 0)
        self.assertTrue(output_path.exists())
        self.assertTrue(manifest_path.exists())

        before_rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        after_rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()]

        before_non_evidence = [r for r in before_rows if r["instruction"] != EVIDENCE_INSTRUCTION]
        after_non_evidence = [r for r in after_rows if r["instruction"] != EVIDENCE_INSTRUCTION]
        self.assertEqual(before_non_evidence, after_non_evidence)

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertIn("before_counts", manifest)
        self.assertIn("after_counts", manifest)
        self.assertGreater(manifest["before_counts"]["uncertain"], manifest["after_counts"]["uncertain"])

    def test_main_requires_overwrite_for_existing_outputs(self):
        input_path = self._write_input()
        output_path = self._tmp / "sft_train_rebalanced.jsonl"
        manifest_path = self._tmp / "sft_rebalance_manifest.json"
        output_path.write_text("", encoding="utf-8")
        manifest_path.write_text("{}", encoding="utf-8")

        code = main(
            [
                "--input-jsonl",
                str(input_path),
                "--output-jsonl",
                str(output_path),
                "--manifest-path",
                str(manifest_path),
            ]
        )
        self.assertEqual(code, 2)

    def test_main_rejects_invalid_ratio_sum(self):
        input_path = self._write_input()
        output_path = self._tmp / "sft_train_rebalanced.jsonl"
        manifest_path = self._tmp / "sft_rebalance_manifest.json"
        code = main(
            [
                "--input-jsonl",
                str(input_path),
                "--output-jsonl",
                str(output_path),
                "--manifest-path",
                str(manifest_path),
                "--target-low",
                "0.2",
                "--target-moderate",
                "0.2",
                "--target-uncertain",
                "0.2",
            ]
        )
        self.assertEqual(code, 2)
