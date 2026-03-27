import unittest
from pathlib import Path
from types import SimpleNamespace

from train_unsloth_lora import (
    build_training_text,
    format_example,
    load_jsonl_rows,
    merge_and_save_model,
    parse_args,
    save_artifacts,
    validate_row,
)


class TestTrainScriptData(unittest.TestCase):
    def test_validate_row_requires_instruction_input_output(self):
        bad = {"instruction": "x", "input": "y"}
        with self.assertRaises(ValueError):
            validate_row(bad, line_no=1)

    def test_format_example_uses_expected_template(self):
        row = {"instruction": "I", "input": "N", "output": "O"}
        text = format_example(row)
        self.assertIn("### Instruction:", text)
        self.assertIn("### Input:", text)
        self.assertIn("### Response:", text)

    def test_parse_args_defaults(self):
        args = parse_args([])
        self.assertTrue(str(args.train_file).replace("\\", "/").endswith("data/dataset/sft_train.jsonl"))
        self.assertEqual(args.model_name, "unsloth/Qwen2.5-1.5B-Instruct")
        self.assertTrue(args.load_in_4bit)
        self.assertEqual(args.lora_r, 16)
        self.assertIsNone(args.merge_and_save)

    def test_parse_args_supports_merge_and_save_path(self):
        args = parse_args(["--merge-and-save", "outputs/merged_model"])
        self.assertTrue(str(args.merge_and_save).replace("\\", "/").endswith("outputs/merged_model"))

    def test_load_jsonl_rows_loads_rows(self):
        tmp_dir = Path("tests/_tmp")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        path = tmp_dir / "rows.jsonl"
        path.write_text('{"instruction":"i","input":"x","output":"y"}\n', encoding="utf-8")
        rows = load_jsonl_rows(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["instruction"], "i")
        path.unlink(missing_ok=True)

    def test_load_jsonl_rows_reports_line_number_on_bad_json(self):
        tmp_dir = Path("tests/_tmp")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        path = tmp_dir / "bad.jsonl"
        path.write_text('{"instruction":"i","input":"x","output":"y"}\n{"bad"\n', encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            load_jsonl_rows(path)
        self.assertIn("line 2", str(ctx.exception).lower())
        path.unlink(missing_ok=True)

    def test_build_training_text_returns_list_of_strings(self):
        rows = [{"instruction": "i", "input": "x", "output": "y"}]
        out = build_training_text(rows)
        self.assertIsInstance(out, list)
        self.assertIsInstance(out[0], str)

    def test_save_artifacts_creates_output_and_run_config(self):
        out_dir = Path("tests/_tmp/artifacts_case")
        if out_dir.exists():
            for child in out_dir.glob("**/*"):
                if child.is_file():
                    child.unlink()
            for child in sorted(out_dir.glob("**/*"), reverse=True):
                if child.is_dir():
                    child.rmdir()
            out_dir.rmdir()
        args = SimpleNamespace(output_dir=out_dir, model_name="m", lora_r=16)
        save_artifacts(args=args, model=None, tokenizer=None)
        self.assertTrue(out_dir.exists())
        self.assertTrue((out_dir / "run_config.json").exists())

    def test_merge_and_save_model_saves_merged_weights_and_tokenizer(self):
        class DummyMergedModel:
            def __init__(self):
                self.saved_to = None
                self.safe_serialization = None

            def save_pretrained(self, path, safe_serialization=False):
                self.saved_to = path
                self.safe_serialization = safe_serialization

        class DummyPeftModel:
            def __init__(self):
                self.merge_calls = 0
                self.merged = DummyMergedModel()

            def merge_and_unload(self):
                self.merge_calls += 1
                return self.merged

        class DummyTokenizer:
            def __init__(self):
                self.saved_to = None

            def save_pretrained(self, path):
                self.saved_to = path

        out_dir = Path("tests/_tmp/merged_case")
        if out_dir.exists():
            for child in out_dir.glob("**/*"):
                if child.is_file():
                    child.unlink()
            for child in sorted(out_dir.glob("**/*"), reverse=True):
                if child.is_dir():
                    child.rmdir()
            out_dir.rmdir()

        peft_model = DummyPeftModel()
        tokenizer = DummyTokenizer()
        merge_and_save_model(peft_model, tokenizer, out_dir)

        self.assertEqual(peft_model.merge_calls, 1)
        self.assertEqual(peft_model.merged.saved_to, str(out_dir))
        self.assertTrue(peft_model.merged.safe_serialization)
        self.assertEqual(tokenizer.saved_to, str(out_dir))
