import unittest

from train_unsloth_lora import format_example, validate_row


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
