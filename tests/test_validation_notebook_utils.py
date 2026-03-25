import unittest

from validation_notebook_utils import build_trial_prompt, parse_trial_prediction


class TestTrialParsing(unittest.TestCase):
    def test_build_trial_prompt_includes_key_fields(self):
        row = {
            "trial_id": "NCTX",
            "phase": "PHASE2",
            "disease": "Cancer",
            "intervention": "DrugA",
            "summary": "Randomized study",
        }
        prompt = build_trial_prompt(row)
        self.assertIn("Trial ID: NCTX", prompt)
        self.assertIn("Phase: PHASE2", prompt)
        self.assertIn("Disease: Cancer", prompt)

    def test_parse_trial_prediction_reads_valid_json(self):
        raw = '{"label": 1, "score": 0.82, "rationale": "strong phase"}'
        out = parse_trial_prediction(raw)
        self.assertEqual(out["label"], 1)
        self.assertAlmostEqual(out["score"], 0.82, places=3)
