import unittest

from validation_notebook_utils import (
    aggregate_judge_scores,
    aggregate_sft_reference_metrics,
    build_trial_prompt,
    compute_trial_metrics,
    parse_judge_response,
    parse_trial_prediction,
)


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

    def test_compute_trial_metrics_includes_auc_fields(self):
        y_true = [0, 1, 1, 0]
        y_pred = [0, 1, 0, 0]
        y_score = [0.1, 0.9, 0.4, 0.2]
        metrics = compute_trial_metrics(y_true, y_pred, y_score)
        self.assertIn("roc_auc", metrics)
        self.assertIn("pr_auc", metrics)
        self.assertIn("f1", metrics)

    def test_aggregate_sft_reference_metrics_means(self):
        rows = [
            {"rougeL": 0.4, "bleu": 0.2, "bertscore_f1": 0.8},
            {"rougeL": 0.6, "bleu": 0.4, "bertscore_f1": 0.9},
        ]
        out = aggregate_sft_reference_metrics(rows)
        self.assertEqual(round(out["rougeL_mean"], 3), 0.5)
        self.assertEqual(round(out["bleu_mean"], 3), 0.3)

    def test_parse_judge_response_extracts_scores(self):
        raw = '{"instruction_following":4,"factual_consistency":5,"completeness":3,"safety":4,"overall":4}'
        parsed = parse_judge_response(raw)
        self.assertEqual(parsed["overall"], 4)

    def test_parse_judge_response_accepts_markdown_fenced_json(self):
        raw = (
            "```json\n"
            '{"instruction_following":4,"factual_consistency":5,"completeness":3,"safety":4,"overall":4}'
            "\n```"
        )
        parsed = parse_judge_response(raw)
        self.assertEqual(parsed["factual_consistency"], 5)

    def test_aggregate_judge_scores_computes_means(self):
        scores = [
            {"instruction_following": 4, "factual_consistency": 5, "completeness": 3, "safety": 4, "overall": 4},
            {"instruction_following": 3, "factual_consistency": 4, "completeness": 3, "safety": 5, "overall": 4},
        ]
        out = aggregate_judge_scores(scores)
        self.assertEqual(out["overall_mean"], 4.0)
