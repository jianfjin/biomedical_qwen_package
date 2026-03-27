Biomedical package contents

1. biomedical_qwen_unsloth_colab.ipynb
   Colab notebook for fine-tuning a small Qwen-family model with Unsloth.

2. biomedical_evaluation.py
   Evaluation script for:
   - PubMedQA-style classification
   - Trial-success classification

3. biomed_sft_sample.jsonl
   Sample supervised fine-tuning dataset in JSONL format.
   Required fields:
   - instruction
   - input
   - output

4. trial_success_sample.csv
   Sample tabular dataset for trial-success evaluation.
   Typical fields:
   - trial_id
   - label
   - phase
   - disease
   - intervention
   - summary

Suggested next steps
- Replace the sample JSONL with your PubMed / ClinicalTrials-derived instruction data.
- Replace the sample CSV with your evaluation split.
- Keep labels binary for trial-success classification unless you update the evaluation code.
