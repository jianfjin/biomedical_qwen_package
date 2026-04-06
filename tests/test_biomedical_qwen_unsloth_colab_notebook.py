import json
from pathlib import Path


NOTEBOOK_PATH = Path("pipelines/model_training/biomedical_qwen_unsloth_colab.ipynb")


def _get_step9_code_source() -> str:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cells = notebook["cells"]

    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "markdown":
            continue
        source = "".join(cell.get("source", []))
        if "## 9. Save adapters + export GGUF" not in source:
            continue

        for next_cell in cells[idx + 1 :]:
            if next_cell.get("cell_type") == "code":
                return "".join(next_cell.get("source", []))
        break

    raise AssertionError("Could not find Step 9 code cell in notebook")


def test_step9_code_includes_mode_selector_and_adapter_resume_path():
    source = _get_step9_code_source()
    assert "STEP9_MODEL_SOURCE" in source
    assert "from_saved_adapter" in source
    assert "outputs/qwen2_biomed_lora_euclinic/final_adapter" in source
    assert "load_model_for_step9" in source
    assert "export_gguf" in source
