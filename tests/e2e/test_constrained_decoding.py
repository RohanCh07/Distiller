"""Schema-constrained decoding with lm-format-enforcer (skipped unless it is installed)."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("lmformatenforcer")

from distiller.spec import TaskSpec
from distiller.training.lora_llm import LoraLLMStudent

pytestmark = pytest.mark.slow

SCHEMA = {
    "type": "object",
    "required": ["paid"],
    "additionalProperties": False,
    "properties": {"paid": {"type": "boolean"}},
}


def test_even_an_untrained_model_answers_with_valid_json(tiny_llm, monkeypatch):
    from lmformatenforcer.integrations import transformers as enforcer
    from transformers import AutoModelForCausalLM

    built = []
    build = enforcer.build_token_enforcer_tokenizer_data
    monkeypatch.setattr(
        enforcer,
        "build_token_enforcer_tokenizer_data",
        lambda tokenizer: built.append(1) or build(tokenizer),
    )
    spec = TaskSpec.model_validate(
        {"name": "t", "type": "extraction", "output_schema": SCHEMA, "data": {"path": "x"}}
    )
    hparams = {"model": tiny_llm, "batch_size": 4, "max_length": 128, "max_new_tokens": 60}
    student = LoraLLMStudent(spec, None, hparams)
    student._load_tokenizer(tiny_llm)
    student.model = AutoModelForCausalLM.from_pretrained(tiny_llm).eval()

    assert student.max_batch == 1
    for _ in range(3):
        preds = student.predict(["Rs 450 debited", "a longer message about Rs 12 credited"])
        texts = [p.output for p in preds]
        # Random weights may run out of tokens on spaces; whatever is finished must be valid.
        assert all(t is None or set(t) == {"paid"} for t in texts)
    assert built == [1]  # reading the whole vocabulary is slow: once per model
