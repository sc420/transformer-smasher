from transformer_smasher.internal.hf.model_card import model_card
from transformer_smasher.internal.models import LLAMA_1B, QWEN_3B, SMOLLM2_360M


def test_model_card_keeps_onnx_data_name() -> None:
    card = model_card(LLAMA_1B)
    assert "model.onnx.data" in card
    assert "smash inputs" in card
    assert "Built with Llama." in card
    assert "meta-llama/Llama-3.2-1B-Instruct" in card
    assert "license: llama3.2" in card
    assert "`LICENSE.txt`" in card
    assert "`NOTICE`" in card


def test_model_card_apache_lists_base_license() -> None:
    card = model_card(SMOLLM2_360M)
    assert "license: apache-2.0" in card
    assert "Built with Llama." not in card
    assert "`LICENSE`" in card
    assert "`LICENSE.txt`" not in card


def test_model_card_qwen_3b_uses_research_license() -> None:
    card = model_card(QWEN_3B)
    assert "license: other" in card
    assert "license_name: qwen-research" in card
    assert "Qwen/Qwen2.5-3B-Instruct" in card
