import numpy as np

from backend.app.verification import LABELS, PROMPT_LABELS, PhoneVerifier


def test_prompt_classes_cover_lookalikes_and_unknown_fallback():
    assert len(PROMPT_LABELS) == len(LABELS)
    assert {"mobile phone", "calculator", "TV remote control", "power bank", "small tablet", "wallet", "other electronic device"} == set(LABELS)
    phone_prompts = " ".join(PROMPT_LABELS[0]).lower()
    assert "held vertically" in phone_prompts
    assert "partially covered" in phone_prompts
    assert "dark screen" in phone_prompts


def test_unavailable_verifier_fails_closed():
    verifier = PhoneVerifier("cpu")
    result = verifier.classify_many(np.zeros((80, 80, 3), dtype=np.uint8), [(10, 10, 50, 50)])[0]
    assert result.accepted is False
    assert result.label == "unknown object"
    assert result.reason == "verifier_unavailable"
