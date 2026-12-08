from __future__ import annotations

import threading
import logging
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


LABELS = (
    "mobile phone",
    "calculator",
    "TV remote control",
    "power bank",
    "small tablet",
    "wallet",
    "other electronic device",
)
PROMPT_LABELS = (
    ("a close-up photo of a mobile phone or smartphone", "a cell phone being held in a person's hand", "a photo of a smartphone held vertically", "a partially covered mobile phone", "a mobile phone lying on a desk with a dark screen"),
    ("a close-up photo of a handheld calculator with number buttons", "a calculator held in a person's hand", "a scientific calculator with keypad"),
    ("a close-up photo of a television remote control", "a TV remote held in someone's hand", "a remote control with many buttons"),
    ("a close-up photo of a portable power bank battery", "a power bank held in a hand", "a rectangular portable battery charger"),
    ("a close-up photo of a small tablet computer", "a person holding a small tablet", "a compact touch-screen tablet device"),
    ("a close-up photo of a wallet", "a wallet held in a person's hand", "a small folding wallet"),
    ("a close-up photo of another electronic device", "a handheld electronic device", "a small electronic object with buttons"),
)
PROMPTS = tuple(prompt for label_prompts in PROMPT_LABELS for prompt in label_prompts)
PROMPT_CLASS_IDS = tuple(index for index, label_prompts in enumerate(PROMPT_LABELS) for _ in label_prompts)
logger = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    label: str
    score: float
    margin: float
    accepted: bool
    reason: str


class PhoneVerifier:
    """Zero-shot CLIP crop verifier. Similarities are not calibrated accuracy."""

    def __init__(self, device: str, threshold: float = 0.45, min_margin: float = 0.08, model_id: str = "openai/clip-vit-base-patch32"):
        self.device = device
        self.threshold = threshold
        self.min_margin = min_margin
        self.model_id = model_id
        self.model: Any | None = None
        self.processor: Any | None = None
        self.error: str | None = None
        self.lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self.model is not None and self.processor is not None and self.error is None

    def load(self) -> None:
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
            self.processor = CLIPProcessor.from_pretrained(self.model_id)
            self.model = CLIPModel.from_pretrained(self.model_id).to(self.device)
            self.model.eval()
            self.torch = torch
            self.error = None
        except Exception as exc:
            self.model = self.processor = None
            self.error = f"{type(exc).__name__}: {exc}"
            logger.exception("Phone verifier initialization failed (model=%s, device=%s)", self.model_id, self.device)

    def classify(self, frame: np.ndarray, box: tuple[float, float, float, float]) -> VerificationResult:
        return self.classify_many(frame, [box])[0]

    def classify_many(self, frame: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> list[VerificationResult]:
        if not self.ready:
            return [VerificationResult("unknown object", 0.0, 0.0, False, "verifier_unavailable") for _ in boxes]
        height, width = frame.shape[:2]
        crops = []
        valid = []
        for index, (x1, y1, x2, y2) in enumerate(boxes):
            # Score a tight object crop and a wider contextual crop. The latter
            # retains hand/use cues for partly covered classroom phones.
            for context in (0.22, 0.80):
                pad_x, pad_y = (x2 - x1) * context, (y2 - y1) * context
                left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
                right, bottom = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
                crop = frame[top:bottom, left:right]
                if crop.size < 48 or crop.shape[0] < 4 or crop.shape[1] < 4:
                    continue
                valid.append((index, context))
                crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        output = [VerificationResult("unknown object", 0.0, 0.0, False, "invalid_crop") for _ in boxes]
        if not crops:
            return output
        with self.lock:
            try:
                inputs = self.processor(text=list(PROMPTS), images=crops, return_tensors="pt", padding=True)
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                with self.torch.inference_mode():
                    prompt_logits = self.model(**inputs).logits_per_image.float().cpu().numpy()
            except Exception:
                logger.exception("Phone verifier inference failed (model=%s, device=%s, candidates=%d, frame=%s)",
                    self.model_id, self.device, len(boxes), frame.shape)
                raise
        # Prompt ensemble reduces sensitivity to one phrase and gives each semantic
        # class equal weight regardless of the number of prompt variants.
        logits = np.stack([prompt_logits[:, np.asarray(PROMPT_CLASS_IDS) == index].max(axis=1) for index in range(len(LABELS))], axis=1)
        logits_by_candidate: dict[int, list[np.ndarray]] = {}
        for logits_row, (original_index, _) in zip(logits, valid):
            logits_by_candidate.setdefault(original_index, []).append(logits_row)
        probabilities_by_candidate = {index: torch_softmax(np.mean(rows, axis=0, keepdims=True))[0] for index, rows in logits_by_candidate.items()}
        for original_index, row in probabilities_by_candidate.items():
            order = np.argsort(row)[::-1]
            best, second = int(order[0]), int(order[1])
            score, margin = float(row[best]), float(row[best] - row[second])
            label = LABELS[best] if score >= 0.18 else "unknown object"
            accepted = best == 0 and label == "mobile phone" and score >= self.threshold and margin >= self.min_margin
            reason = "phone_verified" if accepted else ("phone_score_below_threshold" if best == 0 else f"classified_as_{label.replace(' ', '_')}" if label != "unknown object" else "unknown_object")
            output[original_index] = VerificationResult(label, score, margin, accepted, reason)
        return output


def torch_softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)
