from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np


class EvidenceService:
    """Stores a phone-centered crop only; no full classroom frame is written."""

    def __init__(self, directory: Path, enabled: bool = False):
        self.directory = directory
        self.enabled = enabled

    def save_phone_crop(self, frame: np.ndarray, box: tuple[float, float, float, float], margin: float = 0.35) -> str | None:
        if not self.enabled:
            return None
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = box
        pad_x, pad_y = (x2 - x1) * margin, (y2 - y1) * margin
        left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
        right, bottom = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
        if right <= left or bottom <= top:
            return None
        crop = frame[top:bottom, left:right]
        self.directory.mkdir(parents=True, exist_ok=True)
        name = f"{uuid4().hex}.jpg"
        destination = self.directory / name
        if not cv2.imwrite(str(destination), crop, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            return None
        return name
