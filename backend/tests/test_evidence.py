from pathlib import Path

import cv2
import numpy as np

from backend.app.evidence import EvidenceService


def test_evidence_stays_off_by_default_and_writes_nothing(tmp_path: Path):
    service = EvidenceService(tmp_path / "private", enabled=False)
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    assert service.save_phone_crop(frame, (100, 60, 150, 130)) is None
    assert not service.directory.exists()


def test_authorized_evidence_service_saves_only_a_phone_crop(tmp_path: Path):
    service = EvidenceService(tmp_path / "private", enabled=True)
    frame = np.full((200, 300, 3), 127, dtype=np.uint8)
    name = service.save_phone_crop(frame, (100, 60, 150, 130))
    assert name and Path(name).name == name
    stored = cv2.imread(str(service.directory / name))
    assert stored is not None
    assert stored.shape[0] < frame.shape[0]
    assert stored.shape[1] < frame.shape[1]
