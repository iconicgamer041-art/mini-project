from __future__ import annotations

from pydantic import BaseModel, Field


class DetectionBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    x1_norm: float
    y1_norm: float
    x2_norm: float
    y2_norm: float
    confidence: float = Field(ge=0, le=1)
    confidence_percent: float
    class_name: str = "cell phone"
    track_id: int | None = None
    confirmed: bool
    verification_score: float | None = None
    verification_label: str = "unknown object"
    verification_margin: float | None = None


class CandidateVerification(BaseModel):
    detector_confidence: float
    verification_label: str
    verification_score: float | None = None
    verification_margin: float | None = None
    verification_status: str
    verification_reason: str
    box: tuple[float, float, float, float]


class FrameResponse(BaseModel):
    camera_id: str
    model: str | None
    device: str | None
    model_ready: bool
    frame_width: int
    frame_height: int
    camera_fps: float | None
    processing_fps: float | None
    processing_ms: float | None
    current_detection_count: int
    candidate_detection_count: int
    raw_candidate_detection_count: int = 0
    unverified_detection_count: int = 0
    verification_model: str | None = None
    verification_status: str = "unavailable"
    candidate_verification: list[CandidateVerification] = []
    detections: list[DetectionBox]
    visible_people_count: int = 0
    person_detection_status: str = "unavailable"
    person_confidence_threshold: float | None = None
    mean_person_confidence: float | None = None
    person_detections: list[dict] = []
    events_created: int
    gpu_memory_used_mb: float | None
    error: str | None = None


class ClassroomSessionStart(BaseModel):
    camera_id: str = Field(min_length=1, max_length=128)
    camera_name: str = Field(default="Camera", max_length=128)


class ClassroomSessionAction(BaseModel):
    action: str = Field(pattern="^(pause|resume|end)$")


class SettingsResponse(BaseModel):
    model: str
    device: str
    confidence: float
    iou: float
    max_detections: int
    imgsz: int
    tile: int
    tile_overlap: float
    tile_batch: int
    confirm_frames: int
    processing_fps_default: int = 3
    evidence_enabled: bool
