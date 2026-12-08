from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / "backend" / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT
    model: str = os.getenv("CLASSWATCH_MODEL", "yolo26n.pt")
    device: str = os.getenv("CLASSWATCH_DEVICE", "auto")
    confidence: float = float(os.getenv("CLASSWATCH_CONFIDENCE", "0.25"))
    person_confidence: float = float(os.getenv("CLASSWATCH_PERSON_CONFIDENCE", "0.50"))
    verifier_enabled: bool = os.getenv("CLASSWATCH_VERIFIER_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
    verifier_model: str = os.getenv("CLASSWATCH_VERIFIER_MODEL", "openai/clip-vit-base-patch32")
    verifier_threshold: float = float(os.getenv("CLASSWATCH_VERIFIER_THRESHOLD", "0.45"))
    verifier_margin: float = float(os.getenv("CLASSWATCH_VERIFIER_MARGIN", "0.08"))
    iou: float = float(os.getenv("CLASSWATCH_IOU", "0.50"))
    max_detections: int = int(os.getenv("CLASSWATCH_MAX_DETECTIONS", "100"))
    imgsz: int = int(os.getenv("CLASSWATCH_IMGSZ", "640"))
    tile: int = int(os.getenv("CLASSWATCH_TILE", "640"))
    tile_overlap: float = float(os.getenv("CLASSWATCH_TILE_OVERLAP", "0.20"))
    tile_batch: int = int(os.getenv("CLASSWATCH_TILE_BATCH", "1"))
    confirm_frames: int = int(os.getenv("CLASSWATCH_CONFIRM_FRAMES", "3"))
    track_buffer: int = int(os.getenv("CLASSWATCH_TRACK_BUFFER", "30"))
    event_cooldown_seconds: int = int(os.getenv("CLASSWATCH_EVENT_COOLDOWN_SECONDS", "60"))
    current_ttl_seconds: float = float(os.getenv("CLASSWATCH_CURRENT_TTL_SECONDS", "1.5"))
    evidence_enabled: bool = _bool("CLASSWATCH_EVIDENCE_ENABLED", False)
    admin_token: str = os.getenv("CLASSWATCH_ADMIN_TOKEN", "")
    cors_origins: tuple[str, ...] = tuple(
        x.strip() for x in os.getenv("CLASSWATCH_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,https://genuine-arithmetic-8a7ea2.netlify.app,https://phone-detector.netlify.app").split(",") if x.strip()
    )
    database_path: Path = ROOT / "data" / "classwatch.sqlite3"
    evidence_dir: Path = ROOT / "backend" / "storage" / "evidence"

    @property
    def weights_path(self) -> Path | None:
        candidate = Path(self.model)
        if candidate.is_absolute():
            return candidate
        if candidate.suffix == ".pt":
            local = ROOT / "backend" / "models" / candidate.name
            return local if local.exists() else None
        return None


settings = Settings()
