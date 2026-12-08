from __future__ import annotations

import hmac
import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .config import settings
from .database import DetectionStore
from .detection import DetectionService
from .evidence import EvidenceService
from .schemas import ClassroomSessionAction, ClassroomSessionStart, FrameResponse, SettingsResponse

logger = logging.getLogger("classwatch.api")

store = DetectionStore(settings.database_path)
# The on-disk environment variable is intentionally not enough to enable evidence at boot.
# An administrator must authorize it through the protected endpoint after confirming consent.
evidence = EvidenceService(settings.evidence_dir, enabled=False)
detector = DetectionService(settings, store, evidence)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Bind and serve the API immediately. Model download/initialization can take
    # a while (or fail when weights are unavailable); health remains explicit.
    model_task = asyncio.create_task(asyncio.to_thread(detector.load_model))
    yield
    if not model_task.done():
        model_task.cancel()


app = FastAPI(title="Classwatch Phone Detection API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=False, allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"], allow_headers=["*"])


@app.exception_handler(Exception)
async def log_unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
    """Keep unexpected API failures correlated in logs without exposing internals."""
    request_id = uuid.uuid4().hex
    logger.exception("Unhandled API exception request_id=%s method=%s path=%s", request_id, request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": {"message": "Internal server error", "request_id": request_id}})


def require_admin(authorization: str | None = Header(default=None)) -> None:
    if not settings.admin_token or settings.admin_token == "replace-with-a-long-random-secret":
        raise HTTPException(status_code=503, detail="Administrator token is not configured. Set CLASSWATCH_ADMIN_TOKEN in backend/.env.")
    supplied = (authorization or "").removeprefix("Bearer ")
    if not hmac.compare_digest(supplied, settings.admin_token):
        raise HTTPException(status_code=401, detail="Administrator authorization required.")


@app.get("/api/v1/health")
def health() -> dict:
    gpu = detector.gpu_status()
    status = "ready" if detector.ready else ("model_loading" if detector.model_loading else "model_unavailable")
    return {"status": status, "model_ready": detector.ready, "model_loading": detector.model_loading,
        "model": settings.model, "phone_class": "cell phone", "phone_class_id": detector.phone_class_id,
        "person_class": "person", "person_class_id": detector.person_class_id,
        "person_confidence_threshold": settings.person_confidence,
        "device": f"cuda:{detector.device}" if detector.device and detector.device != "cpu" else detector.device,
        "fp16": detector.half, "gpu": gpu, "error": detector.model_error,
        "verification": {"enabled": settings.verifier_enabled, "ready": bool(detector.verifier and detector.verifier.ready),
            "model": settings.verifier_model, "threshold": settings.verifier_threshold, "margin": settings.verifier_margin,
            "error": detector.verifier.error if detector.verifier else ("disabled by configuration" if not settings.verifier_enabled else "not initialized")},
        "evidence_enabled": evidence.enabled, "timestamp": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()}


@app.get("/api/v1/settings", response_model=SettingsResponse)
def read_settings() -> dict:
    return {"model": settings.model, "device": f"cuda:{detector.device}" if detector.device and detector.device != "cpu" else (detector.device or settings.device),
        "confidence": settings.confidence, "iou": settings.iou, "max_detections": settings.max_detections, "imgsz": settings.imgsz,
        "tile": settings.tile, "tile_overlap": settings.tile_overlap, "tile_batch": settings.tile_batch,
        "confirm_frames": settings.confirm_frames, "processing_fps_default": 3, "evidence_enabled": evidence.enabled}


@app.post("/api/v1/ai-tests/infer")
async def diagnostic_inference(file: UploadFile = File(...), thresholds: str = Query(default="0.10,0.15,0.20,0.25,0.35"),
    imgsz: int = Query(default=640, ge=320, le=2048), tile: int = Query(default=0, ge=0, le=2048),
    save_debug: bool = Query(default=True), verification_threshold: float = Query(default=settings.verifier_threshold, ge=0.01, le=0.99),
    verification_margin: float = Query(default=settings.verifier_margin, ge=0, le=0.99)) -> dict:
    """Unfiltered all-class diagnostic for an uploaded still or camera frame."""
    if not detector.ready:
        raise HTTPException(status_code=503, detail={"message": "YOLO model is unavailable", "error": detector.model_error})
    try:
        threshold_values = [float(value.strip()) for value in thresholds.split(",") if value.strip()]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Thresholds must be comma-separated numbers from 0.01 through 0.99.") from exc
    if not threshold_values or any(not 0.01 <= value <= 0.99 for value in threshold_values):
        raise HTTPException(status_code=400, detail="Thresholds must be comma-separated numbers from 0.01 through 0.99.")
    if file.content_type not in {"image/jpeg", "image/png", "image/webp", "application/octet-stream"}:
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, or WEBP image/camera frame.")
    content = await file.read()
    if not content or len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413 if content else 400, detail="Image must be non-empty and no larger than 25 MB.")
    frame = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="OpenCV could not decode the uploaded image.")
    try:
        return await run_in_threadpool(detector.diagnose, frame, threshold_values, imgsz, tile, save_debug, verification_threshold, verification_margin)
    except RuntimeError as exc:
        if str(exc) == "inference_busy":
            raise HTTPException(status_code=429, detail="Inference is busy. Wait and retry the diagnostic.") from exc
        logger.exception("AI diagnostic inference failed for upload=%s", file.filename or "unnamed")
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/v1/cameras/{camera_id}/frames", response_model=FrameResponse)
async def detect_frame(camera_id: str, request: Request,
    camera_fps: float | None = Query(default=None, ge=0, le=240),
    camera_name: str = Query(default="", max_length=128),
    confidence: float | None = Query(default=None, ge=0.001, le=0.99),
    imgsz: int | None = Query(default=None, ge=320, le=2048),
    tile: int | None = Query(default=None, ge=0, le=2048),
    confirm_frames: int | None = Query(default=None, ge=1, le=10),
    cooldown_seconds: int | None = Query(default=None, ge=0, le=3600),
    verification_threshold: float | None = Query(default=None, ge=0.01, le=0.99),
    verification_margin: float | None = Query(default=None, ge=0, le=0.99),
    track: bool = Query(default=True)) -> dict:
    if not detector.ready:
        raise HTTPException(status_code=503, detail={"message": "YOLO model is unavailable", "error": detector.model_error})
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type not in {"image/jpeg", "image/png", "application/octet-stream"}:
        raise HTTPException(status_code=415, detail="Send a JPEG or PNG frame as the raw request body.")
    body = await request.body()
    if not body or len(body) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413 if body else 400, detail="Frame must be non-empty and no larger than 25 MB.")
    frame = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="OpenCV could not decode the submitted frame.")
    try:
        result = await run_in_threadpool(detector.process, camera_id, frame, camera_fps,
            camera_name=camera_name, confidence=confidence, imgsz=imgsz, tile=tile, confirm_frames=confirm_frames, cooldown_seconds=cooldown_seconds, track=track,
            verification_threshold=verification_threshold, verification_margin=verification_margin)
        session = store.active_session(camera_id)
        if session:
            await run_in_threadpool(store.record_observation, session["session_id"], result["visible_people_count"],
                result["mean_person_confidence"], result["current_detection_count"], frame.shape[1], frame.shape[0])
        return result
    except RuntimeError as exc:
        if str(exc) == "inference_busy":
            raise HTTPException(status_code=429, detail="Inference is busy. Drop this frame and submit the newest frame shortly.") from exc
        logger.exception("Camera inference failed camera_id=%s", camera_id)
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/v1/cameras")
def cameras() -> list[dict]:
    return detector.camera_status()


@app.post("/api/v1/classroom/sessions")
def start_classroom_session(payload: ClassroomSessionStart) -> dict:
    try:
        return store.start_session(payload.camera_id, payload.camera_name)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/v1/classroom/sessions")
def classroom_sessions(limit: int = Query(default=50, ge=1, le=200)) -> dict:
    return {"items": store.list_sessions(limit)}


@app.get("/api/v1/classroom/sessions/active")
def active_classroom_session(camera_id: str = Query(..., min_length=1, max_length=128)) -> dict | None:
    session = store.current_session(camera_id)
    return store.get_session_report(session["session_id"]) if session else None


@app.get("/api/v1/classroom/sessions/{session_id}")
def classroom_session_report(session_id: str) -> dict:
    result = store.get_session_report(session_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Classroom session not found.")
    return result


@app.post("/api/v1/classroom/sessions/{session_id}/action")
def classroom_session_action(session_id: str, payload: ClassroomSessionAction) -> dict:
    result = store.update_session_status(session_id, payload.action)
    if result is None:
        past = {"pause": "paused", "resume": "resumed", "end": "ended"}[payload.action]
        raise HTTPException(status_code=409, detail=f"Session cannot be {past} from its current state.")
    report = store.get_session_report(session_id)
    return report or result


@app.delete("/api/v1/classroom/sessions/{session_id}")
def delete_classroom_session(session_id: str, _: None = Depends(require_admin)) -> dict:
    if not store.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Classroom session not found.")
    return {"deleted": True, "session_id": session_id}


@app.get("/api/v1/summary")
def summary() -> dict:
    cameras_now = detector.camera_status()
    active = sum(1 for camera in cameras_now if camera["status"] == "active")
    return store.summary(active, detector.visible_count())


@app.get("/api/v1/detections")
def detections(limit: int = Query(default=25, ge=1, le=100), offset: int = Query(default=0, ge=0), camera_id: str | None = None, search: str | None = Query(default=None, max_length=120), date_from: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"), date_to: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")) -> dict:
    rows = store.list_events(limit=limit, offset=offset, camera_id=camera_id, search=search, date_from=date_from, date_to=date_to)
    return {"items": [{"id": row["id"], "camera_id": row["camera_id"], "camera_name": row["camera_name"], "track_id": row["track_id"], "occurred_at": row["occurred_at"], "confidence": row["confidence"], "confidence_percent": round(row["confidence"] * 100, 1), "evidence_available": bool(row["evidence_path"])} for row in rows], "total": store.count_events(camera_id=camera_id, search=search, date_from=date_from, date_to=date_to), "cameras": store.camera_options()}


@app.get("/api/v1/admin/evidence")
def evidence_status(_: None = Depends(require_admin)) -> dict:
    return {"enabled": evidence.enabled, "default_enabled": False, "storage": "private phone-centered crops"}


@app.put("/api/v1/admin/evidence")
def update_evidence(enabled: bool = Query(...), consent_confirmed: bool = Query(default=False), _: None = Depends(require_admin)) -> dict:
    if enabled and not consent_confirmed:
        raise HTTPException(status_code=400, detail="Confirm appropriate classroom consent before enabling photographic evidence.")
    evidence.enabled = enabled
    return {"enabled": evidence.enabled, "message": "Evidence preference updated. Only confirmed detection phone-crops are stored." if enabled else "Evidence capture is disabled."}


@app.get("/api/v1/admin/evidence/{filename}")
def read_evidence(filename: str, _: None = Depends(require_admin)) -> Response:
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid evidence file name.")
    path = settings.evidence_dir / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Evidence not found.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@app.get("/api/v1/admin/detections/{event_id}/evidence")
def read_event_evidence(event_id: int, _: None = Depends(require_admin)) -> Response:
    filename = store.evidence_path(event_id)
    if not filename:
        raise HTTPException(status_code=404, detail="No evidence is stored for this event.")
    path = settings.evidence_dir / Path(filename).name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Evidence file not found.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@app.delete("/api/v1/admin/detections")
def delete_detection_data(_: None = Depends(require_admin)) -> dict:
    store.delete_events()
    sessions_removed = store.delete_sessions()
    removed_files = 0
    if settings.evidence_dir.exists():
        for path in settings.evidence_dir.glob("*.jpg"):
            path.unlink(missing_ok=True)
            removed_files += 1
    return {"deleted": True, "classroom_sessions_removed": sessions_removed, "evidence_files_removed": removed_files}


@app.delete("/api/v1/admin/evidence")
def delete_evidence_files(_: None = Depends(require_admin)) -> dict:
    removed_files = 0
    if settings.evidence_dir.exists():
        for path in settings.evidence_dir.glob("*.jpg"):
            path.unlink(missing_ok=True)
            removed_files += 1
    store.clear_evidence_paths()
    return {"deleted": True, "evidence_files_removed": removed_files}
