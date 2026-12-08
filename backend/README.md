# Classwatch AI backend

FastAPI + OpenCV + Ultralytics/PyTorch service. The primary model is `yolo26n.pt` pretrained on COCO; `yolo26s.pt` or a custom `.pt` checkpoint can be selected through `CLASSWATCH_MODEL`. Phone candidates retain tiled inference for small classroom objects. Person counts use a separate full-frame, non-tiled pass with a configurable `CLASSWATCH_PERSON_CONFIDENCE` threshold (default `0.50`) so tile fragments are not counted as people. Person boxes are returned to the local API for count diagnostics but are not drawn over the live image, tracked, persisted, or used to identify students. Named Ultralytics weights are fetched by Ultralytics on first startup; a missing custom/local checkpoint is reported as `model_unavailable` by `/api/v1/health`.

## Windows setup

Use **64-bit Python 3.12** for Windows PyTorch support. Python 3.13 is not currently listed as supported by PyTorch on Windows. First install the CUDA-enabled PyTorch wheels, then the application requirements:

```powershell
$python312 = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
& $python312 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env
```

If you need CPU only, replace the PyTorch command with `python -m pip install torch torchvision` and set `CLASSWATCH_DEVICE=cpu` in `backend\.env`.

Check the driver and an actual CUDA operation:

```powershell
nvidia-smi
python -c "import torch; print(torch.__version__); print('CUDA:',torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"
```

Create a long random administrator token before using the evidence settings. For example:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(40))"
```

Put that value in `CLASSWATCH_ADMIN_TOKEN` in `backend\.env`. Do not commit that file. Evidence remains off at startup; the protected admin endpoint also requires an explicit consent confirmation.

## Run

From the project root, with the virtual environment activated:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` and inspect `http://127.0.0.1:8000/api/v1/health`. The frontend runs separately with `npm run dev`.

## Inference and tracking

`POST /api/v1/cameras/{camera_id}/frames` accepts one JPEG/PNG frame as the raw request body. Optional query parameters: `camera_fps`, `confidence`, `imgsz`, `tile` (`0` disables tiling), and `track`. Defaults are confidence .25, IoU .50, maximum 100 detections, and 640-pixel input/tile. Native Ultralytics tiling is used (`tile=640`), with the framework's overlapping windows and source-coordinate merge. Tile batch defaults to one. CUDA is detected with a real PyTorch matrix operation, device 0 is used when available, FP16 is enabled for supported CUDA hardware, otherwise the service falls back to FP32 CPU.

There is one shared inference lock. If a second camera frame arrives while inference is running, it receives HTTP 429 and should be dropped; camera-specific ByteTrack state stays independent. This bounds stale-frame queuing and is a safe baseline for future camera workers. A single RTX 3050 6GB should be profiled before adding more simultaneous tiled streams.

Responses distinguish `camera_fps` (measured in the browser), `processing_fps`, `processing_ms`, raw candidate count, and current multi-frame-confirmed count. Bounding boxes are absolute source pixels plus normalized coordinates. A history event is recorded once the track is confirmed and then only after its configurable cooldown.

The AI Testing page also has a diagnostic upload/camera-frame endpoint at `POST /api/v1/ai-tests/infer`. It runs all-class YOLO prediction at `conf=0.001`, before the app's phone-class/selected-threshold filtering, and returns each class ID/name, score and original-frame box. It compares phone candidate counts at the requested thresholds. Private debug artifacts (original, phone-box overlay and JSON) are saved under `backend/storage/debug-tests` when the save option is enabled. These are diagnostic candidates after Ultralytics NMS, not raw network logits and not accuracy metrics.

ByteTrack association and new-track thresholds now follow the selected YOLO confidence threshold. Score fusion is disabled so a repeated low-confidence phone box does not lose its association solely because its confidence score is small. Multi-frame confirmation still gates visible detections and events. A camera's tracks reset when its confidence setting changes.

## Privacy

Evidence is disabled in code at startup. If enabled through `PUT /api/v1/admin/evidence?enabled=true&consent_confirmed=true` with `Authorization: Bearer <CLASSWATCH_ADMIN_TOKEN>`, the service saves a phone-centered JPEG crop only after multi-frame confirmation. Evidence is stored under `backend/storage/evidence`, outside frontend static assets. Evidence reads and deletion require the same token. This is local project access control, not a substitute for institutional consent review or a production identity system.

## Classroom aggregate sessions

The Live Detection page can start, pause, resume, and end one aggregate session per camera. While a session is active, the existing `/api/v1/cameras/{camera_id}/frames` endpoint writes at most one aggregate sample every five seconds to SQLite: camera-wide person count, mean person detector score, current verified phone count, frame dimensions, and a coverage-quality note. No video, person boxes, face data, student IDs, or per-student profiles are stored. Session reports join actual phone event rows from the same camera and time window.

Classroom session endpoints:

```text
POST   /api/v1/classroom/sessions
GET    /api/v1/classroom/sessions
GET    /api/v1/classroom/sessions/active?camera_id=<camera-id>
GET    /api/v1/classroom/sessions/{session_id}
POST   /api/v1/classroom/sessions/{session_id}/action  {"action":"pause|resume|end"}
DELETE /api/v1/classroom/sessions/{session_id}  (administrator bearer token required)
```

Head orientation, writing, reading, and looking-away currently return `unavailable`; the app does not infer them from a single camera frame. Person counts are detector estimates, not validated attendance or complete visibility measurements. The aggregate dashboard is under Classroom Analytics. Run the frame/session integration check with `python backend\scripts\integration_classroom_analytics.py` while the backend is running; it sends a supplied COCO sample image through the real frame endpoint and removes its own test session afterward.

Phone boxes are overlap-suppressed before verification and tracking. Historical event rows are also debounced by camera and box overlap for the configured cooldown, guarding against tracker ID changes that would otherwise create repeated records for one stationary phone. Evidence capture is off until authorized; detections recorded before evidence was enabled do not have recoverable images, so the Evidence Gallery can remain empty even when detection history exists.

## Tests and metrics

```powershell
python -m pytest backend\tests -q
python backend\scripts\debug_inference.py --source backend\tests\assets --model backend\models\yolo26n.pt --device 0 --imgsz 640 --tiles 0,640,960 --thresholds 0.10,0.15,0.20,0.25,0.35
python backend\scripts\evaluate_model.py --data datasets\classroom-phones\data.yaml --model backend\models\yolo26n.pt --device 0 --imgsz 640 --tile 640 --confidences 0.10,0.15,0.20,0.25,0.35
python backend\scripts\evaluate_model.py --data datasets\classroom-phones\data.yaml --model backend\models\yolo26s.pt --device 0 --imgsz 960 --tile 960 --confidences 0.10,0.15,0.20,0.25,0.35
```

The evaluation dataset must have labeled phone boxes and separate train/val/test splits. Metrics are computed only from those ground-truth labels. The evaluator prints precision, recall, F1, mAP@50, median/p95 inference latency, processing FPS, CPU use and CUDA peak allocated memory. A small sample-image smoke run is not a classroom accuracy evaluation.

## Custom classroom training

Create a YOLO-format dataset with `images/{train,val,test}` and matching `labels/{train,val,test}`. Use phone-only class index 0 named `cell phone`. Include near, middle, far, desk, hand-held, partly occluded examples and hard negative classroom objects. Capture and label under appropriate consent. Keep the test split held out from training/model tuning.

```powershell
python backend\scripts\train_custom.py --data datasets\classroom-phones\data.yaml --model yolo26n.pt --imgsz 640 --epochs 100 --batch 8 --device 0
python backend\scripts\evaluate_model.py --data datasets\classroom-phones\data.yaml --model runs\classroom-phone\yolo26n\weights\best.pt --device 0 --imgsz 640 --tile 640
```

Native Ultralytics `tile=True` is used for training to align the custom model workflow with high-resolution tiled inference. A 640/960 tile and YOLO26n/YOLO26s comparison should be run on the same held-out labels before selecting a production configuration.

## Phone candidate verification

YOLO cell-phone boxes pass through a separate zero-shot CLIP crop verifier before ByteTrack. It compares each context-padded crop against mobile phone, calculator, TV remote, power bank, small tablet, wallet, other electronic device, and unknown-object prompts. Only verifier-accepted boxes enter tracking and multi-frame confirmation; unavailable verifier weights fail closed. YOLO confidence and CLIP softmax similarity are separate, uncalibrated scores, not accuracy percentages. Portrait orientation, dark screens, and partial hand coverage are not explicit rejection rules; contextual crop padding helps retain surrounding hand/object cues, but effectiveness needs local testing.

Defaults can be adjusted in `backend/.env`:

```dotenv
CLASSWATCH_VERIFIER_ENABLED=true
CLASSWATCH_VERIFIER_MODEL=openai/clip-vit-base-patch32
CLASSWATCH_VERIFIER_THRESHOLD=0.45
CLASSWATCH_VERIFIER_MARGIN=0.08
```

CLIP weights download from Hugging Face at first startup. The API health response exposes verifier readiness/error. AI Testing can save raw candidate crops under `backend/storage/debug-tests/<artifact-id>-crops`; this private debug output is separate from evidence capture. Evidence capture stays off by default.

For the verifier evaluation, create a held-out CSV manifest under `datasets/phone-verification` with columns `image,x1,y1,x2,y2,label` (pixel coordinates in the full image). Add one row per phone/calculator/lookalike; multiple objects can share a frame. Keep sessions/device groups disjoint across train, validation and test as described in that dataset README, then run:

```powershell
python backend\scripts\test_phone_verifier.py --dataset datasets\phone-verification --manifest classifier\manifests\test.csv --model backend\models\yolo26n.pt --verifier-threshold 0.45 --margin 0.08
```

The script matches YOLO phone candidates to labeled boxes (IoU >= 0.30), reports phone TP/FN, calculator and other false positives, and object-level precision/recall/F1. The calculator-versus-phone camera image described by the user was not available in this workspace; upload it in AI Testing to inspect/save its candidate crops, add each object box and class to the held-out manifest, and rerun. Do not tune and report on the same test images.
