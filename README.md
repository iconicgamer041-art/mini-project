# Classwatch · AI Classroom Phone Detection

Frontend and local AI inference service for detecting visible phones. The React live page sends recent browser camera frames to FastAPI; Ultralytics YOLO26n filters for the COCO `cell phone` class and returns real source-coordinate boxes and model confidence scores. Per-camera ByteTrack and multi-frame verification gate current overlays and historical events.

**Full-classroom performance has not been established.** This project currently has no consented, labeled footage covering the front, middle and back rows of a 70–80 student room. Tiling preserves detail from high-resolution camera frames, but cannot guarantee that a phone was captured with enough pixels or was visible.

## Netlify frontend with local AI backend

The Netlify build points the browser to `http://127.0.0.1:8000`, so YOLO inference and classroom frames stay on the computer running FastAPI. Start the backend on the same computer used to open the Netlify site. In the deployed site's top bar, click **Connect local AI** and grant Chrome's loopback network permission. This permission is required for a public HTTPS page to contact a service on your own computer.

The backend allows the current Netlify origin in CORS by default. If the Netlify site URL changes, update `CLASSWATCH_CORS_ORIGINS` in `backend/.env` to include the exact HTTPS origin, restart FastAPI, and redeploy the frontend. Do not put `CLASSWATCH_ADMIN_TOKEN` in Netlify or any `VITE_` variable; keep it in `backend/.env` and enter it only on Privacy Settings. Evidence stays disabled by default.

The local backend must remain running while using the hosted site. On the same computer, use **Connect local AI** and grant the browser's loopback permission. On a phone or another device, `127.0.0.1` points to that device and cannot reach the laptop. Use the private HTTPS setup below instead.

### Use the laptop AI from an iPhone or another device

The site is hosted over HTTPS, so a remote device needs a secure route to the laptop. Use Tailscale Serve (private to devices in your Tailscale network; do not use Funnel or a public tunnel):

1. Install Tailscale on the laptop and phone, and sign in to the same tailnet. Keep both connected.
2. Start FastAPI on the laptop as usual, listening on `127.0.0.1:8000`.
3. In PowerShell on Windows, run `tailscale serve --bg 8000`, then `tailscale serve status`. If Tailscale asks to enable HTTPS for your tailnet, enable it. Copy the HTTPS `https://<laptop-name>.<tailnet>.ts.net` URL shown for the service.
4. On the phone, open the deployed ClassWatch site, tap **Set AI address**, paste that HTTPS hostname, and tap **Save and reconnect**. Then tap **Check AI connection**.

The backend CORS configuration must include the exact deployed Netlify site origin in `CLASSWATCH_CORS_ORIGINS`. Keep the laptop awake, FastAPI running, and Tailscale connected while monitoring. The API address is stored only in that browser. Admin authorization (for example, Privacy Settings) must also be verified separately on each device. Tailscale Serve shares the service only with authorized devices in your tailnet; do not enable Tailscale Funnel.

## Windows setup (RTX 3050 CUDA)

Install Python 3.12 (Windows PyTorch does not currently support Python 3.13), Node.js, and an NVIDIA driver. If needed:

```powershell
winget install --id Python.Python.3.12 --exact --source winget --scope user --silent --accept-package-agreements --accept-source-agreements
```

From the project root:

```powershell
$python312 = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
& $python312 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env
```

Verify actual CUDA compute before running the service:

```powershell
nvidia-smi
python -c "import torch; print('PyTorch',torch.__version__); print('CUDA available',torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"
```

Set a secure `CLASSWATCH_ADMIN_TOKEN` in `backend\.env` before enabling or viewing evidence. Leave `CLASSWATCH_EVIDENCE_ENABLED=false`; evidence is off by default and startup will not turn it on from an environment setting. The protected API requires an administrator bearer token and explicit consent confirmation. Evidence is stored as phone-centered crops in private backend storage.

## Start both services

Open two PowerShell windows in the project root.

Terminal 1 — backend:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 — frontend:

```powershell
npm install
npm run dev
```

Open the Vite URL shown in Terminal 2, normally `http://localhost:5173`. The Vite development proxy forwards `/api` to FastAPI at `http://127.0.0.1:8000`. The backend downloads `yolo26n.pt` through Ultralytics on first run. The model load performs a real CUDA matrix operation and a YOLO warm-up; health reports the selected device, FP16 state and GPU memory. If GPU inference cannot be initialized, `CLASSWATCH_DEVICE=auto` falls back to CPU. Use `CLASSWATCH_MODEL=yolo26s.pt` to compare the larger model, or set a custom local checkpoint path.

`http://127.0.0.1:8000/api/v1/health` reports backend/model readiness. `http://127.0.0.1:8000/docs` shows the API. The Live Detection page keeps the full camera preview and draws returned boxes on a transparent canvas. Camera FPS is measured in the browser; AI processing FPS and latency come from the service. The frontend sends one JPEG at a time at the selected processing rate. Frames arriving during active inference are dropped (HTTP 429); there is no unbounded queue of stale frames.

## Tiled detection and tracking

Defaults: YOLO26n, phone class only, confidence 0.25, IoU 0.50, maximum 100 boxes, 640 image/tile, tile batch 1, native 20% tile overlap, ByteTrack per camera, three-frame confirmation and 60-second event cooldown. The frontend can compare 640 and 960 pixel inference/tile sizes in AI Settings. Ultralytics native tiled inference maps boxes back to original-frame coordinates and removes duplicates. It does not require SAHI. See [Ultralytics high-resolution tiling](https://github.com/ultralytics/ultralytics/blob/main/docs/en/guides/high-resolution-tiling.md) and [PyTorch Windows installation guidance](https://docs.pytorch.org/get-started/locally/).

Camera Management can register and open multiple browser-accessible sources (integrated/USB cameras and virtual cameras) at once. Camera profiles are stored in that browser. **Start all cameras** renders each preview and sends frames through one round-robin scheduler; it captures a fresh frame for the next camera only after the prior request completes, so it does not build a backlog. The configured processing FPS is shared across all active feeds, so each feed receives fewer AI updates as cameras are added. The backend keeps a separate tracker and event stream per stable camera ID; inactive runtime camera status is evicted after 60 seconds. RTSP/network camera ingestion and sharing camera profiles across browsers are not implemented. Test throughput on the target GPU before relying on several high-resolution feeds.

## Test and evaluate

Backend unit tests:

```powershell
python -m pytest backend\tests -q
```

Real inference smoke test on available images:

```powershell
python backend\scripts\smoke_test.py --source backend\tests\assets --model yolo26n.pt --device 0 --tile 640
```

`smoke_test.py` prints actual predicted boxes and scores; it does not infer or report accuracy metrics. For measured precision, recall, F1, mAP@50, inference latency, FPS, CPU use and GPU peak memory, prepare a properly labeled phone-only YOLO dataset as described in [the dataset README](datasets/classroom-phones/README.md), then run:

```powershell
python backend\scripts\evaluate_model.py --data datasets\classroom-phones\data.yaml --model yolo26n.pt --device 0 --imgsz 640 --tile 640
python backend\scripts\evaluate_model.py --data datasets\classroom-phones\data.yaml --model yolo26n.pt --device 0 --imgsz 960 --tile 960
python backend\scripts\evaluate_model.py --data datasets\classroom-phones\data.yaml --model yolo26s.pt --device 0 --imgsz 640 --tile 640
```

These are the comparison configurations, not claimed results. Use the same held-out test images and labels; include empty negative images and annotate each visible phone. Report results separately for front/middle/back rows, small/distant phones, partial occlusion and false positives. Do not claim classroom-wide readiness until actual representative classroom footage has been measured.

## Custom classroom training

Use the separate training script and keep test footage out of training and tuning:

```powershell
python backend\scripts\train_custom.py --data datasets\classroom-phones\data.yaml --model yolo26n.pt --imgsz 640 --epochs 100 --batch 8 --device 0
python backend\scripts\evaluate_model.py --data datasets\classroom-phones\data.yaml --model runs\classroom-phone\yolo26n\weights\best.pt --device 0 --imgsz 640 --tile 640
```

See [backend setup, endpoints, consent controls and evaluation details](backend/README.md).
