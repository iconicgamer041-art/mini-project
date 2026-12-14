import { AlertCircle, Camera, ChevronDown, CircleHelp, Cpu, Expand, Focus, LoaderCircle, Maximize2, Pause, Play, Radio, RefreshCw, ScanSearch, ShieldCheck, Square, Webcam } from 'lucide-react'

import { useCallback, useEffect, useRef, useState } from 'react'

import { Card, CardHeading, EmptyState, PageHeader, Select, StatusPill } from '../components/ui'

import { getAIConfig, type AIConfig } from '../services/aiConfig'
import { API, apiFetch } from '../services/api'
import { cameraApiId, getCameraProfiles } from '../services/cameraRegistry'



type Device = { deviceId: string; label: string }

type Detection = { x1: number; y1: number; x2: number; y2: number; confidence: number; confidence_percent: number; track_id: number | null; confirmed: boolean; verification_score: number | null; verification_label: string; verification_margin: number | null }

type Candidate = { detector_confidence: number; verification_label: string; verification_score: number | null; verification_status: string; verification_reason: string; box: [number,number,number,number] }
type PersonDetection = { x1: number; y1: number; x2: number; y2: number; confidence: number }

type FrameResult = { visible_people_count: number; mean_person_confidence: number | null; person_detection_status: string; person_detections: PersonDetection[]; model: string | null; device: string | null; processing_fps: number | null; processing_ms: number | null; current_detection_count: number; candidate_detection_count: number; raw_candidate_detection_count?: number; unverified_detection_count: number; verification_status: string; candidate_verification: Candidate[]; detections: Detection[]; gpu_memory_used_mb: number | null; error: string | null }

type ClassroomSession = { session_id: string; camera_id: string; camera_name: string; status: 'active'|'paused'|'ended'; started_at: string }
type Health = { status: string; model_ready: boolean; model: string; device: string | null; fp16: boolean; verification?: { enabled: boolean; ready: boolean; model: string; threshold: number; margin: number; error?: string }; gpu: { available: boolean; device_name: string | null; total_mb: number | null; free_mb: number | null }; error: string | null }






export default function LiveDetection() {

  const [devices, setDevices] = useState<Device[]>([])

  const [selected, setSelected] = useState('')

  const [stream, setStream] = useState<MediaStream | null>(null)

  const [error, setError] = useState('')

  const [permission, setPermission] = useState<'idle'|'requesting'|'granted'>('idle')

  const [health, setHealth] = useState<Health | null>(null)

  const [healthLoading, setHealthLoading] = useState(true)

  const [healthError, setHealthError] = useState('')

  const [result, setResult] = useState<FrameResult | null>(null)

  const [cameraFps, setCameraFps] = useState<number | null>(null)

  const [aiConfig, setAiConfig] = useState<AIConfig>(getAIConfig)
  const [classroomSession, setClassroomSession] = useState<ClassroomSession | null>(null)
  const [sessionBusy, setSessionBusy] = useState(false)

  const videoRef = useRef<HTMLVideoElement>(null)

  const overlayRef = useRef<HTMLCanvasElement>(null)

  const containerRef = useRef<HTMLDivElement>(null)

  const cameraFpsRef = useRef<number | null>(null)
  const cameraId = cameraApiId(selected || 'default')

  useEffect(() => {
    let cancelled = false
    if (!selected) { setClassroomSession(null); return }
    apiFetch(`/classroom/sessions/active?camera_id=${encodeURIComponent(cameraId)}`).then(async response => { if (!response.ok) throw new Error(`Session service returned HTTP ${response.status}`); return response.json() as Promise<ClassroomSession | null> }).then(session => { if (!cancelled) setClassroomSession(session) }).catch(() => { if (!cancelled) setClassroomSession(null) })
    return () => { cancelled = true }
  }, [selected, cameraId])

  async function beginClassroomSession() {
    setSessionBusy(true); setError('')
    try { const cameraName = getCameraProfiles().find(camera => camera.deviceId === selected)?.name || devices.find(d => d.deviceId === selected)?.label || 'Webcam'; const response = await apiFetch('/classroom/sessions', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({camera_id:cameraId,camera_name:cameraName}) }); const body = await response.json(); if (!response.ok) throw new Error(body?.detail || `Could not start session (HTTP ${response.status})`); setClassroomSession(body as ClassroomSession) }
    catch(e) { setError(e instanceof Error ? e.message : 'Could not start classroom session.') } finally { setSessionBusy(false) }
  }
  async function changeClassroomSession(action:'pause'|'resume'|'end') {
    if (!classroomSession) return
    setSessionBusy(true); setError('')
    try { const response = await apiFetch(`/classroom/sessions/${classroomSession.session_id}/action`, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action}) }); const body = await response.json(); if (!response.ok) throw new Error(body?.detail || `Could not ${action} session (HTTP ${response.status})`); setClassroomSession(action === 'end' ? null : body as ClassroomSession) }
    catch(e) { setError(e instanceof Error ? e.message : `Could not ${action} classroom session.`) } finally { setSessionBusy(false) }
  }



  const refreshHealth = useCallback(async () => {

    try {

      const response = await apiFetch('/health')

      if (!response.ok) throw new Error(`Backend returned HTTP ${response.status}`)

      const status = await response.json() as Health

      setHealth(status); setHealthError('')

    } catch (e) {

      setHealth(null); setHealthError(e instanceof Error ? e.message : 'Cannot reach the FastAPI service.')

    } finally { setHealthLoading(false) }

  }, [])



  useEffect(() => {

    void refreshHealth()

    const timer = window.setInterval(() => void refreshHealth(), 5000)

    return () => window.clearInterval(timer)

  }, [refreshHealth])



  useEffect(() => {

    let cancelled = false

    const refreshDevices = async () => {

      try {

        const all = await navigator.mediaDevices?.enumerateDevices()

        if (cancelled) return

        const cams = all?.filter(d => d.kind === 'videoinput').map((d, i) => ({ deviceId: d.deviceId, label: d.label || `Camera ${i + 1}` })) ?? []

        setDevices(cams)

        setSelected(current => current || cams[0]?.deviceId || '')

      } catch { /* Device permission errors are shown when the camera is started. */ }

    }

    void refreshDevices()

    navigator.mediaDevices?.addEventListener?.('devicechange', refreshDevices)

    return () => { cancelled = true; navigator.mediaDevices?.removeEventListener?.('devicechange', refreshDevices) }

  }, [])



  useEffect(() => { if (videoRef.current && stream) videoRef.current.srcObject = stream }, [stream])

  useEffect(() => () => stream?.getTracks().forEach(track => track.stop()), [stream])



  useEffect(() => {

    const video = videoRef.current

    if (!video || !stream) { setCameraFps(null); cameraFpsRef.current = null; return }

    let rafId = 0

    let previousFrames = 0

    let previousTime = performance.now()

    const sample = (_now: number, meta: VideoFrameCallbackMetadata) => {

      const elapsed = meta.expectedDisplayTime - previousTime

      const frames = meta.presentedFrames - previousFrames

      if (elapsed >= 900 && frames > 0) {

        const measured = Math.round(frames * 1000 / elapsed * 10) / 10

        setCameraFps(measured); cameraFpsRef.current = measured

        previousTime = meta.expectedDisplayTime; previousFrames = meta.presentedFrames

      }

      rafId = video.requestVideoFrameCallback(sample)

    }

    if ('requestVideoFrameCallback' in video) rafId = video.requestVideoFrameCallback(sample)

    return () => { if ('cancelVideoFrameCallback' in video) video.cancelVideoFrameCallback(rafId) }

  }, [stream])



  useEffect(() => {

    if (!stream || !health?.model_ready) { setResult(null); return }

    let cancelled = false

    let timer = 0

    const video = videoRef.current

    const cameraId = cameraApiId(selected || 'default')

    const sendNewestFrame = async () => {

      if (cancelled) return

      try {

        if (video && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && video.videoWidth > 0) {

          const canvas = document.createElement('canvas')

          canvas.width = video.videoWidth; canvas.height = video.videoHeight

          const ctx = canvas.getContext('2d', { alpha: false })

          ctx?.drawImage(video, 0, 0, canvas.width, canvas.height)

          const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.88))

          if (!blob) throw new Error('Could not encode the camera frame.')

          const cameraName = getCameraProfiles().find(camera => camera.deviceId === selected)?.name || devices.find(d => d.deviceId === selected)?.label || 'Webcam'
          const params = new URLSearchParams({ camera_fps: String(cameraFpsRef.current ?? 0), camera_name: cameraName, confidence: String(aiConfig.confidence), imgsz: String(aiConfig.imgsz), tile: String(aiConfig.tileEnabled ? aiConfig.imgsz : 0), confirm_frames: String(aiConfig.confirmFrames), cooldown_seconds: String(aiConfig.cooldownSeconds), verification_threshold: String(aiConfig.verificationThreshold), verification_margin: String(aiConfig.verificationMargin) })

          const response = await apiFetch(`/cameras/${encodeURIComponent(cameraId)}/frames?${params}`, { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: blob })

          if (response.status === 429) {

            // A busy inference worker drops this frame. The next request captures a fresh one.

          } else if (!response.ok) {

            const detail = await response.json().catch(() => null)

            throw new Error(detail?.detail?.message || detail?.detail || `Inference returned HTTP ${response.status}`)

          } else {

            const frame = await response.json() as FrameResult

            if (!cancelled) { setResult(frame); setError('') }

          }

        }

      } catch (e) {

        if (!cancelled) setError(e instanceof Error ? e.message : 'Could not send the newest camera frame to the AI service.')

      } finally {

        if (!cancelled) timer = window.setTimeout(sendNewestFrame, Math.max(100, 1000 / aiConfig.processingFps))

      }

    }

    timer = window.setTimeout(sendNewestFrame, 100)

    return () => { cancelled = true; window.clearTimeout(timer) }

  }, [stream, health?.model_ready, selected, aiConfig])



  useEffect(() => {

    const canvas = overlayRef.current; const video = videoRef.current; const host = containerRef.current

    if (!canvas || !video || !host) return

    const rect = host.getBoundingClientRect(); const dpr = window.devicePixelRatio || 1

    canvas.width = Math.max(1, Math.round(rect.width * dpr)); canvas.height = Math.max(1, Math.round(rect.height * dpr))

    const ctx = canvas.getContext('2d'); if (!ctx) return

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, rect.width, rect.height)

    if (!stream || !result || !video.videoWidth || !video.videoHeight) return

    // Match object-fit:contain letterboxing so boxes stay aligned for any aspect ratio.

    const scale = Math.min(rect.width / video.videoWidth, rect.height / video.videoHeight)

    const offsetX = (rect.width - video.videoWidth * scale) / 2; const offsetY = (rect.height - video.videoHeight * scale) / 2

    for (const detection of result.detections) {

      const x = offsetX + detection.x1 * scale; const y = offsetY + detection.y1 * scale

      const w = (detection.x2 - detection.x1) * scale; const h = (detection.y2 - detection.y1) * scale

      ctx.strokeStyle = '#69e3ad'; ctx.lineWidth = 2; ctx.strokeRect(x, y, w, h)

      const label = `Phone · ${detection.confidence_percent.toFixed(1)}%`

      ctx.font = '600 12px DM Sans, sans-serif'

      const labelWidth = ctx.measureText(label).width + 12

      ctx.fillStyle = '#12261feF'; ctx.fillRect(x, Math.max(offsetY, y - 24), labelWidth, 21)

      ctx.fillStyle = '#a2f3cd'; ctx.fillText(label, x + 6, Math.max(offsetY + 15, y - 9))

    }

  }, [stream, result])



  async function startCamera() {

    setError(''); setPermission('requesting')

    try {

      const profile = getCameraProfiles().find(camera => camera.deviceId === selected)
      const media = await navigator.mediaDevices.getUserMedia({ video: { deviceId: selected ? { exact: selected } : undefined, width: { ideal: profile?.width ?? 3840 }, height: { ideal: profile?.height ?? 2160 }, frameRate: { ideal: 30 } }, audio: false })

      setStream(media); setPermission('granted')

      const actual = media.getVideoTracks()[0]?.getSettings()

      if (actual?.width && actual?.height) setError('')

    } catch (e) {

      setPermission('idle')

      setError(e instanceof Error && e.name === 'NotAllowedError' ? 'Camera permission was denied. Allow camera access in your browser settings, then try again.' : e instanceof Error && e.name === 'NotFoundError' ? 'No camera was found. Connect a webcam, USB camera, or Camo virtual camera.' : 'Unable to start the camera. Check that it is connected and not in use by another app.')

    }

  }

  function stopCamera() { stream?.getTracks().forEach(t => t.stop()); setStream(null); setPermission('idle'); setResult(null) }

  async function openFullscreen() { if (containerRef.current?.requestFullscreen) await containerRef.current.requestFullscreen() }

  function selectCamera(value: string) { if (stream) stopCamera(); setSelected(value) }

  function reloadConfig() { setAiConfig(getAIConfig()) }

  useEffect(() => { window.addEventListener('storage', reloadConfig); window.addEventListener('focus', reloadConfig); return () => { window.removeEventListener('storage', reloadConfig); window.removeEventListener('focus', reloadConfig) } }, [])



  const statusLabel = healthLoading ? 'Checking backend…' : !health ? 'Backend disconnected' : health.model_ready ? `Connected · ${health.model}` : 'Backend online · Model unavailable'

  const statusTone = !health || !health.model_ready || !health.verification?.ready ? 'amber' : 'green'

  const bestConfidence = result?.detections.length ? Math.max(...result.detections.map(d => d.confidence_percent)) : null

  const actualSettings = stream?.getVideoTracks()[0]?.getSettings()



  return <><PageHeader eyebrow="CAMERA MONITORING" title="Live detection" description="Show verified phone detections and anonymous person counts from the selected camera." action={<StatusPill status={statusLabel} tone={statusTone} />} />

    <div className="live-toolbar"><Select label="Camera source" value={selected} onChange={selectCamera} options={devices.length ? devices.map(d => ({ label: getCameraProfiles().find(camera => camera.deviceId === d.deviceId)?.name || d.label, value: d.deviceId })) : [{ label: 'No cameras detected', value: '' }]} /><div className="live-toolbar-actions"><button className="button button-secondary button-small" onClick={() => { void refreshHealth(); setAiConfig(getAIConfig()) }} title="Refresh AI service connection"><RefreshCw size={14}/></button>{stream ? <button className="button button-danger" onClick={stopCamera}><Square size={15} fill="currentColor"/> Stop monitoring</button> : <button className="button button-primary" onClick={startCamera} disabled={permission === 'requesting'}>{permission === 'requesting' ? <LoaderCircle className="spin" size={16}/> : <Play size={15} fill="currentColor"/>}{permission === 'requesting' ? 'Requesting access…' : 'Start monitoring'}</button>}</div></div>

    <Card className="classroom-session-controls"><div><b>Classroom activity session</b><small>{classroomSession ? `${classroomSession.status} · ${classroomSession.camera_name} · sparse aggregate counts only` : 'Start a privacy-preserving aggregate session for this camera.'}</small></div><div className="header-button-row">{!classroomSession ? <button className="button button-secondary button-small" onClick={() => void beginClassroomSession()} disabled={!stream || sessionBusy}><Play size={14}/> Start session</button> : <>{classroomSession.status === 'active' ? <button className="button button-secondary button-small" onClick={() => void changeClassroomSession('pause')} disabled={sessionBusy}><Pause size={14}/> Pause</button> : <button className="button button-secondary button-small" onClick={() => void changeClassroomSession('resume')} disabled={sessionBusy}><Play size={14}/> Resume</button>}<button className="button button-danger button-small" onClick={() => void changeClassroomSession('end')} disabled={sessionBusy}><Square size={13}/> End session</button></>}</div></Card>
    {!health?.model_ready && <div className="error-banner"><AlertCircle size={17}/><span>{health ? `AI service unavailable: ${health.error || 'model is not ready'}` : `FastAPI is not reachable at ${API}/health. Start the backend with the command in the project README.`}</span><button onClick={() => void refreshHealth()} aria-label="Retry backend connection"><RefreshCw size={15}/></button></div>}

    {error && <div className="error-banner"><AlertCircle size={17}/><span>{error}</span><button onClick={() => setError('')} aria-label="Dismiss error"><ChevronDown size={16}/></button></div>}

    <div className="live-layout"><div className="live-primary-column"><Card className="live-view-card"><div ref={containerRef} className={`live-view ${stream ? 'has-stream' : ''}`}>

      {stream ? <video ref={videoRef} autoPlay playsInline muted className="camera-video"/> : <div className="preview-placeholder"><div className="preview-grid"/><div className="preview-center"><div className="preview-camera-icon"><Webcam size={32}/></div><h3>Camera preview</h3><p>Select a camera and start monitoring. Frames are sent to your local AI service for phone detection.</p><button className="button button-secondary" onClick={startCamera}><Camera size={15}/> Enable camera</button></div><div className="preview-corners"><i/><i/><i/><i/></div><div className="preview-label"><span className="red-dot"/> NO SIGNAL</div><div className="preview-resolution">FULL FRAME · LOCAL AI</div></div>}

      <canvas ref={overlayRef} className="camera-overlay" aria-label="Detected phone bounding boxes"/>

      {stream && <><div className="view-hud"><span className="recording-indicator"><span className={health?.model_ready && health.verification?.ready ? 'green-dot' : 'red-dot'}/>{health?.model_ready && health.verification?.ready ? 'AI ACTIVE' : 'VERIFICATION REQUIRED'}</span><span className="view-camera-name">{getCameraProfiles().find(camera => camera.deviceId === selected)?.name || devices.find(d => d.deviceId === selected)?.label || 'Camera'}{actualSettings?.width && actualSettings.height ? ` · ${actualSettings.width}Ã—${actualSettings.height}` : ''}</span><button onClick={openFullscreen} className="hud-button" title="Fullscreen" aria-label="Fullscreen"><Maximize2 size={16}/></button></div><div className="view-safe-note"><ShieldCheck size={14}/>{health?.model_ready ? 'Local phone detection · no face recognition' : 'Local camera preview · inference unavailable'}</div></>}

      {stream && health?.model_ready && result?.detections.length === 0 && <div className="detection-overlay-placeholder"><Focus size={14}/>No confirmed phones in this frame</div>}

      {!health?.model_ready && <div className="detection-overlay-placeholder"><Focus size={14}/>Bounding boxes appear when model is ready</div>}

    </div><div className="preview-meta"><span><Radio size={14}/>{stream ? 'Camera connected' : 'Camera not started'}</span><span><span className={health?.model_ready && health.verification?.ready ? 'green-dot' : 'red-dot'}/>{health?.model_ready ? 'YOLO ready' : 'AI unavailable'}</span></div></Card>

      <Card><CardHeading title="Current phone detections" subtitle="Confirmed phone bounding boxes after object verification and multi-frame confirmation" action={<span className="status-pill muted"><span className="status-dot"/>{result ? `${result.current_detection_count} visible` : 'Waiting'}</span>}/>{result?.detections.length ? <div className="live-detection-list">{result.detections.map(d => <div key={`${d.track_id}-${d.x1}-${d.y1}`}><span className="detection-row-icon"><ScanSearch size={15}/></span><span><b>Phone · track {d.track_id ?? '—'}</b><small>YOLO {(d.confidence_percent).toFixed(1)}% · verifier {d.verification_score == null ? '—' : `${(d.verification_score*100).toFixed(1)}%`} · x {Math.round(d.x1)}, y {Math.round(d.y1)}</small></span><strong>{d.verification_label}</strong></div>)}</div> : <EmptyState title={stream && health?.model_ready ? 'No verified phones in this frame' : 'No detection results yet'} description={stream && health?.model_ready ? `${result?.unverified_detection_count ?? 0} unverified candidate(s) · ${aiConfig.confirmFrames}-frame confirmation required.` : 'Start monitoring with a connected camera and ready model to see real boxes and confidence scores.'}/>}{Boolean(result?.candidate_verification.length) && <div className="unverified-list"><b>Unverified candidates · excluded from phone count</b>{result?.candidate_verification.map((candidate,index)=><div key={`${candidate.box.join('-')}-${index}`}><span>{candidate.verification_label} · {candidate.verification_status}</span><small>YOLO {(candidate.detector_confidence*100).toFixed(1)}% · {candidate.verification_reason}</small></div>)}</div>}<div className="metrics-note">Verifier similarity and YOLO detector confidence are separate scores; neither is guaranteed accuracy.</div></Card>
    </div>

      <div className="live-side"><Card><CardHeading title="Detection status"/><div className="detection-status"><div className="status-orbit"><ScanSearch size={21}/></div><b>{health?.model_ready && health.verification?.ready ? 'Phone detection active' : healthLoading ? 'Checking AI service' : health?.model_ready ? 'Phone detection blocked · verifier unavailable' : 'AI service unavailable'}</b><p>{health?.model_ready ? `${health.model} · ${health.device ?? 'CPU'}${health.fp16 ? ' · FP16' : ' · FP32'}` : health ? health.error || 'YOLO model weights could not be loaded.' : healthError || 'Start the backend to run inference.'}</p><StatusPill status={health?.verification?.ready ? 'Phone verifier ready' : 'Verifier unavailable'} tone={health?.verification?.ready ? 'green' : 'amber'}/>{health?.verification && !health.verification.ready && <small>{health.verification.error}</small>}<StatusPill status={health?.model_ready && health.verification?.ready ? 'Models ready' : 'Verification required'} tone={health?.model_ready && health.verification?.ready ? 'green' : 'amber'}/></div></Card>

      <Card><CardHeading title="Session metrics" subtitle="Current values from this camera"/><div className="session-stats"><div><span>Visible phones</span><b>{result?.current_detection_count ?? 0}</b><small>Multi-frame confirmed</small></div><div><span>People detected</span><b>{result?.visible_people_count ?? 0}</b><small>Current frame · YOLO person class</small></div><div><span>Camera FPS</span><b>{cameraFps ?? 0}</b><small>{actualSettings?.frameRate ? `Source target ${actualSettings.frameRate} FPS` : 'Browser video frames'}</small></div><div><span>AI processing FPS</span><b>{result?.processing_fps ?? 0}</b><small>{result ? `${result.processing_ms?.toFixed(0)} ms per frame` : 'Waiting for frame'}</small></div><div><span>Best confidence</span><b>{bestConfidence === null ? '0%' : `${bestConfidence.toFixed(1)}%`}</b><small>{result?.detections.length ? 'Current confirmed boxes' : 'No confirmed boxes'}</small></div></div><div className="metrics-note"><CircleHelp size={14}/>People count is a per-frame detector estimate, not verified attendance. Model confidence is not guaranteed accuracy.</div>{result && (result.raw_candidate_detection_count ?? 0) > result.candidate_detection_count && <div className="metrics-note"><CircleHelp size={14}/>{(result.raw_candidate_detection_count ?? 0)-result.candidate_detection_count} overlapping phone candidate(s) were suppressed before verification.</div>}<div className="metrics-note"><CircleHelp size={14}/>Interest and possible drowsiness are unavailable: no validated behavior or eye-landmark temporal model is configured.</div></Card>

      <Card className="processing-card"><div className="processing-title"><Cpu size={15}/><b>Inference hardware</b></div><div className="hardware-state"><span>Device</span><b>{health?.device ?? '—'}</b></div><div className="hardware-state"><span>Precision</span><b>{health ? (health.fp16 ? 'FP16' : 'FP32') : '—'}</b></div><div className="hardware-state"><span>GPU memory</span><b>{result?.gpu_memory_used_mb != null ? `${result.gpu_memory_used_mb} MB` : health?.gpu?.available ? `${health.gpu.free_mb} MB free` : '—'}</b></div><div className="hardware-state"><span>Configured rate</span><b>{aiConfig.processingFps} FPS</b></div><small>Rate and model options are adjustable in AI Settings.</small></Card><Card><CardHeading title="Classroom coverage" subtitle="Wide-angle camera guidance"/><div className="coverage-note"><div className="coverage-icon"><Expand size={19}/></div><div><b>Full classroom coverage needs validation</b><p>Native 640 px tiled inference preserves source detail. Detection depends on camera placement, lens, lighting and phone visibility. Validate front, middle and rear seats with labeled classroom footage.</p></div></div></Card></div></div>

    <div className="privacy-inline"><ShieldCheck size={15}/><span>Frames go to the local FastAPI service. Evidence capture remains disabled by default; no faces are identified.</span></div>

  </>

}

