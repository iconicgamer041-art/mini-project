import { useEffect, useMemo, useRef, useState } from 'react'
import { AlertTriangle, Camera, ChevronDown, CircleHelp, FileImage, FlaskConical, LoaderCircle, Play, ShieldCheck, Upload, X } from 'lucide-react'
import { Card, CardHeading, EmptyState, PageHeader, Select, StatusPill } from '../components/ui'
import { getAIConfig } from '../services/aiConfig'

type Prediction = { class_id: number; class_name: string; confidence: number; confidence_percent: number; x1: number; y1: number; x2: number; y2: number }
type ThresholdCount = { threshold: number; count: number }
type Verification = { detector_confidence: number; verification_label: string; verification_score: number | null; verification_margin: number | null; verification_status: string; verification_reason: string; x1: number; y1: number; x2: number; y2: number }
type Diagnostic = { artifact_id: string | null; model: string; device: string; fp16: boolean; phone_class_id: number; frame_width: number; frame_height: number; input_pixel_format: string; imgsz: number; tile: number | null; candidate_count_all_classes: number; candidate_count_phone: number; inference_ms: number; verification_ms: number; total_pipeline_ms: number; gpu_memory_allocated_mb: number | null; threshold_counts: ThresholdCount[]; predictions: Prediction[]; verification_model: string | null; verification_ready: boolean; verification_threshold: number; verification_margin_required: number; verification: Verification[]; original_jpeg_base64: string; annotated_jpeg_base64: string }
type Health = { status: string; model_ready: boolean; model: string; phone_class_id: number | null; device: string | null; error: string | null }
const API = `${import.meta.env.VITE_API_BASE_URL ?? ''}/api/v1`
const THRESHOLDS = '0.01,0.02,0.03,0.05,0.10,0.15,0.20,0.25,0.35'

export default function AITesting() {
  const [file, setFile] = useState<File | null>(null)
  const [camera, setCamera] = useState<MediaStream | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [diagnostic, setDiagnostic] = useState<Diagnostic | null>(null)
  const [health, setHealth] = useState<Health | null>(null)
  const [tile, setTile] = useState('0')
  const [imgsz, setImgsz] = useState('640')
  const [saveArtifacts, setSaveArtifacts] = useState(true)
  const [phoneOnly, setPhoneOnly] = useState(true)
  const [drag, setDrag] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)
  const fileUrl = useMemo(() => file ? URL.createObjectURL(file) : '', [file])

  useEffect(() => {
    let active = true
    const refresh = async () => {
      try { const response = await fetch(`${API}/health`, { cache: 'no-store' }); if (!response.ok) throw new Error('Health request failed'); const value = await response.json() as Health; if (active) setHealth(value) }
      catch { if (active) setHealth(null) }
    }
    void refresh()
    const timer = window.setInterval(() => void refresh(), 5000)
    return () => { active = false; window.clearInterval(timer) }
  }, [])
  useEffect(() => () => { if (fileUrl) URL.revokeObjectURL(fileUrl) }, [fileUrl])
  useEffect(() => { if (videoRef.current && camera) videoRef.current.srcObject = camera }, [camera])
  useEffect(() => () => camera?.getTracks().forEach(track => track.stop()), [camera])

  function choose(next: File | null) { setFile(next); setDiagnostic(null); setError('') }
  async function startCamera() {
    setError('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 3840 }, height: { ideal: 2160 } }, audio: false })
      setCamera(stream)
    } catch (e) { setError(e instanceof Error ? `${e.name}: ${e.message}` : 'Could not open the camera.') }
  }
  function stopCamera() { camera?.getTracks().forEach(track => track.stop()); setCamera(null) }
  async function captureFrame() {
    const video = videoRef.current
    if (!video || video.videoWidth <= 0 || video.videoHeight <= 0) return
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth; canvas.height = video.videoHeight
    const context = canvas.getContext('2d', { alpha: false })
    context?.drawImage(video, 0, 0, canvas.width, canvas.height)
    const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.94))
    if (!blob) { setError('Could not encode the camera frame.'); return }
    choose(new File([blob], `camera-frame-${Date.now()}.jpg`, { type: 'image/jpeg' }))
  }
  async function runTest() {
    if (!file) { setError('Choose a test image or capture a camera frame first.'); return }
    setBusy(true); setError(''); setDiagnostic(null)
    try {
      const form = new FormData()
      form.append('file', file, file.name)
      const config = getAIConfig()
      const params = new URLSearchParams({ thresholds: THRESHOLDS, imgsz, tile, save_debug: String(saveArtifacts), verification_threshold: String(config.verificationThreshold), verification_margin: String(config.verificationMargin) })
      const response = await fetch(`${API}/ai-tests/infer?${params}`, { method: 'POST', body: form, cache: 'no-store' })
      const payload = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(payload?.detail?.message || payload?.detail || `Diagnostic returned HTTP ${response.status}`)
      setDiagnostic(payload as Diagnostic)
    } catch (e) { setError(e instanceof Error ? e.message : 'Diagnostic request failed.') }
    finally { setBusy(false) }
  }

  const phonePredictions = (diagnostic?.predictions ?? []).filter(item => item.class_id === diagnostic?.phone_class_id)
  const visiblePredictions = phoneOnly ? phonePredictions : (diagnostic?.predictions ?? [])
  const effectiveCamera = camera?.getVideoTracks()[0]?.getSettings()

  return <>
    <PageHeader eyebrow="MODEL DIAGNOSTICS" title="AI testing" description="Inspect real YOLO candidates before phone-class and confidence filtering." action={<StatusPill status={health?.model_ready ? `Connected · ${health.model}` : health?.status === 'model_loading' ? 'Model loading' : 'Backend unavailable'} tone={health?.model_ready ? 'green' : 'amber'} />} />
    <div className="notice-bar testing-notice diagnostic-notice"><span className="notice-icon"><FlaskConical size={16} /></span><span><b>Diagnostic inference, not an accuracy evaluation</b><small>Raw predictions are generated at confidence 0.001, then phone counts are shown at 0.10, 0.15, 0.20, 0.25 and 0.35. Precision, recall and mAP require labeled ground truth.</small></span></div>
    {!health?.model_ready && <div className="error-banner"><AlertTriangle size={16}/><span>{health?.error || 'Start the FastAPI backend and wait until its health endpoint reports the model ready.'}</span></div>}
    {error && <div className="error-banner"><AlertTriangle size={16}/><span>{error}</span><button onClick={() => setError('')} aria-label="Dismiss"><X size={14}/></button></div>}

    <div className="testing-grid diagnostic-grid">
      <Card className="upload-card">
        <CardHeading title="Frame input" subtitle="Upload a test photo or capture a frame from a camera" />
        <label className={`upload-zone diagnostic-drop ${drag ? 'drag-over' : ''}`} onDragOver={e => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)} onDrop={e => { e.preventDefault(); setDrag(false); const incoming=e.dataTransfer.files[0]; if (incoming?.type.startsWith('image/')) choose(incoming); else setError('Drop a JPG, PNG, or WEBP image.') }}>
          <input type="file" accept="image/jpeg,image/png,image/webp" onChange={e => choose(e.target.files?.[0] ?? null)} />
          <span className="upload-icon"><Upload size={19}/></span><b>Drop an image here or <em>browse files</em></b><span>JPG, PNG or WEBP · upload is sent to local FastAPI only</span>
        </label>
        <div className="diagnostic-camera">
          {camera ? <video ref={videoRef} autoPlay muted playsInline /> : <div className="diagnostic-camera-empty"><Camera size={18}/><span>Optional camera frame input</span></div>}
          <div className="diagnostic-camera-actions">{camera ? <><button className="button button-secondary button-small" onClick={() => void captureFrame()} disabled={!effectiveCamera?.width}><Camera size={14}/> Capture current frame</button><button className="button button-secondary button-small" onClick={stopCamera}>Stop camera</button></> : <button className="button button-secondary button-small" onClick={() => void startCamera()}><Camera size={14}/> Open camera</button>}</div>
        </div>
        {file && <div className="diagnostic-file"><FileImage size={15}/><span>{file.name}<small>{file.type || 'image'} · {(file.size/1024/1024).toFixed(2)} MB{effectiveCamera?.width ? ` · camera source ${effectiveCamera.width}×${effectiveCamera.height}` : ''}</small></span><button onClick={() => choose(null)} aria-label="Remove image"><X size={15}/></button></div>}
        <div className="diagnostic-options"><label>Inference mode<Select value={tile} onChange={setTile} options={[{label:'Standard · full image',value:'0'},{label:'Native tiles · 640',value:'640'},{label:'Native tiles · 960',value:'960'}]}/></label><label>Image size<Select value={imgsz} onChange={setImgsz} options={[{label:'640 px',value:'640'},{label:'960 px',value:'960'}]}/></label></div>
        <label className="diagnostic-save"><input type="checkbox" checked={saveArtifacts} onChange={e => setSaveArtifacts(e.target.checked)}/><span>Save original, annotated image and raw JSON in private backend debug storage</span></label>
        <button className="button button-primary run-evaluation" onClick={() => void runTest()} disabled={!file || busy || !health?.model_ready}>{busy ? <LoaderCircle className="spin" size={15}/> : <Play size={15} fill="currentColor"/>}{busy ? 'Running real inference…' : 'Run raw YOLO test'}</button>
      </Card>

      <Card className="evaluation-card diagnostic-status-card">
        <CardHeading title="Current model status" subtitle="Runtime information from the local AI service" />
        <div className="diagnostic-runtime"><div><span>Model</span><b>{health?.model ?? '—'}</b></div><div><span>Phone class ID</span><b>{diagnostic?.phone_class_id ?? health?.phone_class_id ?? '—'}</b></div><div><span>Device</span><b>{diagnostic?.device ?? health?.device ?? '—'}</b></div><div><span>Input frame</span><b>{diagnostic ? `${diagnostic.frame_width} × ${diagnostic.frame_height}` : effectiveCamera?.width ? `${effectiveCamera.width} × ${effectiveCamera.height}` : '—'}</b></div><div><span>Mode</span><b>{diagnostic ? (diagnostic.tile ? `Native tile ${diagnostic.tile}` : 'Standard') : tile === '0' ? 'Standard' : `Native tile ${tile}`}</b></div><div><span>YOLO time</span><b>{diagnostic ? `${diagnostic.inference_ms.toFixed(1)} ms` : '—'}</b></div><div><span>Verifier time</span><b>{diagnostic ? `${diagnostic.verification_ms.toFixed(1)} ms` : '—'}</b></div><div><span>Total pipeline</span><b>{diagnostic ? `${diagnostic.total_pipeline_ms.toFixed(1)} ms` : '—'}</b></div><div><span>Raw phone candidates</span><b>{diagnostic ? diagnostic.candidate_count_phone : '—'}</b></div><div><span>All-class candidates</span><b>{diagnostic ? diagnostic.candidate_count_all_classes : '—'}</b></div><div><span>GPU memory</span><b>{diagnostic?.gpu_memory_allocated_mb != null ? `${diagnostic.gpu_memory_allocated_mb} MB` : '—'}</b></div><div><span>Artifacts</span><b>{diagnostic?.artifact_id ? 'Saved privately' : 'Not saved'}</b></div></div>
        <div className="metrics-note"><CircleHelp size={14}/>Model confidence is a prediction score, not guaranteed accuracy. Low-score candidates can be false positives.</div>
        {diagnostic && <div className="threshold-results"><b>Phone candidates by confidence threshold</b><div>{diagnostic.threshold_counts.map(row => <span key={row.threshold}><small>{Math.round(row.threshold*100)}%</small><strong>{row.count}</strong></span>)}</div></div>}
      </Card>
    </div>

    {diagnostic ? <>
      <Card><CardHeading title="Phone verification results" subtitle={diagnostic.verification_ready ? `Second stage · ${diagnostic.verification_model} · score threshold ${Math.round(diagnostic.verification_threshold*100)}%` : 'Verifier unavailable · no candidate may be treated as verified'} />{diagnostic.verification.length ? <div className="diagnostic-table-wrap"><table className="diagnostic-table"><thead><tr><th>Candidate</th><th>YOLO detector score</th><th>Verifier class</th><th>Verifier similarity</th><th>Status</th></tr></thead><tbody>{diagnostic.verification.map((item,index)=><tr key={index}><td>{index+1}</td><td>{(item.detector_confidence*100).toFixed(2)}%</td><td>{item.verification_label}</td><td>{item.verification_score == null ? '—' : `${(item.verification_score*100).toFixed(1)}%`} {item.verification_margin == null ? '' : `· margin ${(item.verification_margin*100).toFixed(1)}%`}</td><td>{item.verification_status} ({item.verification_reason})</td></tr>)}</tbody></table></div>:<EmptyState title="No phone-class crops to verify" description="The detector returned no COCO cell-phone candidate for this input."/>}</Card>
      <div className="diagnostic-image-grid">
        <Card><CardHeading title="Original input" subtitle={`${diagnostic.frame_width} × ${diagnostic.frame_height} · no manual crop`} /><img className="diagnostic-image" src={`data:image/jpeg;base64,${diagnostic.original_jpeg_base64}`} alt="Original test frame" /></Card>
        <Card><CardHeading title="Raw model predictions" subtitle={`${diagnostic.predictions.length} boxes before app phone-class/threshold filtering`} /><img className="diagnostic-image" src={`data:image/jpeg;base64,${diagnostic.annotated_jpeg_base64}`} alt="YOLO raw predicted boxes and class confidence labels" /></Card>
      </div>
      <Card className="diagnostic-predictions-card"><CardHeading title="Prediction details" subtitle="Coordinates are in the original decoded frame coordinate system" action={<button className={`button button-secondary button-small ${phoneOnly?'selected':''}`} onClick={() => setPhoneOnly(value => !value)}>{phoneOnly ? 'Phone class only' : 'All predicted classes'} <ChevronDown size={13}/></button>} />
        {visiblePredictions.length ? <div className="diagnostic-table-wrap"><table className="diagnostic-table"><thead><tr><th>Class</th><th>Confidence</th><th>Bounding box (x1, y1, x2, y2)</th></tr></thead><tbody>{visiblePredictions.map((item,index)=><tr key={`${item.class_id}-${item.x1}-${index}`}><td>{item.class_name} <small>ID {item.class_id}</small></td><td>{item.confidence_percent.toFixed(2)}%</td><td>{Math.round(item.x1)}, {Math.round(item.y1)}, {Math.round(item.x2)}, {Math.round(item.y2)}</td></tr>)}</tbody></table></div> : <EmptyState title={phoneOnly ? 'No phone candidates at raw confidence 0.001' : 'No model candidates returned'} description="The annotated image and debug JSON show the same model output without fabricated boxes."/>}
      </Card>
      <div className="validation-note"><ShieldCheck size={14}/>Private debug artifacts are stored outside the public frontend directory. Test output is separate from detection history and evidence capture remains disabled by default.</div>
    </> : <Card><EmptyState title="No diagnostic has run" description="Upload a phone image or capture a frame, then compare the real model predictions at several confidence thresholds."/></Card>}
  </>
}
