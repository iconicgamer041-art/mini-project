import { useCallback, useEffect, useRef, useState } from 'react'
import { AlertCircle, Camera, CircleHelp, Play, Plus, RefreshCw, ShieldCheck, Square, Trash2, Video, Wifi } from 'lucide-react'
import { Card, CardHeading, EmptyState, Field, PageHeader, Select, StatusPill } from '../components/ui'
import { apiFetch } from '../services/api'
import { getAIConfig, type AIConfig } from '../services/aiConfig'
import { cameraApiId, getCameraProfiles, saveCameraProfiles, type CameraProfile } from '../services/cameraRegistry'

type Device = { deviceId: string; label: string }
type BackendCamera = { camera_id: string; camera_name: string; status: string; processing_fps: number; visible_detections: number; visible_people_count: number }
type PhoneDetection = { x1: number; y1: number; x2: number; y2: number; confidence_percent: number }
type FrameResult = { current_detection_count: number; visible_people_count: number; processing_fps: number | null; processing_ms: number | null; frame_width: number; frame_height: number; detections: PhoneDetection[]; error: string | null }
type RuntimeFeed = { profile: CameraProfile; stream: MediaStream; result: FrameResult | null; error: string }

const resolutions = [
  { label: '1280 × 720 · HD', value: '1280x720' },
  { label: '1920 × 1080 · Full HD', value: '1920x1080' },
  { label: '2560 × 1440 · QHD', value: '2560x1440' },
  { label: '3840 × 2160 · 4K', value: '3840x2160' },
]

function resolutionParts(value: string) {
  const [width, height] = value.split('x').map(Number)
  return { width: width || 1920, height: height || 1080 }
}

function CameraFeedTile({ feed, videoRef }: { feed: RuntimeFeed; videoRef: (id: string, node: HTMLVideoElement | null) => void }) {
  const localVideo = useRef<HTMLVideoElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const setVideo = useCallback((node: HTMLVideoElement | null) => {
    localVideo.current = node
    videoRef(feed.profile.deviceId, node)
  }, [feed.profile.deviceId, videoRef])

  useEffect(() => {
    const video = localVideo.current
    if (!video) return
    video.srcObject = feed.stream
    void video.play().catch(() => undefined)
    return () => { if (video.srcObject === feed.stream) video.srcObject = null }
  }, [feed.stream])

  useEffect(() => {
    const video = localVideo.current
    const canvas = canvasRef.current
    if (!video || !canvas) return
    const host = canvas.parentElement
    if (!host) return
    const rect = host.getBoundingClientRect()
    const dpr = window.devicePixelRatio || 1
    canvas.width = Math.max(1, Math.round(rect.width * dpr))
    canvas.height = Math.max(1, Math.round(rect.height * dpr))
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, rect.width, rect.height)
    if (!feed.result || !video.videoWidth || !video.videoHeight) return
    const scale = Math.min(rect.width / video.videoWidth, rect.height / video.videoHeight)
    const offsetX = (rect.width - video.videoWidth * scale) / 2
    const offsetY = (rect.height - video.videoHeight * scale) / 2
    for (const detection of feed.result.detections) {
      const x = offsetX + detection.x1 * scale
      const y = offsetY + detection.y1 * scale
      const w = (detection.x2 - detection.x1) * scale
      const h = (detection.y2 - detection.y1) * scale
      ctx.strokeStyle = '#62e6ad'; ctx.lineWidth = 2; ctx.strokeRect(x, y, w, h)
      const label = `Phone · ${detection.confidence_percent.toFixed(1)}%`
      ctx.font = '600 11px Inter, sans-serif'
      const labelWidth = ctx.measureText(label).width + 10
      ctx.fillStyle = '#12261fee'; ctx.fillRect(x, Math.max(offsetY, y - 21), labelWidth, 19)
      ctx.fillStyle = '#a2f3cd'; ctx.fillText(label, x + 5, Math.max(offsetY + 13, y - 8))
    }
  }, [feed.result])

  const settings = feed.stream.getVideoTracks()[0]?.getSettings()
  return <Card className="camera-feed-tile">
    <div className="camera-feed-heading"><div><b>{feed.profile.name}</b><small>{feed.profile.zone}</small></div><StatusPill status={feed.error ? 'Feed issue' : 'Live'} tone={feed.error ? 'amber' : 'green'}/></div>
    <div className="camera-feed-frame"><video ref={setVideo} autoPlay muted playsInline/><canvas ref={canvasRef}/>{!feed.result && <span className="camera-frame-wait">Waiting for AI frame</span>}</div>
    {feed.error && <div className="camera-feed-error"><AlertCircle size={14}/>{feed.error}</div>}
    <div className="camera-feed-metrics"><span><b>{feed.result?.current_detection_count ?? 0}</b> phones</span><span><b>{feed.result?.visible_people_count ?? 0}</b> people</span><span><b>{settings?.width && settings?.height ? `${settings.width}×${settings.height}` : '—'}</b></span><span><b>{feed.result?.processing_fps?.toFixed(1) ?? '0'}</b> AI FPS</span></div>
  </Card>
}

export default function CameraSettings() {
  const [available, setAvailable] = useState<Device[]>([])
  const [profiles, setProfiles] = useState<CameraProfile[]>(getCameraProfiles)
  const [selectedDevice, setSelectedDevice] = useState('')
  const [name, setName] = useState('Classroom Camera 1')
  const [zone, setZone] = useState('Front of room')
  const [resolution, setResolution] = useState('1920x1080')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [permissionBusy, setPermissionBusy] = useState(false)
  const [monitoring, setMonitoring] = useState(false)
  const [feeds, setFeeds] = useState<RuntimeFeed[]>([])
  const [healthReady, setHealthReady] = useState(false)
  const [backendCameras, setBackendCameras] = useState<BackendCamera[]>([])
  const [feedErrors, setFeedErrors] = useState<Record<string, string>>({})
  const videoNodes = useRef(new Map<string, HTMLVideoElement>())
  const feedsRef = useRef<RuntimeFeed[]>([])
  const [aiConfig, setAIConfig] = useState<AIConfig>(getAIConfig)

  const updateFeeds = useCallback((updater: (current: RuntimeFeed[]) => RuntimeFeed[]) => {
    setFeeds(current => {
      const next = updater(current)
      feedsRef.current = next
      return next
    })
  }, [])

  const refresh = useCallback(async () => {
    setError('')
    try {
      if (!navigator.mediaDevices?.enumerateDevices) throw new Error('This browser cannot enumerate cameras. Open the secure ClassWatch site in a supported browser.')
      const list = await navigator.mediaDevices.enumerateDevices()
      const cameras = list.filter(device => device.kind === 'videoinput').map((device, index) => ({ deviceId: device.deviceId, label: device.label || `Camera ${index + 1}` }))
      setAvailable(cameras)
      setSelectedDevice(current => cameras.some(camera => camera.deviceId === current) ? current : cameras[0]?.deviceId ?? '')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not read the browser camera list.')
    }
  }, [])

  const refreshBackend = useCallback(async () => {
    try {
      const [healthResponse, cameraResponse] = await Promise.all([apiFetch('/health'), apiFetch('/cameras')])
      if (healthResponse.ok) {
        const health = await healthResponse.json() as { model_ready?: boolean; verification?: { ready?: boolean } }
        setHealthReady(Boolean(health.model_ready && health.verification?.ready))
      } else setHealthReady(false)
      if (cameraResponse.ok) setBackendCameras(await cameraResponse.json() as BackendCamera[])
    } catch { setHealthReady(false) }
  }, [])

  useEffect(() => {
    void refresh()
    void refreshBackend()
    const onDeviceChange = () => { void refresh() }
    navigator.mediaDevices?.addEventListener?.('devicechange', onDeviceChange)
    const timer = window.setInterval(() => { void refreshBackend() }, monitoring ? 2500 : 10000)
    return () => {
      navigator.mediaDevices?.removeEventListener?.('devicechange', onDeviceChange)
      window.clearInterval(timer)
    }
  }, [refresh, refreshBackend, monitoring])

  useEffect(() => {
    const reload = () => setAIConfig(getAIConfig())
    window.addEventListener('storage', reload)
    window.addEventListener('focus', reload)
    return () => { window.removeEventListener('storage', reload); window.removeEventListener('focus', reload) }
  }, [])

  useEffect(() => () => {
    for (const feed of feedsRef.current) feed.stream.getTracks().forEach(track => track.stop())
  }, [])

  function storeProfiles(next: CameraProfile[]) {
    setProfiles(next)
    saveCameraProfiles(next)
  }

  async function grantPermission() {
    setPermissionBusy(true); setError(''); setNotice('')
    try {
      const temporary = await navigator.mediaDevices.getUserMedia({ video: true, audio: false })
      temporary.getTracks().forEach(track => track.stop())
      await refresh()
      setNotice('Camera permission is ready. Add each camera source below.')
    } catch (cause) {
      setError(cause instanceof Error && cause.name === 'NotAllowedError' ? 'Camera permission was denied. Allow camera access in browser settings, then retry.' : 'Could not open a camera. Check that it is connected and not in use by another app.')
    } finally { setPermissionBusy(false) }
  }

  function addCamera(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault(); setError(''); setNotice('')
    const device = available.find(camera => camera.deviceId === selectedDevice)
    if (!device) { setError('Select an available camera source first.'); return }
    if (profiles.some(profile => profile.deviceId === device.deviceId)) { setError('That camera source is already configured.'); return }
    const size = resolutionParts(resolution)
    const profile = { deviceId: device.deviceId, name: name.trim() || device.label, zone: zone.trim() || 'Classroom', ...size }
    storeProfiles([...profiles, profile])
    setName(`Classroom Camera ${profiles.length + 2}`)
    setNotice(`${profile.name} added to this browser's camera list.`)
  }

  function stopMonitoring() {
    for (const feed of feedsRef.current) feed.stream.getTracks().forEach(track => track.stop())
    feedsRef.current = []
    setFeeds([])
    setFeedErrors({})
    setMonitoring(false)
  }

  function removeCamera(deviceId: string) {
    const removed = feedsRef.current.find(feed => feed.profile.deviceId === deviceId)
    removed?.stream.getTracks().forEach(track => track.stop())
    const remaining = feedsRef.current.filter(feed => feed.profile.deviceId !== deviceId)
    feedsRef.current = remaining
    setFeeds(remaining)
    setMonitoring(remaining.length > 0)
    setFeedErrors(current => { const next = { ...current }; delete next[deviceId]; return next })
    storeProfiles(profiles.filter(profile => profile.deviceId !== deviceId))
    setNotice('Camera removed from this browser configuration. Historical detection records are unchanged.')
  }

  async function startMonitoring() {
    if (!profiles.length) { setError('Add at least one camera source before starting.'); return }
    stopMonitoring()
    setError(''); setNotice('Opening configured camera feeds…')
    const opened: { profile: CameraProfile; stream: MediaStream | null; result: FrameResult | null; error: string }[] = await Promise.all(profiles.map(async profile => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { deviceId: { exact: profile.deviceId }, width: { ideal: profile.width }, height: { ideal: profile.height }, frameRate: { ideal: 30 } }, audio: false })
        return { profile, stream, result: null, error: '' }
      } catch (cause) {
        return { profile, stream: null, result: null, error: cause instanceof Error ? cause.message : 'Could not open this camera.' }
      }
    }))
    const connected = opened.filter((feed): feed is RuntimeFeed => feed.stream !== null)
    const failed = opened.filter(feed => !feed.stream)
    setFeedErrors(Object.fromEntries(failed.map(feed => [feed.profile.deviceId, feed.error])))
    feedsRef.current = connected
    setFeeds(connected)
    setMonitoring(connected.length > 0)
    setNotice(connected.length ? `${connected.length} of ${profiles.length} camera feed(s) connected. AI frames share the configured processing rate.` : '')
    setError(failed.length ? `${failed.length} camera(s) could not open. Check browser permissions, device connections, or whether another app is using them.` : '')
  }

  const registerVideo = useCallback((id: string, node: HTMLVideoElement | null) => {
    if (node) videoNodes.current.set(id, node)
    else videoNodes.current.delete(id)
  }, [])

  // One round-robin inference scheduler serves all feeds. Each request uses a fresh frame,
  // and no frame backlog is kept while the shared local GPU is busy.
  useEffect(() => {
    if (!monitoring || !healthReady) return
    let disposed = false
    let timer = 0
    let cursor = 0
    const processNext = async () => {
      if (disposed) return
      const currentFeeds = feedsRef.current
      if (!currentFeeds.length) { timer = window.setTimeout(processNext, 300); return }
      const feed = currentFeeds[cursor % currentFeeds.length]
      cursor += 1
      try {
        const video = videoNodes.current.get(feed.profile.deviceId)
        if (video && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && video.videoWidth) {
          const canvas = document.createElement('canvas')
          canvas.width = video.videoWidth; canvas.height = video.videoHeight
          const context = canvas.getContext('2d', { alpha: false })
          context?.drawImage(video, 0, 0, canvas.width, canvas.height)
          const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.86))
          if (!blob) throw new Error('Could not capture a frame from this camera.')
          const sourceFps = video.srcObject instanceof MediaStream ? video.srcObject.getVideoTracks()[0]?.getSettings().frameRate ?? 0 : 0
          const params = new URLSearchParams({ camera_fps: String(sourceFps), camera_name: feed.profile.name, confidence: String(aiConfig.confidence), imgsz: String(aiConfig.imgsz), tile: String(aiConfig.tileEnabled ? aiConfig.imgsz : 0), confirm_frames: String(aiConfig.confirmFrames), cooldown_seconds: String(aiConfig.cooldownSeconds), verification_threshold: String(aiConfig.verificationThreshold), verification_margin: String(aiConfig.verificationMargin) })
          const response = await apiFetch(`/cameras/${encodeURIComponent(cameraApiId(feed.profile.deviceId))}/frames?${params}`, { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: blob })
          if (response.status === 429) {
            // Another tab may be using the shared GPU. Discard this frame; do not queue it.
          } else if (!response.ok) {
            const detail = await response.json().catch(() => null)
            throw new Error(detail?.detail?.message || detail?.detail || `AI returned HTTP ${response.status}`)
          } else {
            const result = await response.json() as FrameResult
            updateFeeds(current => current.map(item => item.profile.deviceId === feed.profile.deviceId ? { ...item, result, error: '' } : item))
          }
        }
      } catch (cause) {
        const message = cause instanceof Error ? cause.message : 'Could not process this camera frame.'
        updateFeeds(current => current.map(item => item.profile.deviceId === feed.profile.deviceId ? { ...item, error: message } : item))
      } finally {
        if (!disposed) timer = window.setTimeout(processNext, Math.max(100, 1000 / Math.max(1, aiConfig.processingFps)))
      }
    }
    timer = window.setTimeout(processNext, 100)
    return () => { disposed = true; window.clearTimeout(timer) }
  }, [monitoring, healthReady, aiConfig, updateFeeds])

  const activeById = new Map(feeds.map(feed => [feed.profile.deviceId, feed]))
  const backendById = new Map(backendCameras.map(camera => [camera.camera_id, camera]))

  return <>
    <PageHeader eyebrow="DEVICE MANAGEMENT" title="Camera management" description="Register camera sources and monitor multiple browser-accessible feeds in parallel." action={<div className="header-button-row">{monitoring ? <button className="button button-danger" onClick={stopMonitoring}><Square size={14} fill="currentColor"/> Stop all feeds</button> : <button className="button button-primary" onClick={() => void startMonitoring()} disabled={!profiles.length}><Play size={14} fill="currentColor"/> Start all cameras</button>}<button className="button button-secondary" onClick={() => void refresh()}><RefreshCw size={15}/> Refresh devices</button></div>} />
    <div className="notice-bar camera-notice"><span className="notice-icon"><Video size={16}/></span><span><b>Multi-camera processing is shared</b><small>All active feeds send fresh frames to the laptop AI in round-robin order. The configured AI FPS is a total budget across all feeds, so per-camera analysis slows as cameras are added. Browser-accessible USB and virtual cameras are supported.</small></span></div>
    {(error || notice) && <div className={error ? 'error-banner' : 'notice-bar camera-feedback'}>{error ? <AlertCircle size={16}/> : <CircleHelp size={16}/>}<span>{error || notice}</span></div>}
    <div className="camera-settings-grid">
      <Card className="camera-config-card">
        <CardHeading title="Add a camera source" subtitle="Each registered browser camera gets its own tracker and event history" action={<StatusPill status={`${profiles.length} configured`} tone="muted"/>}/>
        <div className="camera-device-state"><span className="device-state-icon"><Camera size={19}/></span><div><b>{available.length ? `${available.length} camera device${available.length === 1 ? '' : 's'} available` : 'No camera sources listed'}</b><small>Use Refresh after connecting a USB camera or Camo virtual camera.</small></div><StatusPill status={available.length ? 'Available' : 'Check permission'} tone={available.length ? 'green' : 'amber'}/></div>
        {!available.length && <button className="button button-secondary camera-permission-button" onClick={() => void grantPermission()} disabled={permissionBusy}>{permissionBusy ? 'Requesting permission…' : 'Grant camera permission'}</button>}
        <form className="camera-add-form" onSubmit={addCamera}>
          <Select label="Camera source" className="full-width" value={selectedDevice} onChange={setSelectedDevice} options={available.length ? available.map(camera => ({ label: camera.label, value: camera.deviceId })) : [{ label: 'No camera device available', value: '' }]}/>
          <Field label="Camera name"><input className="text-input" value={name} onChange={event => setName(event.target.value)} placeholder="e.g. Front wide-angle" required/></Field>
          <Field label="Classroom zone"><input className="text-input" value={zone} onChange={event => setZone(event.target.value)} placeholder="e.g. Rear seating" required/></Field>
          <Select label="Requested resolution" className="full-width" value={resolution} onChange={setResolution} options={resolutions}/>
          <button className="button button-primary" type="submit" disabled={!selectedDevice || profiles.some(profile => profile.deviceId === selectedDevice)}><Plus size={15}/> Add camera</button>
        </form>
        <p className="local-save-note"><ShieldCheck size={14}/> Camera names and browser device IDs are saved locally in this browser. Video is processed by your configured FastAPI backend; continuous video is not stored.</p>
      </Card>
      <Card className="multi-camera-card"><CardHeading title="Processing capacity" subtitle="Live scheduler status"/><div className="camera-capacity"><div><span>Registered feeds</span><b>{profiles.length}</b></div><div><span>Currently streaming</span><b>{feeds.length}</b></div><div><span>Shared AI budget</span><b>{aiConfig.processingFps} FPS</b></div><StatusPill status={healthReady ? 'AI ready' : 'AI unavailable'} tone={healthReady ? 'green' : 'amber'}/><p>One camera frame is in flight at a time from this browser page. Busy frames are dropped rather than queued, keeping the preview recent and responsive.</p></div></Card>
    </div>

    {monitoring && <div className="camera-live-section"><div className="camera-live-heading"><div><h2>Live camera feeds</h2><p>Independent previews and phone detections for each active source.</p></div><span className="status-pill green"><span className="status-dot"/>Monitoring {feeds.length} feed{feeds.length === 1 ? '' : 's'}</span></div>{!healthReady && <div className="error-banner"><AlertCircle size={16}/>AI service or model is not ready. Camera previews continue; AI inference will start when FastAPI reports the model ready.</div>}<div className="camera-feed-grid">{feeds.map(feed => <CameraFeedTile key={feed.profile.deviceId} feed={feed} videoRef={registerVideo}/>)}</div></div>}

    <Card className="camera-table-card"><CardHeading title="Configured camera sources" subtitle="Saved locally for this browser and available to Live Detection"/><div className="table-wrap"><table><thead><tr><th>CAMERA</th><th>ZONE</th><th>STATUS</th><th>RESOLUTION</th><th>VISIBLE PHONES</th><th>ACTION</th></tr></thead><tbody>{profiles.map(profile => {
      const feed = activeById.get(profile.deviceId)
      const backend = backendById.get(cameraApiId(profile.deviceId))
      const feedError = feed?.error || feedErrors[profile.deviceId]
      const status = feed ? (feedError ? 'Issue' : 'Live') : feedError ? 'Issue' : backend?.status === 'active' ? 'Active elsewhere' : 'Idle'
      const tone = feed && !feedError || (!feed && backend?.status === 'active') ? 'green' : feedError ? 'amber' : 'muted'
      return <tr key={profile.deviceId}><td><span className="camera-name-cell"><span className="camera-mini"><Camera size={15}/></span><b>{profile.name}</b></span></td><td>{profile.zone}</td><td><StatusPill status={status} tone={tone}/></td><td>{profile.width} × {profile.height}</td><td>{feed?.result?.current_detection_count ?? backend?.visible_detections ?? 0}</td><td><button className="icon-button" aria-label={`Remove ${profile.name}`} title="Remove this local camera profile" onClick={() => removeCamera(profile.deviceId)}><Trash2 size={15}/></button></td></tr>
    })}</tbody></table>{profiles.length === 0 && <EmptyState icon={Wifi} title="No cameras configured" description="Grant browser camera permission, choose a source, name its classroom zone, and add it here."/>}</div></Card>
    <div className="privacy-inline"><CircleHelp size={15}/><span>Current multiple-feed support uses cameras exposed to this browser (USB webcams, integrated cameras, and virtual cameras). RTSP/network camera ingestion and camera setup sharing between browsers are not implemented.</span></div>
  </>
}
