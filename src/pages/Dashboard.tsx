import { ArrowRight, ArrowUpRight, Camera, ChartNoAxesCombined, Clock3, Eye, MonitorPlay, Radio, ScanSearch, ShieldCheck, Smartphone, Trash2 } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Link } from 'react-router-dom'
import { Card, CardHeading, EmptyState, PageHeader, StatusPill } from '../components/ui'
import { getAdminToken } from '../services/adminAccess'

type Summary = { total_events: number; active_cameras: number; visible_detections: number; today_events: number; recent_events: { id: number; camera_id: string; camera_name: string; occurred_at: string; confidence: number; evidence_path?: string | null }[]; daily_activity: { date: string; day: string; count: number }[] }
type CameraStatus = { camera_id: string; camera_name: string; status: 'active'|'idle'; processing_fps: number; visible_detections: number; frames_processed: number }
const API = `${import.meta.env.VITE_API_BASE_URL ?? ''}/api/v1`

export default function Dashboard() {
  const [summary, setSummary] = useState<Summary | null>(null)
  const [cameras, setCameras] = useState<CameraStatus[]>([])
  const [apiError, setApiError] = useState(false)
  const [deleteMessage, setDeleteMessage] = useState('')
  const [deleteError, setDeleteError] = useState(false)
  const [needsAdminVerification, setNeedsAdminVerification] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const load = useCallback(async () => {
    try {
      const [summaryResponse, cameraResponse] = await Promise.all([fetch(`${API}/summary`, { cache: 'no-store' }), fetch(`${API}/cameras`, { cache: 'no-store' })])
      if (!summaryResponse.ok || !cameraResponse.ok) throw new Error('Backend unavailable')
      setSummary(await summaryResponse.json() as Summary); setCameras(await cameraResponse.json() as CameraStatus[]); setApiError(false)
    } catch { setApiError(true) }
  }, [])
  useEffect(() => { void load(); const interval = window.setInterval(() => void load(), 5000); return () => window.clearInterval(interval) }, [load])
  async function deleteAllData() {
    const token = getAdminToken()
    if (!token) {
      setDeleteError(true)
      setNeedsAdminVerification(true)
      setDeleteMessage('Admin access is not verified in this browser. Open Privacy Settings, paste the administrator token, click Verify token, then return here.')
      return
    }
    if (!window.confirm('Permanently delete all stored phone detection records and evidence images? Stop camera monitoring first; new detections can be recorded again while a camera is running.')) return
    setDeleting(true); setDeleteMessage(''); setDeleteError(false); setNeedsAdminVerification(false)
    try {
      const response = await fetch(`${API}/admin/detections`, { method: 'DELETE', headers: { Authorization: `Bearer ${token}` } })
      const payload = await response.json().catch(() => null)
      if (!response.ok) throw new Error(payload?.detail || `Delete request returned HTTP ${response.status}`)
      await load()
      setDeleteMessage('All stored detection records and evidence images were deleted.')
    } catch (error) {
      setDeleteError(true)
      setDeleteMessage(error instanceof Error ? error.message : 'Could not delete stored data.')
    } finally { setDeleting(false) }
  }
  const metricRows = [
    { label: 'Total detection events', value: summary?.total_events, note: summary ? 'Confirmed events in local history' : 'Waiting for backend', icon: ScanSearch, color: 'violet' },
    { label: 'Active cameras', value: summary?.active_cameras, note: 'Sending recent frames', icon: Camera, color: 'blue' },
    { label: 'Currently visible phones', value: summary?.visible_detections, note: 'Confirmed in current frames', icon: Smartphone, color: 'amber' },
    { label: "Today's detection events", value: summary?.today_events, note: 'Confirmed events today', icon: ChartNoAxesCombined, color: 'green' },
  ]
  const connected = summary !== null

  return <><PageHeader eyebrow="MONITORING OVERVIEW" title="Classroom overview" description="Live system status and confirmed detection activity." action={<><Link className="button button-primary" to="/live"><Radio size={16}/> Open live detection</Link><button className="button button-danger" onClick={() => void deleteAllData()} disabled={deleting}><Trash2 size={15}/>{deleting ? 'Deleting…' : 'Delete all data'}</button></>}/>
    {deleteMessage && <div className={deleteError ? 'error-banner' : 'admin-success-note'} role={deleteError ? 'alert' : 'status'}>{deleteError && <ShieldCheck size={15}/>}<span>{deleteMessage}</span>{needsAdminVerification && <Link className="text-link" to="/privacy">Open Privacy Settings <ArrowRight size={13}/></Link>}</div>}
    <div className={`notice-bar ${connected ? 'connected-notice' : ''}`}><span className="notice-icon"><ShieldCheck size={16}/></span><span><b>{connected ? (apiError ? 'Backend connection interrupted' : 'Local AI service connected') : 'Waiting for the AI service'}</b><small>{connected ? 'Metrics below are read from FastAPI and the local SQLite event store.' : `Start FastAPI at 127.0.0.1:8000 to load real metrics.${apiError ? ' The most recent values are shown until it reconnects.' : ''}`}</small></span>{connected ? <StatusPill status={apiError ? 'Stale data' : 'Connected'} tone={apiError ? 'amber' : 'green'}/> : <Link to="/live">Check connection <ArrowRight size={14}/></Link>}</div>
    <div className="metric-grid">{metricRows.map(({ label, value, note, icon: Icon, color }) => <Card className="metric-card" key={label}><div className={`metric-icon ${color}`}><Icon size={18}/></div><div className="metric-label">{label}</div><div className="metric-bottom"><strong>{value ?? '—'}</strong><span>{note}</span></div></Card>)}</div>
    <div className="dashboard-grid dashboard-grid-single"><Card className="activity-card"><CardHeading title="Daily detection activity" subtitle="Confirmed events in the last seven days"/><div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><AreaChart data={summary?.daily_activity ?? []} margin={{ top: 12, right: 8, left: -24, bottom: 0 }}><CartesianGrid stroke="var(--border)" strokeDasharray="3 5" vertical={false}/><XAxis dataKey="day" axisLine={false} tickLine={false} tick={{ fill:'var(--text-secondary)',fontSize:11 }} dy={10}/><YAxis axisLine={false} tickLine={false} tick={{ fill:'var(--text-secondary)',fontSize:11 }} allowDecimals={false}/><Tooltip contentStyle={{ background:'var(--surface)',border:'1px solid var(--border)',borderRadius:8,color:'var(--text)',fontSize:12 }}/><Area type="monotone" dataKey="count" name="Confirmed events" stroke="var(--text)" strokeWidth={2} fill="var(--surface-muted)"/></AreaChart></ResponsiveContainer>{!summary && <div className="chart-empty"><span><ChartNoAxesCombined size={18}/>Waiting for backend metrics</span></div>}</div><div className="chart-legend"><span><i className="legend-dot"/> Confirmed detection events</span><small>{summary ? 'SQLite · last 7 days' : 'No API data'}</small></div></Card></div>
    <div className="lower-grid"><Card><CardHeading title="Recent confirmed events" subtitle="Historical event records" action={<Link className="text-link" to="/history">View history <ArrowRight size={13}/></Link>}/>{summary?.recent_events.length ? <div className="recent-event-list">{summary.recent_events.slice(0,5).map(event => <div key={event.id}><span className="event-mini"><Smartphone size={14}/></span><span><b>{event.camera_name || event.camera_id}</b><small>{new Date(event.occurred_at).toLocaleString()}</small></span><strong>{(event.confidence*100).toFixed(1)}%</strong></div>)}</div> : <EmptyState icon={Clock3} title={summary ? 'No confirmed events yet' : 'Waiting for event history'} description={summary ? 'A phone must pass multi-frame verification before it appears in event history.' : 'Connect the FastAPI service to read the SQLite event store.'}/>}</Card><Card><CardHeading title="System health" subtitle="Current monitoring readiness"/><div className="health-list"><div><span className="health-icon violet"><MonitorPlay size={16}/></span><span><b>Camera service</b><small>{cameras.length ? `${cameras.length} stream record${cameras.length===1?'':'s'} tracked` : 'Waiting for camera frames'}</small></span><StatusPill status={cameras.some(c=>c.status==='active')?'Active':'Idle'} tone={cameras.some(c=>c.status==='active')?'green':'muted'}/></div><div><span className="health-icon blue"><Eye size={16}/></span><span><b>Detection engine</b><small>{connected ? 'Live API snapshot available' : 'Backend status unavailable'}</small></span><StatusPill status={connected?'Connected':'Unavailable'} tone={connected?'green':'amber'}/></div><div><span className="health-icon green"><ShieldCheck size={16}/></span><span><b>Evidence capture</b><small>Off by default · admin authorization required</small></span><StatusPill status="Disabled" tone="green"/></div></div><Link to="/privacy" className="health-link">Review privacy settings <ArrowUpRight size={14}/></Link></Card></div>
    <div className="dashboard-footnote"><span><ShieldCheck size={14}/>{connected ? 'Dashboard shows backend counts and confirmed event history.' : 'No fabricated detections or performance values are shown.'}</span><Link to="/testing">Explore AI testing <ArrowRight size={13}/></Link></div>
  </>
}
