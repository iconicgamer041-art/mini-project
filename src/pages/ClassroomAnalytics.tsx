import { Activity, Camera, Clock3, Eye, Info, Phone, RefreshCw, ShieldCheck, Users } from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Card, CardHeading, EmptyState, PageHeader, StatusPill } from '../components/ui'

const API = `${import.meta.env.VITE_API_BASE_URL ?? ''}/api/v1`
type ActivitySignal = { status: 'unavailable' | 'available'; count: number | null; reason: string }
type Session = { session_id: string; camera_id: string; camera_name: string; started_at: string; ended_at: string | null; status: 'active'|'paused'|'ended'; duration_seconds: number; sample_count: number; people_detected_mean: number|null; people_detected_peak: number|null; mean_person_confidence: number|null; phone_events: number; timeline: { timestamp: string; visible_people_count: number; visible_confirmed_phones: number; visibility_status: string }[]; activity_signals: Record<string, ActivitySignal>; data_quality: { person_count: string; visibility: string; video_stored: boolean } }

export default function ClassroomAnalytics() {
  const [sessions, setSessions] = useState<Session[]>([])
  const [selected, setSelected] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const refresh = useCallback(async () => {
    try {
      const response = await fetch(`${API}/classroom/sessions?limit=50`, { cache: 'no-store' })
      if (!response.ok) throw new Error(`Backend returned HTTP ${response.status}`)
      const payload = await response.json() as { items: Session[] }
      setSessions(payload.items)
      setSelected(current => current && payload.items.some(item => item.session_id === current) ? current : payload.items[0]?.session_id ?? '')
      setError('')
    } catch (e) { setError(e instanceof Error ? e.message : 'Classroom analytics service is unavailable.') }
    finally { setLoading(false) }
  }, [])
  useEffect(() => { void refresh(); const timer = window.setInterval(() => void refresh(), 5000); return () => window.clearInterval(timer) }, [refresh])
  const report = useMemo(() => sessions.find(item => item.session_id === selected) ?? null, [sessions, selected])
  const current = sessions.find(item => item.status === 'active' || item.status === 'paused') ?? null
  const chartData = report?.timeline.map((item, index) => ({ time: new Date(item.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }), people: item.visible_people_count, phones: item.visible_confirmed_phones, index })) ?? []
  const metrics = [
    { label: 'Visible people · latest sample', value: report?.timeline[report.timeline.length - 1]?.visible_people_count ?? '—', note: report ? 'YOLO person class; sampled observation' : 'No session selected', icon: Users },
    { label: 'Peak people detected', value: report?.people_detected_peak ?? '—', note: report?.sample_count ? `${report.sample_count} saved samples` : 'No recorded samples', icon: Eye },
    { label: 'Confirmed phone events', value: report?.phone_events ?? '—', note: 'Existing verified phone event store', icon: Phone },
    { label: 'Session duration', value: report ? formatDuration(report.duration_seconds) : '—', note: report?.status ?? 'No session selected', icon: Clock3 },
  ]

  function downloadReport() {
    if (!report) return
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob); const anchor = document.createElement('a')
    anchor.href = url; anchor.download = `classwatch-session-${report.session_id.slice(0, 8)}.json`; anchor.click(); URL.revokeObjectURL(url)
  }

  return <>
    <PageHeader eyebrow="CLASSROOM OBSERVATIONS" title="Classroom analytics" description="Aggregate camera observations and verified phone events. This page does not estimate interest, emotion, or concentration." action={<div className="header-button-row"><button className="button button-secondary" onClick={() => void refresh()}><RefreshCw size={15}/> Refresh</button><button className="button button-secondary" onClick={downloadReport} disabled={!report}>Download session report</button><Link className="button button-primary" to="/live"><Camera size={15}/> Open live detection</Link></div>} />
    {error && <div className="error-banner"><Info size={16}/><span>{error}</span><button onClick={() => void refresh()} aria-label="Retry"><RefreshCw size={14}/></button></div>}
    <Card className="classroom-session-banner"><div><div className="eyebrow">CLASSROOM SESSION</div><h2>{current ? current.camera_name : 'No session running'}</h2><p>{current ? `Started ${new Date(current.started_at).toLocaleString()} · ${current.camera_id}` : 'Start monitoring on Live Detection, then start a session to collect aggregate samples.'}</p></div><StatusPill status={current?.status ?? 'No active session'} tone={current?.status === 'active' ? 'green' : 'muted'}/></Card>
    <div className="metric-grid classroom-metrics">{metrics.map(({label,value,note,icon:Icon}) => <Card className="metric-card" key={label}><div className="metric-icon"><Icon size={18}/></div><div className="metric-label">{label}</div><div className="metric-bottom"><strong>{value}</strong><span>{note}</span></div></Card>)}</div>
    <div className="analytics-grid classroom-grid">
      <Card className="trend-card"><CardHeading title="Classroom activity timeline" subtitle="Actual sampled people counts and confirmed phone detections" action={report ? <StatusPill status={`${report.sample_count} samples`} tone="muted"/> : undefined}/>
        {chartData.length ? <div className="classroom-chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={chartData} margin={{top:10,right:12,bottom:0,left:-20}}><CartesianGrid stroke="var(--border)" strokeDasharray="3 5" vertical={false}/><XAxis dataKey="time" axisLine={false} tickLine={false} tick={{fill:'var(--text-secondary)',fontSize:10}} minTickGap={24}/><YAxis axisLine={false} tickLine={false} tick={{fill:'var(--text-secondary)',fontSize:10}} allowDecimals={false}/><Tooltip contentStyle={{background:'var(--surface)',border:'1px solid var(--border)',borderRadius:8,color:'var(--text)',fontSize:12}}/><Line type="monotone" dataKey="people" name="People detected" stroke="var(--text)" strokeWidth={2} dot={false} connectNulls/><Line type="stepAfter" dataKey="phones" name="Visible confirmed phones" stroke="var(--text-secondary)" strokeDasharray="4 4" dot={false}/></LineChart></ResponsiveContainer></div> : <EmptyState icon={Activity} title={loading ? 'Loading session data' : 'No session samples yet'} description="Samples are recorded only while a classroom session is active and frames are processed."/>}
      </Card>
      <Card><CardHeading title="Activity signals" subtitle="Signals requiring a validated estimator"/>
        <div className="unavailable-signals">{Object.entries(report?.activity_signals ?? {teaching_area_orientation:{status:'unavailable',count:null,reason:'No validated estimator is configured.'},writing:{status:'unavailable',count:null,reason:'No validated estimator is configured.'},reading:{status:'unavailable',count:null,reason:'No validated estimator is configured.'},looking_away:{status:'unavailable',count:null,reason:'No validated estimator is configured.'},possible_drowsiness:{status:'unavailable',count:null,reason:'No validated estimator is configured.'}}).map(([key,signal])=><div key={key}><span>{labelSignal(key)}</span><StatusPill status="Unavailable" tone="muted"/><small>{signal.reason}</small></div>)}</div>
      </Card>
      <Card><CardHeading title="Session history" subtitle="Saved aggregate sessions only"/>{sessions.length ? <div className="classroom-session-list">{sessions.map(item=><button key={item.session_id} className={`classroom-session-row ${selected===item.session_id?'selected':''}`} onClick={()=>setSelected(item.session_id)}><span><b>{item.camera_name}</b><small>{new Date(item.started_at).toLocaleString()}</small></span><span><StatusPill status={item.status} tone={item.status==='active'?'green':item.status==='paused'?'amber':'muted'}/><small>{item.sample_count} samples</small></span></button>)}</div> : <EmptyState icon={Clock3} title={loading?'Loading sessions':'No saved sessions'} description="Begin a session from Live Detection to create real classroom observations."/>}</Card>
      <Card><CardHeading title="Camera visibility & data quality" subtitle="Limitations are included with each report"/><div className="quality-list"><p><Camera size={15}/><span>{report?.data_quality.person_count ?? 'Person counts require an active camera session.'}</span></p><p><Eye size={15}/><span>{report?.data_quality.visibility ?? 'Coverage status appears after real person detection samples.'}</span></p><p><ShieldCheck size={15}/><span>Continuous video is not stored. Session records contain sparse aggregate counts only.</span></p><p><Info size={15}/><span>Person detections are camera-wide estimates. Occlusion, distance, camera framing and missed detections are not ground-truth visibility measurements.</span></p></div></Card>
    </div>
    {report && <div className="privacy-inline"><Info size={15}/><span>Report period {new Date(report.started_at).toLocaleString()} – {report.ended_at ? new Date(report.ended_at).toLocaleString() : 'in progress'}. Mean visible people per sample: {report.people_detected_mean ?? 'unavailable'}; detector confidence mean: {report.mean_person_confidence == null ? 'unavailable' : `${(report.mean_person_confidence*100).toFixed(1)}%`} (not guaranteed accuracy).</span></div>}
  </>
}

function formatDuration(seconds: number) { const h=Math.floor(seconds/3600), m=Math.floor((seconds%3600)/60), s=seconds%60; return h ? `${h}h ${m}m` : m ? `${m}m ${s}s` : `${s}s` }
function labelSignal(value: string) { return value.replace(/_/g,' ').replace(/\b\w/g, character => character.toUpperCase()) }
