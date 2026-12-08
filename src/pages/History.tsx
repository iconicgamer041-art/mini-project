import { CalendarDays, ChevronLeft, ChevronRight, Download, Filter, Image, Search, ShieldCheck, SlidersHorizontal, X } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Card, EmptyState, PageHeader, Select } from '../components/ui'
import { getAdminToken } from '../services/adminAccess'

type DetectionRecord = { id: number; camera_id: string; camera_name: string; occurred_at: string; confidence_percent: number; evidence_available: boolean }
type DetectionPage = { items: DetectionRecord[]; total: number; cameras: { camera_id: string; camera_name: string }[] }
const API = `${import.meta.env.VITE_API_BASE_URL ?? ''}/api/v1`
const PAGE_SIZE = 10

export default function History() {
  const [query, setQuery] = useState(''); const [date, setDate] = useState('all'); const [camera, setCamera] = useState('all'); const [page, setPage] = useState(1)
  const [data, setData] = useState<DetectionPage | null>(null); const [error, setError] = useState(''); const [selectedEvidence, setSelectedEvidence] = useState<{ id: number; url: string } | null>(null); const [evidenceError, setEvidenceError] = useState(''); const [loadingEvidence, setLoadingEvidence] = useState(false)
  const range = useMemo(() => { if (date === 'all') return {}; const now = new Date(); const from = new Date(now); if (date === 'today') from.setHours(0,0,0,0); else from.setDate(now.getDate() - (date === 'week' ? 6 : 29)); return { date_from: from.toISOString().slice(0,10), date_to: now.toISOString().slice(0,10) } }, [date])
  useEffect(() => {
    let cancelled = false
    const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String((page-1)*PAGE_SIZE) })
    if (query) params.set('search',query)
    if (camera !== 'all') params.set('camera_id',camera)
    if ('date_from' in range) { params.set('date_from',range.date_from!); params.set('date_to',range.date_to!) }
    fetch(`${API}/detections?${params}`,{cache:'no-store'}).then(async response => { if(!response.ok) throw new Error(`API returned HTTP ${response.status}`); return await response.json() as DetectionPage }).then(value => { if(!cancelled){setData(value);setError('')} }).catch(e => { if(!cancelled)setError(e instanceof Error?e.message:'Could not load detection history') })
    return () => { cancelled=true }
  },[page,query,date,camera,range])
  const maxPage = Math.max(1,Math.ceil((data?.total??0)/PAGE_SIZE))
  async function showEvidence(eventId: number) {
    setEvidenceError(''); setLoadingEvidence(true)
    try {
      const token = getAdminToken()
      if (!token) throw new Error('Add your administrator API token in Privacy & Evidence settings to view protected evidence.')
      const response = await fetch(`${API}/admin/detections/${eventId}/evidence`,{headers:{Authorization:`Bearer ${token}`},cache:'no-store'})
      if(!response.ok){const detail=await response.json().catch(()=>null);throw new Error(detail?.detail||`Evidence request returned HTTP ${response.status}`)}
      const blob=await response.blob(); const url=URL.createObjectURL(blob); setSelectedEvidence({id:eventId,url})
    } catch(e) { setEvidenceError(e instanceof Error?e.message:'Evidence could not be loaded') } finally { setLoadingEvidence(false) }
  }
  function closeEvidence(){if(selectedEvidence)URL.revokeObjectURL(selectedEvidence.url);setSelectedEvidence(null)}
  const rows=data?.items??[]
  const start=data?.total?(page-1)*PAGE_SIZE+1:0
  const end=Math.min(page*PAGE_SIZE,data?.total??0)

  return <><PageHeader eyebrow="EVENT LOG" title="Detection history" description="Review confirmed phone events saved in the local SQLite database." action={<button className="button button-secondary" disabled title="Export is not yet available"><Download size={15}/> Export report</button>}/>
    {error && <div className="error-banner"><ShieldCheck size={16}/><span>History service unavailable: {error}. Start FastAPI to load event records.</span></div>}
    <Card className="history-card"><div className="history-toolbar"><label className="search-box"><Search size={16}/><input value={query} onChange={e=>{setQuery(e.target.value);setPage(1)}} placeholder="Search camera or event ID…"/></label><div className="filter-controls"><Select value={date} onChange={v=>{setDate(v);setPage(1)}} options={[{label:'All dates',value:'all'},{label:'Today',value:'today'},{label:'Last 7 days',value:'week'},{label:'Last 30 days',value:'month'}]}/><Select value={camera} onChange={v=>{setCamera(v);setPage(1)}} options={[{label:'All cameras',value:'all'},...(data?.cameras??[]).map(c=>({label:c.camera_name,value:c.camera_id}))]}/><button className="button button-secondary button-small" onClick={()=>{setQuery('');setDate('all');setCamera('all');setPage(1)}}><Filter size={14}/> Reset</button></div></div>
      <div className="table-wrap"><table><thead><tr><th>EVENT</th><th>DATE & TIME</th><th>CAMERA</th><th>CONFIDENCE</th><th>EVIDENCE</th></tr></thead><tbody>{rows.map(record=><tr key={record.id}><td><span className="event-id">EVT-{String(record.id).padStart(6,'0')}</span></td><td>{new Date(record.occurred_at).toLocaleString()}</td><td>{record.camera_name||record.camera_id}</td><td><span className="confidence-value">{record.confidence_percent.toFixed(1)}%</span></td><td>{record.evidence_available?<button className="evidence-thumb" onClick={()=>void showEvidence(record.id)} disabled={loadingEvidence}><Image size={15}/>{loadingEvidence?'Loading…':'View private crop'}</button>:<span className="evidence-unavailable">Not captured</span>}</td></tr>)}</tbody></table>{rows.length===0 && <EmptyState icon={SlidersHorizontal} title={data ? 'No detection records' : 'Waiting for event history'} description={error ? 'Start the FastAPI service and refresh this page.' : query||date!=='all'||camera!=='all'?'Try different search terms or reset your filters.':'A record appears only after a phone track passes multi-frame confirmation. Historical events are separate from the current live detection count.'}/>}</div>
      <div className="table-footer"><span>Showing <b>{start}–{end}</b> of <b>{data?.total??'—'}</b> events</span><div><button disabled={page<=1} onClick={()=>setPage(p=>Math.max(1,p-1))}><ChevronLeft size={15}/></button><span>Page {page} of {maxPage}</span><button disabled={page>=maxPage} onClick={()=>setPage(p=>p+1)}><ChevronRight size={15}/></button></div></div>
    </Card>{evidenceError&&<div className="error-banner"><ShieldCheck size={16}/><span>{evidenceError}</span><button onClick={()=>setEvidenceError('')} aria-label="Dismiss"><X size={15}/></button></div>}<div className="privacy-inline"><CalendarDays size={15}/><span>Only confirmed tracks are stored. Evidence is a protected phone-centered crop and remains disabled by default.</span></div>
    {selectedEvidence&&<div className="evidence-modal" role="dialog" aria-modal="true" aria-label="Protected detection evidence" onClick={closeEvidence}><div className="evidence-modal-panel" onClick={e=>e.stopPropagation()}><div><span><ShieldCheck size={15}/> Private evidence · event {selectedEvidence.id}</span><button onClick={closeEvidence} aria-label="Close evidence"><X size={17}/></button></div><img src={selectedEvidence.url} alt="Phone-centered crop from a confirmed detection"/><small>Protected crop served by the local backend. No full classroom frame is retained by this evidence service.</small></div></div>}
  </>
}
