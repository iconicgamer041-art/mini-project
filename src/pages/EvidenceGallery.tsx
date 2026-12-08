import { useEffect, useState } from 'react'
import { FileImage, LockKeyhole, RefreshCw, ShieldCheck } from 'lucide-react'
import { Card, EmptyState, PageHeader, StatusPill } from '../components/ui'
import { getAdminToken } from '../services/adminAccess'
import { Link } from 'react-router-dom'

type EventRow = { id: number; camera_name: string; occurred_at: string; confidence_percent: number; evidence_available: boolean }
type EvidenceItem = EventRow & { imageUrl: string }
const API = `${import.meta.env.VITE_API_BASE_URL ?? ''}/api/v1`

export default function EvidenceGallery() {
  const [items, setItems] = useState<EvidenceItem[]>([])
  const [loading, setLoading] = useState(false)
  const [message, setMessage] = useState('')
  const [evidenceEnabled, setEvidenceEnabled] = useState<boolean | null>(null)
  const [refreshKey, setRefreshKey] = useState(0)
  useEffect(() => {
    let active = true
    const urls: string[] = []
    async function load() {
      const token = getAdminToken()
      let backendEvidenceEnabled: boolean | null = null
      try {
        const health = await fetch(`${API}/health`, { cache: 'no-store' })
        if (health.ok) { backendEvidenceEnabled = Boolean((await health.json()).evidence_enabled); setEvidenceEnabled(backendEvidenceEnabled) }
      } catch { /* Evidence availability remains unknown while the local API is offline. */ }
      if (!token) { setItems([]); setMessage(backendEvidenceEnabled === false ? 'Evidence capture is off, so no images have been saved. Administrator authorization and classroom consent are required to enable it.' : 'Enter and verify the administrator token in Privacy Settings to view private evidence.'); return }
      setLoading(true); setMessage('')
      try {
        const response = await fetch(`${API}/detections?limit=100`, { cache: 'no-store' })
        if (!response.ok) throw new Error(`Detection history returned HTTP ${response.status}`)
        const payload = await response.json() as { items: EventRow[] }
        const rows = payload.items.filter(row => row.evidence_available)
        const gallery: EvidenceItem[] = []
        for (const row of rows) {
          const image = await fetch(`${API}/admin/detections/${row.id}/evidence`, { headers: { Authorization: `Bearer ${token}` }, cache: 'no-store' })
          if (!image.ok) continue
          const url = URL.createObjectURL(await image.blob()); urls.push(url); gallery.push({ ...row, imageUrl: url })
        }
        if (active) setItems(gallery)
        if (!gallery.length && active) setMessage(rows.length ? 'No private evidence images could be loaded.' : backendEvidenceEnabled ? 'No evidence images are stored yet. Only new confirmed detections are captured after authorization; older events are not recreated.' : 'Evidence capture is off, so no images have been saved. Turn it on in Privacy Settings only after confirming appropriate classroom consent.')
      } catch (error) { if (active) setMessage(error instanceof Error ? error.message : 'Could not load private evidence.') }
      finally { if (active) setLoading(false) }
    }
    void load()
    return () => { active = false; urls.forEach(URL.revokeObjectURL) }
  }, [refreshKey])
  return <><PageHeader eyebrow="PRIVATE RECORDS" title="Evidence gallery" description="Authorized view of privately stored phone-centered evidence crops." action={<><StatusPill status={evidenceEnabled === null ? 'Status unknown' : evidenceEnabled ? 'Capture enabled' : 'Capture off'} tone={evidenceEnabled ? 'green' : 'muted'}/><button className="button button-secondary" onClick={() => setRefreshKey(value => value + 1)}><RefreshCw size={14}/> Refresh</button></>} />
    <div className="notice-bar"><span className="notice-icon"><ShieldCheck size={16}/></span><span><b>Private evidence only</b><small>Images require the administrator API token and exist only when evidence capture was authorized. No full-frame recordings or student identification are shown.</small></span></div>
    {loading ? <Card><EmptyState icon={LockKeyhole} title="Loading authorized evidence" description="Private image requests are checked by the local API."/></Card> : items.length ? <div className="evidence-gallery-grid">{items.map(item=><Card key={item.id} className="evidence-gallery-card"><img src={item.imageUrl} alt={`Phone-centered evidence from ${item.camera_name}`} /><div><b>{item.camera_name}</b><span>{new Date(item.occurred_at).toLocaleString()}</span><small>YOLO detector score {item.confidence_percent.toFixed(1)}%</small></div></Card>)}</div> : <Card><EmptyState icon={FileImage} title="No accessible evidence" description={message || 'Evidence is not available.'}/><div className="empty-state-action"><Link className="button button-secondary button-small" to="/privacy">Open Privacy Settings</Link></div></Card>}
  </>
}
