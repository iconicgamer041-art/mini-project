import { useState } from 'react'
import { AlertTriangle, CalendarClock, Check, Database, Download, FileLock2, Info, LockKeyhole, Save, ShieldCheck, Trash2 } from 'lucide-react'
import { Card, CardHeading, Field, PageHeader, Select, Toggle } from '../components/ui'
import { getAdminToken, saveAdminToken } from '../services/adminAccess'

const API = `${import.meta.env.VITE_API_BASE_URL ?? ''}/api/v1`

export default function PrivacySettings() {
  const [evidence, setEvidence] = useState(false); const [retention, setRetention] = useState('7'); const [saved, setSaved] = useState(false)
  const [token, setToken] = useState(getAdminToken); const [adminStatus, setAdminStatus] = useState(''); const [operationError, setOperationError] = useState(''); const [busy, setBusy] = useState(false)

  async function verifyAdmin(value: string) {
    setToken(value); saveAdminToken(value); setAdminStatus(''); setOperationError('')
    if (!value) return
    setBusy(true)
    try {
      const response = await fetch(`${API}/admin/evidence`,{headers:{Authorization:`Bearer ${value}`},cache:'no-store'})
      const payload=await response.json().catch(()=>null)
      if(!response.ok)throw new Error(payload?.detail||`Admin API returned HTTP ${response.status}`)
      setEvidence(Boolean(payload.enabled));setAdminStatus('Administrator access verified')
    } catch(e) { setOperationError(e instanceof Error?e.message:'Administrator authorization failed') }
    finally { setBusy(false) }
  }

  async function setEvidencePreference(enabled: boolean) {
    setOperationError('')
    if(!token){setOperationError('Enter and verify the administrator API token before changing evidence capture.');return}
    if(enabled&&!window.confirm('Confirm appropriate classroom consent has been obtained. Enable evidence capture for confirmed detections?'))return
    setBusy(true)
    try {
      const params=new URLSearchParams({enabled:String(enabled),consent_confirmed:String(enabled)})
      const response=await fetch(`${API}/admin/evidence?${params}`,{method:'PUT',headers:{Authorization:`Bearer ${token}`}})
      const payload=await response.json().catch(()=>null)
      if(!response.ok)throw new Error(payload?.detail||`Admin API returned HTTP ${response.status}`)
      setEvidence(Boolean(payload.enabled));setAdminStatus(enabled?'Evidence enabled by authorized administrator':'Evidence capture disabled')
    } catch(e){setOperationError(e instanceof Error?e.message:'Could not update evidence settings')}
    finally{setBusy(false)}
  }

  async function dataAction(path: string, verb: 'DELETE') {
    if(!token){setOperationError('Enter and verify the administrator API token to manage stored data.');return}
    const message=path.endsWith('/evidence')?'Permanently delete all saved evidence image crops?':'Permanently delete all phone detection records, dashboard/history counts, analytics records, and saved evidence images? Stop active cameras first; new confirmed detections may be recorded again.'
    if(!window.confirm(message))return
    setBusy(true);setOperationError('')
    try{const response=await fetch(`${API}${path}`,{method:verb,headers:{Authorization:`Bearer ${token}`}});const payload=await response.json().catch(()=>null);if(!response.ok)throw new Error(payload?.detail||`Request returned HTTP ${response.status}`);setAdminStatus(path.endsWith('/evidence')?`Deleted ${payload.evidence_files_removed??0} evidence files`:'All detection records and associated evidence have been deleted.')}
    catch(e){setOperationError(e instanceof Error?e.message:'Could not delete the requested data')}
    finally{setBusy(false)}
  }

  return <><PageHeader eyebrow="DATA PROTECTION" title="Privacy settings" description="Control evidence capture and private event data." action={<span className={`status-pill ${evidence?'amber':'green'}`}><span className="status-dot"/>{evidence?'Evidence enabled':'Evidence disabled'}</span>}/>
    <div className="privacy-banner"><div className="privacy-banner-icon"><ShieldCheck size={21}/></div><div><b>Evidence capture is disabled by default</b><p>No classroom images are saved unless an administrator authorizes evidence capture after confirming appropriate consent.</p></div><span className="privacy-default">DEFAULT · OFF</span></div>
    <div className="privacy-settings-grid"><div className="privacy-main">
      <Card><CardHeading title="Photographic evidence" subtitle="Save a phone-centered crop only after multi-frame confirmation" action={<span className="settings-section-icon"><FileLock2 size={16}/></span>}/><Toggle label="Enable evidence capture" description="Evidence remains disabled until the local admin API verifies your token and consent confirmation." checked={evidence} onChange={value=>void setEvidencePreference(value)}/>
        <div className="admin-token-field"><Field label="Administrator API token" hint="Set CLASSWATCH_ADMIN_TOKEN in backend/.env. The token is held in this browser session only."><input className="text-input" type="password" autoComplete="off" value={token} onChange={e=>{setToken(e.target.value);saveAdminToken(e.target.value);setAdminStatus('')}} placeholder="Paste local administrator token"/></Field><button className="button button-secondary button-small" disabled={busy||!token} onClick={()=>void verifyAdmin(token)}><LockKeyhole size={14}/>{busy?'Checking…':'Verify token'}</button></div>
        {adminStatus&&<div className="admin-success-note"><Check size={14}/>{adminStatus}</div>}{operationError&&<div className="error-banner privacy-error"><AlertTriangle size={15}/><span>{operationError}</span></div>}
        {evidence&&<div className="admin-consent-note"><AlertTriangle size={15}/><span>Enabled for confirmed tracks. The backend writes only a phone-centered crop to private storage. Avoid enabling until classroom consent and retention expectations are in place.</span></div>}
        <div className="privacy-facts"><div><LockKeyhole size={16}/><span><b>Private storage</b><small>Evidence is outside the public frontend and requires administrator authorization.</small></span></div><div><Database size={16}/><span><b>Minimal capture</b><small>Confirmed phone crops only; no full-frame or continuous video archive.</small></span></div><div><ShieldCheck size={16}/><span><b>No identity features</b><small>No face recognition, student identification or audio recording.</small></span></div></div>
      </Card>
      <Card><CardHeading title="Retention policy" subtitle="Choose how long evidence should be kept" action={<span className="settings-section-icon"><CalendarClock size={16}/></span>}/><div className="form-grid"><Field label="Evidence retention period" hint="UI preference only; automated deletion policy is not implemented yet"><Select className="full-width" value={retention} onChange={v=>{setRetention(v);setSaved(false)}} options={[{label:'24 hours',value:'1'},{label:'7 days',value:'7'},{label:'14 days',value:'14'},{label:'30 days',value:'30'},{label:'90 days',value:'90'}]}/></Field><Field label="Data scope"><div className="scope-readonly"><Database size={15}/> Detection event records and phone crops</div></Field></div><div className="retention-note"><Info size={14}/> Retention selection currently stays in this page state; the backend does not automatically purge by age.</div></Card>
      <Card><CardHeading title="Data controls" subtitle="Manage locally stored classroom monitoring data"/><div className="data-action-row"><div><b>Delete all stored evidence</b><p>Permanently removes saved phone crops from private storage.</p></div><button className="button button-danger button-small" disabled={busy} onClick={()=>void dataAction('/admin/evidence','DELETE')}><Trash2 size={14}/> Delete evidence</button></div><div className="data-action-row"><div><b>Delete all stored data</b><p>Removes detection records and evidence images, clearing dashboard counts, history and analytics.</p></div><button className="button button-danger button-small" disabled={busy} onClick={()=>void dataAction('/admin/detections','DELETE')}><Trash2 size={14}/> Delete all data</button></div><div className="data-action-row"><div><b>Export data</b><p>Download an administrator data export.</p></div><button className="button button-secondary button-small" disabled title="Export endpoint not implemented"><Download size={14}/> Export data</button></div></Card>
      <div className="settings-actions"><button className="button button-primary" onClick={()=>{setSaved(true);window.setTimeout(()=>setSaved(false),2500)}}><Save size={15}/>{saved?'Preference saved for this view':'Save retention preference'}</button><span><LockKeyhole size={14}/> Administrator controls require local API token</span></div>
    </div><aside className="privacy-aside"><Card><div className="aside-heading"><div className="aside-icon green"><ShieldCheck size={17}/></div><b>Privacy safeguards</b></div><ul className="privacy-checklist"><li><Check size={15}/> Evidence off by default</li><li><Check size={15}/> Authorized admin change</li><li><Check size={15}/> Consent confirmation</li><li><Check size={15}/> Confirmed detections only</li><li><Check size={15}/> Phone-centered crop</li><li><Check size={15}/> Private image endpoint</li><li><Check size={15}/> No face or student identification</li><li><Check size={15}/> No audio recording</li></ul><div className="privacy-consent"><Info size={14}/><span>Obtain the required classroom consent before enabling evidence capture.</span></div></Card><Card className="privacy-state-card"><div className="privacy-state-icon"><ShieldCheck size={20}/></div><b>Current evidence status</b><span className={`status-pill ${evidence?'amber':'green'}`}><span className="status-dot"/>{evidence?'Enabled by administrator':'Disabled'}</span><small>{evidence?'Private crops only for confirmed detections.':'Images are not currently being captured.'}</small></Card></aside></div>
  </>
}
