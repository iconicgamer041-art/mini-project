import { Check, ChevronRight, LoaderCircle, Menu, Moon, Radio, Settings2, ShieldCheck, Sun, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import Sidebar from './Sidebar'
import { connectLocalApi, getSavedApiOrigin, isLocalApiConnected, needsLocalApiConnection, saveApiOrigin } from '../services/api'

const titles: Record<string, string> = { '/': 'Dashboard', '/live': 'Live detection', '/history': 'Detection history', '/evidence': 'Evidence gallery', '/analytics': 'Analytics', '/classroom-analytics': 'Classroom analytics', '/testing': 'AI testing', '/cameras': 'Camera management', '/ai-settings': 'AI settings', '/privacy': 'Privacy settings' }

export default function Layout({ children }: { children: React.ReactNode }) {
  const location = useLocation()
  const [mobileOpen, setMobileOpen] = useState(false)
  const [localConnected, setLocalConnected] = useState(isLocalApiConnected)
  const [connecting, setConnecting] = useState(false)
  const [connectError, setConnectError] = useState('')
  const [showApiSettings, setShowApiSettings] = useState(false)
  const [apiOrigin, setApiOrigin] = useState(getSavedApiOrigin() ?? '')
  const [apiSaveError, setApiSaveError] = useState('')
  const [theme, setTheme] = useState<'light'|'dark'>(() => localStorage.getItem('classwatch.theme') === 'dark' ? 'dark' : 'light')

  useEffect(() => { document.documentElement.dataset.theme = theme; localStorage.setItem('classwatch.theme', theme) }, [theme])

  async function connectBackend() {
    setConnecting(true); setConnectError('')
    try {
      await connectLocalApi()
      setLocalConnected(true)
      window.location.reload()
    } catch (error) {
      setConnectError(error instanceof Error ? error.message : 'Could not connect to the AI service.')
      setLocalConnected(false)
    } finally { setConnecting(false) }
  }

  function saveApiSettings(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault(); setApiSaveError('')
    try {
      saveApiOrigin(apiOrigin)
      window.location.reload()
    } catch (error) {
      setApiSaveError(error instanceof Error ? error.message : 'Enter a valid backend address.')
    }
  }

  const publicSite = typeof window !== 'undefined' && !['localhost', '127.0.0.1', '[::1]'].includes(window.location.hostname)

  return <div className="app-shell">
    <div className={`mobile-overlay ${mobileOpen ? 'show' : ''}`} onClick={() => setMobileOpen(false)} />
    <div className={`sidebar-wrap ${mobileOpen ? 'open' : ''}`}><button className="mobile-close" onClick={() => setMobileOpen(false)} aria-label="Close menu"><X size={20} /></button><Sidebar /></div>
    <main className="main-area">
      <header className="topbar">
        <button className="mobile-menu" onClick={() => setMobileOpen(true)} aria-label="Open menu"><Menu size={19} /></button>
        <div className="breadcrumbs"><span>Workspace</span><ChevronRight size={14} /><b>{titles[location.pathname] ?? 'Dashboard'}</b></div>
        <div className="topbar-right">
          {publicSite && <>
            <button className="local-ai-connect api-settings-button" onClick={() => { setApiOrigin(getSavedApiOrigin() ?? ''); setApiSaveError(''); setShowApiSettings(true) }} title="Configure the private computer running FastAPI"><Settings2 size={14}/><span>Set AI address</span></button>
            <button className={`local-ai-connect ${localConnected ? 'connected' : ''}`} onClick={() => void connectBackend()} disabled={connecting} title={connectError || 'Check the configured FastAPI service'}>
              {connecting ? <LoaderCircle className="spin" size={14}/> : localConnected ? <Check size={14}/> : <Radio size={14}/>}
              <span>{connecting ? 'Checking…' : localConnected ? 'AI connected · Check' : needsLocalApiConnection ? 'Connect local AI' : 'Check AI connection'}</span>
            </button>
          </>}
          {!publicSite && <span className="local-badge"><span className="green-dot" /> Local environment</span>}
          {connectError && <span className="local-connect-error" role="status">{connectError}</span>}
          <button className="icon-button theme-toggle" onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')} title={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`} aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}>{theme === 'light' ? <Moon size={17}/> : <Sun size={17}/>}</button>
          <Link className="secure-label" to="/privacy"><ShieldCheck size={15} /> Privacy-first</Link>
        </div>
      </header>
      <div className="page-content">{children}<footer className="footer"><span>ClassWatch <span className="footer-dot">·</span> Classroom monitoring</span><span>{localConnected ? 'AI service connected' : needsLocalApiConnection ? 'Connect local AI to load live data' : 'Local API connection'}</span></footer></div>
    </main>
    {showApiSettings && <div className="api-settings-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) setShowApiSettings(false) }}>
      <section className="api-settings-dialog" role="dialog" aria-modal="true" aria-labelledby="api-settings-title">
        <button className="icon-button api-settings-close" onClick={() => setShowApiSettings(false)} aria-label="Close AI address settings"><X size={18}/></button>
        <span className="api-dialog-icon"><Radio size={19}/></span>
        <h2 id="api-settings-title">Connect this device to your AI computer</h2>
        <p>Enter the laptop’s private HTTPS address. On the laptop, run <code>tailscale serve --bg 8000</code>; install Tailscale on both devices and use the same account. Do not use a public tunnel.</p>
        <form onSubmit={saveApiSettings}>
          <label className="field"><span className="field-label">Private backend address</span><input className="text-input" type="url" inputMode="url" autoCapitalize="none" autoCorrect="off" placeholder="https://laptop-name.tailnet.ts.net" value={apiOrigin} onChange={event => setApiOrigin(event.target.value)} required /></label>
          <small className="field-hint">Use the HTTPS hostname shown by <code>tailscale serve status</code>. This setting is saved only in this browser.</small>
          {apiSaveError && <div className="api-settings-error" role="alert">{apiSaveError}</div>}
          <div className="api-settings-actions"><button type="button" className="button button-secondary" onClick={() => setShowApiSettings(false)}>Cancel</button><button type="submit" className="button button-primary">Save and reconnect</button></div>
        </form>
      </section>
    </div>}
  </div>
}
