import { ChevronRight, LoaderCircle, Menu, Moon, Radio, ShieldCheck, Sun, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import Sidebar from './Sidebar'
import { connectLocalApi, isLocalApiConnected, needsLocalApiConnection } from '../services/api'

const titles: Record<string, string> = { '/': 'Dashboard', '/live': 'Live detection', '/history': 'Detection history', '/evidence': 'Evidence gallery', '/analytics': 'Analytics', '/classroom-analytics': 'Classroom analytics', '/testing': 'AI testing', '/cameras': 'Camera management', '/ai-settings': 'AI settings', '/privacy': 'Privacy settings' }
export default function Layout({ children }: { children: React.ReactNode }) {
  const location = useLocation(); const [mobileOpen, setMobileOpen] = useState(false)
  const [localConnected, setLocalConnected] = useState(isLocalApiConnected)
  const [connecting, setConnecting] = useState(false)
  const [connectError, setConnectError] = useState('')
  const [theme, setTheme] = useState<'light'|'dark'>(() => localStorage.getItem('classwatch.theme') === 'dark' ? 'dark' : 'light')
  useEffect(() => { document.documentElement.dataset.theme = theme; localStorage.setItem('classwatch.theme',theme) }, [theme])
  async function connectBackend() {
    setConnecting(true); setConnectError('')
    try { await connectLocalApi(); setLocalConnected(true); window.location.reload() }
    catch (error) { setConnectError(error instanceof Error ? error.message : 'Could not connect to the local AI service.') }
    finally { setConnecting(false) }
  }
  return <div className="app-shell"><div className={`mobile-overlay ${mobileOpen ? 'show' : ''}`} onClick={() => setMobileOpen(false)} /><div className={`sidebar-wrap ${mobileOpen ? 'open' : ''}`}><button className="mobile-close" onClick={() => setMobileOpen(false)} aria-label="Close menu"><X size={20} /></button><Sidebar /></div><main className="main-area"><header className="topbar"><button className="mobile-menu" onClick={() => setMobileOpen(true)} aria-label="Open menu"><Menu size={19} /></button><div className="breadcrumbs"><span>Workspace</span><ChevronRight size={14} /><b>{titles[location.pathname] ?? 'Dashboard'}</b></div><div className="topbar-right">{needsLocalApiConnection ? <button className={`local-ai-connect ${localConnected ? 'connected' : ''}`} onClick={() => void connectBackend()} disabled={connecting} title={connectError || 'Connect this hosted page to the FastAPI service running on this computer'}>{connecting ? <LoaderCircle className="spin" size={14}/> : <Radio size={14}/>}<span>{connecting ? 'Connecting…' : localConnected ? 'Local AI connected · Recheck' : 'Connect local AI'}</span></button> : <span className="local-badge"><span className="green-dot" /> Local environment</span>}{connectError && <span className="local-connect-error" role="status">{connectError}</span>}<button className="icon-button theme-toggle" onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')} title={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`} aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}>{theme === 'light' ? <Moon size={17}/> : <Sun size={17}/>}</button><Link className="secure-label" to="/privacy"><ShieldCheck size={15} /> Privacy-first</Link></div></header><div className="page-content">{children}<footer className="footer"><span>ClassWatch <span className="footer-dot">·</span> Classroom monitoring</span><span>{localConnected ? 'Local AI connected · processing on this computer' : needsLocalApiConnection ? 'Connect local AI to load live data' : 'Local API connection'}</span></footer></div></main></div>
}
