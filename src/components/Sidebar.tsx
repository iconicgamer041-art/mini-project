import { Activity, BarChart3, Camera, ChevronDown, CircleHelp, ClipboardList, Command, FileImage, LayoutDashboard, LockKeyhole, ScanSearch, Settings2, Shield, Signal, Sparkles } from 'lucide-react'
import { NavLink } from 'react-router-dom'

const navigation = [
  { label: 'OVERVIEW', items: [{ to: '/', label: 'Dashboard', icon: LayoutDashboard }, { to: '/live', label: 'Live detection', icon: ScanSearch, badge: 'LIVE' }] },
  { label: 'INSIGHTS', items: [{ to: '/history', label: 'Detection history', icon: ClipboardList }, { to: '/evidence', label: 'Evidence gallery', icon: FileImage }, { to: '/analytics', label: 'Analytics', icon: BarChart3 }, { to: '/classroom-analytics', label: 'Classroom analytics', icon: Activity }, { to: '/testing', label: 'AI testing', icon: Sparkles }] },
  { label: 'CONFIGURATION', items: [{ to: '/cameras', label: 'Camera management', icon: Camera }, { to: '/ai-settings', label: 'AI settings', icon: Settings2 }, { to: '/privacy', label: 'Privacy settings', icon: Shield }] },
]
export default function Sidebar() {
  return <aside className="sidebar"><NavLink to="/" className="brand"><span className="brand-mark"><ScanSearch size={19} strokeWidth={2} /></span><span className="brand-name">ClassWatch<span>CLASSROOM INTELLIGENCE</span></span></NavLink>
    <button className="workspace"><span className="workspace-icon"><Command size={16} /></span><span><b>Northview Academy</b><small>Administrator workspace</small></span><ChevronDown size={15} /></button>
    <nav className="nav-list">{navigation.map(group => <div className="nav-group" key={group.label}><div className="nav-label">{group.label}</div>{group.items.map(item => { const Icon = item.icon; return <NavLink key={item.to} to={item.to} end={item.to === '/'} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}><Icon size={17} /><span>{item.label}</span>{item.badge && <i>{item.badge}</i>}</NavLink> })}</div>)}</nav>
    <div className="sidebar-bottom"><div className="connection-card"><div className="connection-icon"><Signal size={16} /></div><div><b>System status</b><small><span className="green-dot" /> Ready to configure</small></div><span className="connection-chevron" /></div><button className="nav-link help-link"><CircleHelp size={17} /><span>Help & documentation</span></button>
      <div className="profile"><div className="avatar">AD</div><div className="profile-text"><b>Admin account</b><small>Local administrator</small></div><LockKeyhole size={15} className="profile-lock" /></div></div>
  </aside>
}
