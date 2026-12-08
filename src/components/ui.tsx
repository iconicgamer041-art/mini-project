import type { ReactNode } from 'react'
import { ChevronDown, Info } from 'lucide-react'

export function PageHeader({ eyebrow, title, description, action }: { eyebrow?: string; title: string; description?: string; action?: ReactNode }) {
  return <div className="page-header"><div>{eyebrow && <div className="eyebrow">{eyebrow}</div>}<h1>{title}</h1>{description && <p>{description}</p>}</div>{action && <div className="header-action">{action}</div>}</div>
}
export function Card({ children, className = '' }: { children: ReactNode; className?: string }) { return <section className={`card ${className}`}>{children}</section> }
export function CardHeading({ title, subtitle, action }: { title: string; subtitle?: string; action?: ReactNode }) { return <div className="card-heading"><div><h2>{title}</h2>{subtitle && <p>{subtitle}</p>}</div>{action}</div> }
export function StatusPill({ status, tone = 'muted' }: { status: string; tone?: 'green' | 'amber' | 'red' | 'muted' }) { return <span className={`status-pill ${tone}`}><span className="status-dot" />{status}</span> }
export function Select({ label, value, onChange, options, className = '' }: { label?: string; value: string; onChange: (value: string) => void; options: { label: string; value: string }[]; className?: string }) {
  return <label className={`select-wrap ${className}`}>{label && <span className="field-label">{label}</span>}<span className="select-control"><select value={value} onChange={e => onChange(e.target.value)}>{options.map(o => <option key={o.value} value={o.value}>{o.label}</option>)}</select><ChevronDown size={15} /></span></label>
}
export function EmptyState({ title, description, icon: Icon = Info }: { title: string; description: string; icon?: typeof Info }) { return <div className="empty-state"><div className="empty-icon"><Icon size={21} /></div><strong>{title}</strong><p>{description}</p></div> }
export function Toggle({ label, description, checked, onChange }: { label: string; description: string; checked: boolean; onChange: (v: boolean) => void }) { return <div className="toggle-row"><div><strong>{label}</strong><p>{description}</p></div><button className={`toggle ${checked ? 'on' : ''}`} aria-label={`${label}: ${checked ? 'on' : 'off'}`} aria-pressed={checked} onClick={() => onChange(!checked)}><span /></button></div> }
export function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) { return <label className="field"><span className="field-label">{label}</span>{children}{hint && <span className="field-hint">{hint}</span>}</label> }
