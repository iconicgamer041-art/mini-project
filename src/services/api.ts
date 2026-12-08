const configuredOrigin = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')
export const API = `${configuredOrigin}/api/v1`

const localConnectionKey = 'classwatch.localApiConnected'
const isLoopbackHost = (hostname: string) => hostname === 'localhost' || hostname === '127.0.0.1' || hostname === '[::1]'
const isLoopbackApi = (() => {
  if (!configuredOrigin) return false
  try { return isLoopbackHost(new URL(configuredOrigin).hostname) } catch { return false }
})()
const isPublicSite = typeof window !== 'undefined' && !isLoopbackHost(window.location.hostname)

export const needsLocalApiConnection = isLoopbackApi && isPublicSite
export const isLocalApiConnected = () => !needsLocalApiConnection || sessionStorage.getItem(localConnectionKey) === 'true'

function requestOptions(init: RequestInit = {}): RequestInit {
  if (needsLocalApiConnection && !isLocalApiConnected()) {
    throw new Error('Click “Connect local AI” in the top bar and allow loopback access to connect this site to the backend on your computer.')
  }
  const options = { cache: 'no-store' as RequestCache, ...init }
  if (needsLocalApiConnection) {
    return { ...options, targetAddressSpace: 'loopback' } as RequestInit & { targetAddressSpace: 'loopback' }
  }
  return options
}

export function apiFetch(path: string, init: RequestInit = {}) {
  try { return fetch(`${API}${path}`, requestOptions(init)) }
  catch (error) { return Promise.reject(error) }
}

export async function connectLocalApi() {
  if (!needsLocalApiConnection) return
  const response = await fetch(`${API}/health`, { cache: 'no-store', targetAddressSpace: 'loopback' } as RequestInit)
  if (!response.ok) throw new Error(`Local FastAPI returned HTTP ${response.status}. Start the backend and try again.`)
  const health = await response.json() as { status?: string }
  sessionStorage.setItem(localConnectionKey, 'true')
  return health
}
