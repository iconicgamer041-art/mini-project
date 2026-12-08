const apiOriginKey = 'classwatch.apiOrigin'
const localConnectionKey = 'classwatch.localApiConnected'
const loopbackAddressSpace = { targetAddressSpace: 'loopback' } as RequestInit & { targetAddressSpace: 'loopback' }

function getConfiguredOrigin() {
  const savedOrigin = typeof window !== 'undefined' ? window.localStorage.getItem(apiOriginKey) : null
  return (savedOrigin || import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')
}

export const API = `${getConfiguredOrigin()}/api/v1`
const configuredOrigin = getConfiguredOrigin()
const isLoopbackHost = (hostname: string) => hostname === 'localhost' || hostname === '127.0.0.1' || hostname === '[::1]'
const isLoopbackApi = (() => {
  if (!configuredOrigin) return false
  try { return isLoopbackHost(new URL(configuredOrigin).hostname) } catch { return false }
})()
const isPublicSite = typeof window !== 'undefined' && !isLoopbackHost(window.location.hostname)

export const needsLocalApiConnection = isLoopbackApi && isPublicSite
export const isLocalApiConnected = () => !isPublicSite || sessionStorage.getItem(localConnectionKey) === 'true'

export function saveApiOrigin(value: string) {
  const parsed = new URL(value.trim())
  const isLocal = isLoopbackHost(parsed.hostname)
  if (parsed.protocol !== 'https:' && !(isLocal && parsed.protocol === 'http:')) {
    throw new Error('Use an HTTPS address for a remote computer. HTTP is allowed only for localhost.')
  }
  if (parsed.pathname !== '/' || parsed.search || parsed.hash) {
    throw new Error('Enter only the server origin, such as https://computer.tailnet.ts.net, without a path.')
  }
  localStorage.setItem(apiOriginKey, parsed.origin)
  sessionStorage.removeItem(localConnectionKey)
}

export function getSavedApiOrigin() {
  return typeof window !== 'undefined' ? window.localStorage.getItem(apiOriginKey) : null
}

function requestOptions(init: RequestInit = {}): RequestInit {
  if (needsLocalApiConnection && !isLocalApiConnected()) {
    throw new Error('Click “Connect local AI” to allow this browser to reach the local backend. For a phone, configure a private HTTPS backend address first.')
  }
  const options = { cache: 'no-store' as RequestCache, ...init }
  return needsLocalApiConnection ? { ...options, ...loopbackAddressSpace } : options
}

export function apiFetch(path: string, init: RequestInit = {}) {
  try { return fetch(`${API}${path}`, requestOptions(init)) }
  catch (error) { return Promise.reject(error) }
}

export async function connectLocalApi() {
  const options = needsLocalApiConnection ? { cache: 'no-store' as RequestCache, ...loopbackAddressSpace } : { cache: 'no-store' as RequestCache }
  const response = await fetch(`${API}/health`, options)
  if (!response.ok) throw new Error(`FastAPI returned HTTP ${response.status}. Check the backend and API address.`)
  const health = await response.json() as { status?: string }
  if (isPublicSite) sessionStorage.setItem(localConnectionKey, 'true')
  return health
}
