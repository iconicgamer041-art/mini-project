export type CameraProfile = {
  deviceId: string
  name: string
  zone: string
  width: number
  height: number
}

const STORAGE_KEY = 'classwatch.camera-profiles.v1'

export function getCameraProfiles(): CameraProfile[] {
  try {
    const value = localStorage.getItem(STORAGE_KEY)
    if (!value) return []
    const parsed = JSON.parse(value) as CameraProfile[]
    return Array.isArray(parsed) ? parsed.filter(camera => Boolean(camera.deviceId && camera.name)) : []
  } catch {
    return []
  }
}

export function saveCameraProfiles(profiles: CameraProfile[]) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(profiles))
}

/** Stable, URL-safe ID shared by Live Detection and Camera Management. */
export function cameraApiId(deviceId: string) {
  let hash = 2166136261
  for (let index = 0; index < deviceId.length; index += 1) {
    hash ^= deviceId.charCodeAt(index)
    hash = Math.imul(hash, 16777619)
  }
  return `web-${(hash >>> 0).toString(16)}`
}
