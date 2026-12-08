export type Camera = { id: string; name: string; room: string; status: 'Connected' | 'Offline' | 'Setup required'; resolution: string; fps: number }
export type DetectionRecord = { id: string; timestamp: string; camera: string; confidence: number; evidence: boolean }
export type SettingToggle = { label: string; description: string; checked: boolean; onChange: (value: boolean) => void }
