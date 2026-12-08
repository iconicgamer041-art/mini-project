export type AIConfig = {
  confidence: number
  imgsz: number
  tileEnabled: boolean
  confirmFrames: number
  cooldownSeconds: number
  processingFps: number
  verificationThreshold: number
  verificationMargin: number
}

export const DEFAULT_AI_CONFIG: AIConfig = {
  confidence: 0.25,
  imgsz: 640,
  tileEnabled: true,
  confirmFrames: 3,
  cooldownSeconds: 60,
  processingFps: 3,
  verificationThreshold: 0.45,
  verificationMargin: 0.08,
}

const STORAGE_KEY = 'classwatch.ai-config'

export function getAIConfig(): AIConfig {
  try {
    const value = localStorage.getItem(STORAGE_KEY)
    return value ? { ...DEFAULT_AI_CONFIG, ...JSON.parse(value) as Partial<AIConfig> } : DEFAULT_AI_CONFIG
  } catch {
    return DEFAULT_AI_CONFIG
  }
}

export function saveAIConfig(config: AIConfig): void {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(config))
}
