import Constants from 'expo-constants'
import { Platform } from 'react-native'

function resolveDefaultPort(): number {
  const raw = process.env.EXPO_PUBLIC_API_PORT?.trim()
  if (!raw) return 10081
  const parsed = Number(raw)
  return Number.isInteger(parsed) && parsed > 0 && parsed <= 65535 ? parsed : 10081
}

export const DEFAULT_API_PORT = resolveDefaultPort()

export function getDevHost(): string {
  const hostUri = Constants.expoConfig?.hostUri
  if (hostUri) {
    return hostUri.split(':')[0]
  }
  if (Platform.OS === 'android') {
    return '10.0.2.2'
  }
  return 'localhost'
}

export function getApiBaseUrl(port: number = DEFAULT_API_PORT): string {
  const explicit = [
    process.env.EXPO_PUBLIC_BACK_API_HOST,
    process.env.NEXT_PUBLIC_BACK_API_HOST,
  ]
    .map(value => value?.trim())
    .find(value => Boolean(value))

  if (explicit) {
    return explicit.replace(/\/+$/, '')
  }
  return `http://${getDevHost()}:${port}`
}