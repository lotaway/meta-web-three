import * as SecureStore from 'expo-secure-store'

const TOKEN_KEY = 'meta_web_three_auth_token'
const EXPIRES_AT_KEY = 'meta_web_three_auth_token_expires_at'

const configuredTtl = Number(process.env.EXPO_PUBLIC_TOKEN_TTL_MS)
export const DEFAULT_TOKEN_TTL_MS = Number.isFinite(configuredTtl) && configuredTtl > 0
  ? configuredTtl
  : 24 * 60 * 60 * 1000

function isExpired(expiresAt: string | null): boolean {
  if (!expiresAt) return true
  const timestamp = Number(expiresAt)
  return !Number.isFinite(timestamp) || Date.now() >= timestamp
}

export async function getToken(): Promise<string | null> {
  const [token, expiresAt] = await Promise.all([
    SecureStore.getItemAsync(TOKEN_KEY),
    SecureStore.getItemAsync(EXPIRES_AT_KEY),
  ])
  if (!token) return null
  if (isExpired(expiresAt)) return null
  return token
}

export async function purgeExpiredToken(): Promise<void> {
  const expiresAt = await SecureStore.getItemAsync(EXPIRES_AT_KEY)
  if (isExpired(expiresAt)) {
    await clearToken()
  }
}

export async function setToken(token: string, ttlMs: number = DEFAULT_TOKEN_TTL_MS): Promise<void> {
  const ttl = Number.isFinite(ttlMs) && ttlMs > 0 ? ttlMs : DEFAULT_TOKEN_TTL_MS
  const expiresAt = Date.now() + ttl
  await Promise.all([
    SecureStore.setItemAsync(TOKEN_KEY, token),
    SecureStore.setItemAsync(EXPIRES_AT_KEY, String(expiresAt)),
  ])
}

export async function clearToken(): Promise<void> {
  await Promise.all([
    SecureStore.deleteItemAsync(TOKEN_KEY),
    SecureStore.deleteItemAsync(EXPIRES_AT_KEY),
  ])
}
