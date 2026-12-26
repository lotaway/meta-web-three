export const USER_PERSIST_KEY = 'user'

export interface UserStorage {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
  removeItem(key: string): void
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function parseState(raw: string): Record<string, unknown> | null {
  try {
    const value: unknown = JSON.parse(raw)
    return isRecord(value) ? value : null
  } catch {
    return null
  }
}

function stripPassword(state: Record<string, unknown>): boolean {
  const userInfo = state.userInfo
  const hasNested = isRecord(userInfo) && 'password' in userInfo
  if (isRecord(userInfo) && hasNested) delete userInfo.password
  const hasTopLevel = 'password' in state
  if (hasTopLevel) delete state.password
  return hasNested || hasTopLevel
}

export function purgePersistedPassword(
  storage: UserStorage,
  key: string = USER_PERSIST_KEY,
): boolean {
  const raw = storage.getItem(key)
  if (raw === null) return false
  const state = parseState(raw)
  if (state === null) {

    storage.removeItem(key)
    return true
  }
  if (!stripPassword(state)) return false
  storage.setItem(key, JSON.stringify(state))
  return true
}
