import type { useTranslation } from 'react-i18next'

type PasskeyErrorScope = 'register' | 'login'
type Translate = ReturnType<typeof useTranslation>['t']

type PasskeyRuntimeError = {
  code?: string
  message?: string
}

function toPasskeyRuntimeError(error: unknown): PasskeyRuntimeError | null {
  if (typeof error !== 'object' || error === null) return null
  const value = error as Record<string, unknown>
  return {
    code: typeof value.code === 'string' ? value.code : undefined,
    message: typeof value.message === 'string' ? value.message : undefined,
  }
}

const codeMessageResolvers: Record<string, (t: Translate) => string> = {
  BUSY: t => t('passkey.busy'),
  UNSUPPORTED: t => t('passkey.unsupported'),
}

export function getPasskeyErrorMessage(error: unknown, scope: PasskeyErrorScope, t: Translate): string {
  const runtimeError = toPasskeyRuntimeError(error)
  const resolver = runtimeError?.code ? codeMessageResolvers[runtimeError.code] : undefined
  if (resolver) return resolver(t)
  if (scope === 'login' && runtimeError?.code === 'AUTH_ERROR') return t('passkey.auth_failed')
  if (runtimeError?.message) return runtimeError.message
  return scope === 'register' ? t('passkey.register_failed') : t('passkey.login_failed')
}
