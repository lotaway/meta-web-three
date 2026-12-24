import { apiClient } from './client'
import { ApiError } from './errors'
import { clearToken, getToken } from '@/lib/auth/tokenStorage'

export { getToken, setToken, clearToken, purgeExpiredToken } from '@/lib/auth/tokenStorage'

let initialized = false

const redirectToLogin = () => {
  if (typeof window !== 'undefined') window.location.href = '/login'
}

const handleTokenExpiration = async (error: ApiError) => {
  if (error.code !== '2003' && error.code !== '2004') return
  await clearToken()
  console.warn('Token expired, please login again')
  redirectToLogin()
}

const handleUnauthorized = async () => {
  await clearToken()
  redirectToLogin()
}

const handleForbidden = () => {
  console.warn('Access denied')
}

const handleNotFound = () => {
  console.warn('Resource not found')
}

const handleServerError = () => {
  console.error('Server error, please try again later')
}

const statusHandlers: Partial<Record<number, () => void | Promise<void>>> = {
  401: handleUnauthorized,
  403: handleForbidden,
  404: handleNotFound,
}

const handleStatus = (error: ApiError) => {
  const handler = statusHandlers[error.status]
  if (handler) return handler()
  if (error.status >= 500) handleServerError()
}

export function initializeApiInterceptors() {
  if (initialized) return
  initialized = true

  apiClient.addRequestInterceptor(async (config) => {
    const token = await getToken()
    if (token) {
      const headers = new Headers(config.headers)
      headers.set('Authorization', `Bearer ${token}`)
      config.headers = headers
    }

    console.log(`[API Request] ${config.method || 'GET'}`)

    return config
  })

  apiClient.addResponseInterceptor(async (response) => {
    console.log(`[API Response] ${response.status}`)

    if (response.headers.get('content-type')?.includes('application/json')) {
      const data = await response.clone().json()

      if (data.code && data.code !== '0000') {
        console.warn(`[API Warning] ${data.code}: ${data.message}`)
      }
    }

    return response
  })

  apiClient.addErrorInterceptor(async (error) => {
    console.error(`[API Error] ${error.code}: ${error.message}`)
    await handleTokenExpiration(error)
    await handleStatus(error)
    return error
  })
}
