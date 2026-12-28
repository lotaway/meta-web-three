import { useUserStore } from '@/stores/user'
import type { CommonResult } from '@/types/common'
import axios, { type AxiosInstance, type AxiosResponse, type InternalAxiosRequestConfig, type AxiosRequestConfig } from 'axios'
import { ElMessage, ElMessageBox } from 'element-plus'
import { HTTP_TIMEOUT, MESSAGE_DURATION } from '@/constants'
import { BASE_SERVER_URL } from '@/utils/env'
import { t } from '@/locales'

import { resolveServicePrefix } from '@/utils/servicePrefixMap'

const service: AxiosInstance = axios.create({
  baseURL: BASE_SERVER_URL,
  timeout: HTTP_TIMEOUT,
})

service.interceptors.request.use(
  (config: InternalAxiosRequestConfig) => {
    const url = config.url || ''
    const serviceId = resolveServicePrefix(url)
    if (serviceId) {
      config.url = `/${serviceId}${url.startsWith('/') ? '' : '/'}${url}`
    }
    const userStore = useUserStore()
    const token = userStore.userInfo.token
    if (token) {
      config.headers.Authorization = token
    }
    return config
  },
  e => Promise.reject(e),
)

function showErrorMessage(message: string): void {
  ElMessage({
    message,
    type: 'error',
    duration: MESSAGE_DURATION,
  })
}

function performRelogin(): void {
  const userStore = useUserStore()
  userStore.fedLogout()
  location.reload()
}

function confirmRelogin(): void {
  ElMessageBox.confirm(t('http.logoutMessage'), t('http.logoutTitle'), {
    confirmButtonText: t('http.reLogin'),
    cancelButtonText: t('http.stayCurrentPage'),
    type: 'warning',
  }).then(performRelogin).catch(action => {
    if (action !== 'cancel' && action !== 'close') showErrorMessage(t('http.reloginFailed'))
  })
}

function reportBusinessError(res: CommonResult<unknown>, code: string): void {
  showErrorMessage(res.message || t('http.requestFailed'))
  if (code !== '401') return
  confirmRelogin()
}

service.interceptors.response.use(
  (response: AxiosResponse) => {
    if (response.config.responseType === 'blob' || response.config.responseType === 'arraybuffer') return response
    const res = response.data as CommonResult<unknown>
    const code = String(res.code)
    if (code === '0000') {

      return response
    }
    reportBusinessError(res, code)
    return Promise.reject(new Error(res.message))
  },
  error => {
    showErrorMessage(error.message || t('http.requestFailed'))
    return Promise.reject(error)
  },
)

export function downloadBlob(config: AxiosRequestConfig): Promise<Blob> {
  return service.request<Blob>({ ...config, responseType: 'blob' }).then(response => response.data)
}

function http<T = unknown>(config: AxiosRequestConfig): Promise<CommonResult<T>> {
  return service.request<CommonResult<T>>(config).then(response => response.data)
}

http.get = <T = unknown>(url: string, config?: AxiosRequestConfig): Promise<CommonResult<T>> => {
  return http<T>({ ...config, method: 'GET', url })
}

http.post = <T = unknown>(url: string, data?: unknown, config?: AxiosRequestConfig): Promise<CommonResult<T>> => {
  return http<T>({ ...config, method: 'POST', url, data })
}

http.put = <T = unknown>(url: string, data?: unknown, config?: AxiosRequestConfig): Promise<CommonResult<T>> => {
  return http<T>({ ...config, method: 'PUT', url, data })
}

http.delete = <T = unknown>(url: string, config?: AxiosRequestConfig): Promise<CommonResult<T>> => {
  return http<T>({ ...config, method: 'DELETE', url })
}

http.patch = <T = unknown>(url: string, data?: unknown, config?: AxiosRequestConfig): Promise<CommonResult<T>> => {
  return http<T>({ ...config, method: 'PATCH', url, data })
}

export default http
