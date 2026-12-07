import { useUserStore } from '@/stores/user'
import type { CommonResult } from '@/types/common'
import axios, { type AxiosInstance, type AxiosResponse, type InternalAxiosRequestConfig, type AxiosRequestConfig } from 'axios'
import { ElMessage, ElMessageBox } from 'element-plus'
import { HTTP_TIMEOUT, MESSAGE_DURATION } from '@/constants'
import { BASE_SERVER_URL } from '@/utils/env'
import { t } from '@/locales'

/**
 * Frontend path prefix -> backend service ID mapping.
 *
 * <p>The gateway runs the Spring Cloud Gateway discovery locator, so every
 * request path must carry a `/{serviceId}` prefix (for example
 * `/mall-catalog-service/product/list`) for the gateway to route the traffic to
 * the owning microservice. A missing prefix results in a 404.</p>
 */
const SERVICE_PREFIX_MAP: Record<string, string> = {
  '/product': 'mall-catalog-service',
  '/brand': 'mall-catalog-service',
  '/product-category': 'mall-catalog-service',
  '/productAttribute': 'mall-catalog-service',
  '/sku': 'mall-catalog-service',
  '/subject': 'mall-catalog-service',
  '/prefrenceArea': 'mall-trade-service',
  '/order': 'mall-trade-service',
  '/returnReason': 'mall-trade-service',
  '/returnApply': 'mall-trade-service',
  '/companyAddress': 'mall-trade-service',
  '/orderSetting': 'mall-trade-service',
  '/coupon': 'mall-trade-service',
  '/flash': 'mall-trade-service',
  '/home': 'mall-trade-service',
  '/admin': 'mall-user-service',
  '/role': 'mall-user-service',
  '/menu': 'mall-user-service',
  '/resource': 'mall-user-service',
  '/memberLevel': 'mall-user-service',
  '/sso': 'mall-user-service',
  '/member': 'mall-user-service',
  '/tenant': 'platform-service',
  '/developer': 'platform-service',
  '/cs': 'platform-service',
  '/api/mes': 'factory-service',
  '/api/pokayoke': 'factory-service',
  '/api/admin/ai-shopping': 'mall-catalog-service',
  '/api/forecasting': 'ai-service',
  '/api/v1/route-optimizer': 'ai-service',
  // The merged project controllers kept their original base path (/project-service/*)
  '/project-service': 'erp-management-service',
  '/api/digital-twin': 'factory-service',
  '/api/alert-rules': 'factory-service',
  '/api/v1/production': 'factory-service',
  '/api/crm': 'erp-management-service',
  '/api/hrm': 'erp-management-service',
  '/api/finance': 'finance-service',
  '/api/settlement': 'finance-service',
  '/api/budget': 'finance-service',
  '/api/social-commerce': 'mall-social-service',
  '/api/group-buying': 'mall-social-service',
  '/api/review': 'mall-catalog-service',
  '/api/admin/risk': 'mall-user-service',
  '/api/admin/user': 'mall-user-service',
  '/api/admin/user-action': 'mall-user-service',
  '/api/traceability': 'blockchain-service',
  '/api/v1/wallets': 'blockchain-service',
  '/commission': 'platform-service',
  // Supply-chain / logistics
  '/api/after-sale': 'mall-trade-service',
  '/api/admin/after-sale': 'mall-trade-service',
  '/api/admin/payment': 'mall-trade-service',
  '/api/cart': 'mall-trade-service',
  '/api/cash': 'finance-service',
  '/api/exchange-rates': 'finance-service',
  '/api/fixed-asset': 'finance-service',
  '/api/invoice': 'finance-service',
  '/api/dom': 'scm-inventory-service',
  '/api/inventory': 'scm-inventory-service',
  '/api/admin/inventory-alert': 'scm-inventory-service',
  '/api/warehouse': 'scm-inventory-service',
  '/api/supplier-performance': 'scm-inventory-service',
  // /api/supplier is served by two services; the longer key wins for the
  // supply-chain CRUD sub-path, everything else goes to the catalog domain.
  '/api/supplier/suppliers': 'scm-inventory-service',
  '/api/supplier': 'mall-catalog-service',
  '/api/logistics': 'scm-logistics-service',
  '/api/procurement': 'scm-logistics-service',
  '/api/rma': 'scm-logistics-service',
  '/api/admin/rma': 'scm-logistics-service',
  // Live / social / notification
  '/api/live': 'mall-social-service',
  '/api/admin/group-buy': 'mall-social-service',
  '/api/notification': 'platform-service',
  '/api/admin/notification': 'platform-service',
  '/api/admin/media': 'platform-service',
  // AI / analytics / blockchain
  '/api/ai-warehouse': 'ai-warehouse-service',
  '/api/analytics': 'data-pipeline',
  '/api/olap': 'data-pipeline',
  '/api/v1/analysis': 'platform-service',
  '/api/v1/solana': 'blockchain-service',
  '/api/admin/wallet': 'blockchain-service',
  '/api/recommendation': 'mall-catalog-service',
  '/api/admin/recommendation': 'mall-catalog-service',
}

const service: AxiosInstance = axios.create({
  baseURL: BASE_SERVER_URL,
  timeout: HTTP_TIMEOUT,
})

service.interceptors.request.use(
  (config: InternalAxiosRequestConfig) => {
    const url = config.url || ''
    const matchedPrefix = Object.keys(SERVICE_PREFIX_MAP)
      .sort((a, b) => b.length - a.length)
      .find(prefix => url.startsWith(prefix) || url.startsWith('/' + prefix))
    if (matchedPrefix) {
      const serviceId = SERVICE_PREFIX_MAP[matchedPrefix]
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
  }).then(performRelogin)
}

function reportBusinessError(res: CommonResult<unknown>, code: string): void {
  showErrorMessage(res.message)
  if (code !== '401') return
  confirmRelogin()
}

// Response interceptor
service.interceptors.response.use(
  (response: AxiosResponse) => {
    const res = response.data as CommonResult<unknown>
    const code = String(res.code)
    if (code === '0000') {
      // Return the full response object, with .data for callers to access the payload
      return response
    }
    reportBusinessError(res, code)
    return Promise.reject(new Error(res.message))
  },
  error => {
    showErrorMessage(error.message || 'Request failed')
    return Promise.reject(error)
  },
)

// http function - supports generics
// The response interceptor resolves with the full AxiosResponse, so `request`
// can be typed with CommonResult<T> and no suppression directive is needed.
function http<T = unknown>(config: AxiosRequestConfig): Promise<CommonResult<T>> {
  return service.request<CommonResult<T>>(config).then(response => response.data)
}

// Add convenience methods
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