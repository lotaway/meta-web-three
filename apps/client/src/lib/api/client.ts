import { ApiError, isApiError } from './errors'
import { getApiBaseUrl } from './baseUrl'

type RequestInterceptor = (config: RequestInit) => RequestInit | Promise<RequestInit>
type ResponseInterceptor = (
  response: Response,
  config: RequestInit
) => Response | Promise<Response>
type ErrorInterceptor = (
  error: ApiError,
  config: RequestInit
) => ApiError | Promise<ApiError>

export type ApiQueryValue = string | number | boolean | null | undefined | readonly (string | number | boolean)[];
export type ApiQueryParams = Record<string, ApiQueryValue>;

export interface ApiRequestOptions extends RequestInit {
  params?: ApiQueryParams;
}

export interface ApiClientOptions {
  baseUrl: string
  timeout?: number
  onRequest?: RequestInterceptor
  onResponse?: ResponseInterceptor
  onError?: ErrorInterceptor
  retryTimes?: number
  retryDelay?: number
}

const defaultOptions: Required<Omit<ApiClientOptions, 'baseUrl'>> = {
  timeout: 10000,
  onRequest: (config) => config,
  onResponse: (response) => response,
  onError: (error) => error,
  retryTimes: 0,
  retryDelay: 1000,
}

function buildRequestConfig(options: RequestInit): RequestInit {
  const headers = new Headers(options.headers)
  if (!headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }
  return {
    ...options,
    headers,
  }
}

function appendQueryParams(url: string, params?: ApiQueryParams): string {
  if (!params) return url
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value === null || value === undefined) continue
    if (Array.isArray(value)) {
      value.forEach(item => search.append(key, String(item)))
    } else {
      search.append(key, String(value))
    }
  }
  const query = search.toString()
  if (!query) return url
  const hashIndex = url.indexOf('#')
  const target = hashIndex < 0 ? url : url.slice(0, hashIndex)
  const hash = hashIndex < 0 ? '' : url.slice(hashIndex)
  return `${target}${target.includes('?') ? '&' : '?'}${query}${hash}`
}

async function readErrorBody(response: Response): Promise<unknown> {
  const body = await response.text()
  try {
    return JSON.parse(body)
  } catch {
    return body
  }
}

export class ApiClient {
  private options: Required<ApiClientOptions>
  private requestInterceptors: RequestInterceptor[] = []
  private responseInterceptors: ResponseInterceptor[] = []
  private errorInterceptors: ErrorInterceptor[] = []

  constructor(options: ApiClientOptions) {
    this.options = {
      ...defaultOptions,
      ...options,
    }
  }

  addRequestInterceptor(interceptor: RequestInterceptor): void {
    this.requestInterceptors.push(interceptor)
  }

  addResponseInterceptor(interceptor: ResponseInterceptor): void {
    this.responseInterceptors.push(interceptor)
  }

  addErrorInterceptor(interceptor: ErrorInterceptor): void {
    this.errorInterceptors.push(interceptor)
  }

  private async executeInterceptors<T>(
    interceptors: ((config: T) => T | Promise<T>)[],
    value: T
  ): Promise<T> {
    let result = value
    for (const interceptor of interceptors) {
      result = await interceptor(result)
    }
    return result
  }

  private throwTimeoutOrOriginal(error: unknown): never {
    if (error instanceof Error && error.name === 'AbortError') {
      throw new ApiError('Request timed out', 'TIMEOUT_ERROR', 408)
    }
    throw error
  }

  private async fetchWithTimeout(
    url: string,
    options: RequestInit,
    timeout: number
  ): Promise<Response> {
    const controller = new AbortController()
    const timeoutId = setTimeout(() => controller.abort(), timeout)

    try {
      const response = await fetch(url, {
        ...options,
        signal: controller.signal,
      })
      clearTimeout(timeoutId)
      return response
    } catch (error) {
      clearTimeout(timeoutId)
      this.throwTimeoutOrOriginal(error)
    }
  }

  private async buildHandledError(
    response: Response,
    config: RequestInit
  ): Promise<ApiError> {
    const data = await readErrorBody(response)
    let handledError = ApiError.fromResponse(response, data)
    for (const interceptor of this.errorInterceptors) {
      handledError = await interceptor(handledError, config)
    }
    return handledError
  }

  private async parseSuccessBody(response: Response): Promise<unknown> {
    if (response.status === 204) {
      return null
    }
    return response.json()
  }

  private async executeResponseInterceptors(response: Response, config: RequestInit): Promise<Response> {
    let result = response
    for (const interceptor of this.responseInterceptors) {
      result = await interceptor(result, config)
    }
    return result
  }

  private async executeRequestAttempt(
    url: string,
    config: RequestInit
  ): Promise<unknown> {
    let response = await this.fetchWithTimeout(
      `${this.options.baseUrl}${url}`,
      config,
      this.options.timeout
    )
    response = await this.executeResponseInterceptors(response, config)

    if (!response.ok) {
      throw await this.buildHandledError(response, config)
    }
    return this.parseSuccessBody(response)
  }

  private delayRetry(attempt: number): Promise<void> {
    return new Promise((resolve) =>
      setTimeout(resolve, this.options.retryDelay * attempt)
    )
  }

  private async handleRetryError(
    error: unknown,
    attempt: number,
    maxAttempts: number
  ): Promise<void> {
    if (attempt >= maxAttempts) {
      throw isApiError(error) ? error : ApiError.fromError(error)
    }
    if (isApiError(error) && error.status >= 400 && error.status < 500) {
      throw error
    }
    await this.delayRetry(attempt)
  }

  private async request<T = unknown>(
    url: string,
    options: RequestInit = {}
  ): Promise<T> {
    let config = buildRequestConfig(options)
    config = await this.executeInterceptors(this.requestInterceptors, config)

    let attempt = 0
    const maxAttempts = this.options.retryTimes + 1
    while (attempt < maxAttempts) {
      try {
        return (await this.executeRequestAttempt(url, config)) as T
      } catch (error) {
        attempt++
        await this.handleRetryError(error, attempt, maxAttempts)
      }
    }

    throw new ApiError('Request failed', 'UNKNOWN_ERROR', 0)
  }

  get<T = unknown>(url: string, options?: ApiRequestOptions): Promise<T> {
    const { params, ...requestOptions } = options ?? {}
    return this.request<T>(appendQueryParams(url, params), { ...requestOptions, method: 'GET' })
  }

  post<T = unknown>(url: string, body?: unknown, options?: RequestInit): Promise<T> {
    return this.request<T>(url, {
      ...options,
      method: 'POST',
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  }

  put<T = unknown>(url: string, body?: unknown, options?: RequestInit): Promise<T> {
    return this.request<T>(url, {
      ...options,
      method: 'PUT',
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  }

  delete<T = unknown>(url: string, options?: ApiRequestOptions): Promise<T> {
    const { params, ...requestOptions } = options ?? {}
    return this.request<T>(appendQueryParams(url, params), { ...requestOptions, method: 'DELETE' })
  }

  patch<T = unknown>(url: string, body?: unknown, options?: RequestInit): Promise<T> {
    return this.request<T>(url, {
      ...options,
      method: 'PATCH',
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  }
}

/**
 * Numeric runtime options can be tuned without a rebuild via EXPO_PUBLIC_*
 * variables (Metro only inlines that prefix). Invalid values fall back to the
 * original defaults so a malformed env can never break the client.
 */
function readPositiveInt(name: string, fallback: number): number {
  const raw = process.env[name]?.trim()
  if (!raw) return fallback
  const parsed = Number(raw)
  return Number.isInteger(parsed) && parsed > 0 ? parsed : fallback
}

export const apiClient = new ApiClient({
  baseUrl: getApiBaseUrl(),
  timeout: readPositiveInt('EXPO_PUBLIC_API_TIMEOUT', 10000),
  retryTimes: readPositiveInt('EXPO_PUBLIC_API_RETRY_TIMES', 2),
  retryDelay: readPositiveInt('EXPO_PUBLIC_API_RETRY_DELAY', 1000),
})