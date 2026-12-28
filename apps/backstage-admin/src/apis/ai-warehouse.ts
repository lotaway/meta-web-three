import http from '@/utils/http'

export interface AIWarehouseRequest {
  id?: number
  warehouseId: number
  warehouseName: string
  capabilityType: string
  requestData: string
  responseData?: string
  status: 'PENDING' | 'PROCESSING' | 'SUCCESS' | 'FALLBACK_USED' | 'FAILED'
  createdAt?: string
  updatedAt?: string
}

export interface AICapability {
  capabilityId: string
  capabilityName: string
  type: string
  endpoint: string
  fallbackType: string
  fallbackConfig?: string
  timeoutMs?: number
  retryCount?: number
  enabled: boolean
  priority?: number
  createdAt?: string
  updatedAt?: string
}

export interface LocationRecommendation {
  recommendedZone: string
  category: string
  velocity: number
  method: string
  adjacentCategories: string[]
}

export interface DemandForecast {
  forecast: number
  safetyStock: number
  method: string
  confidence: number
}

export interface RestockSuggestion {
  currentStock: number
  dailyConsumption: number
  reorderPoint: number
  suggestedQuantity: number
  urgency: 'HIGH' | 'NORMAL'
  leadTimeDays: number
  method: string
}

export interface WarehouseAnomaly {
  isAnomaly: boolean
  anomalyType: 'NORMAL' | 'SPIKE' | 'DROP'
  lowerBound?: number
  upperBound?: number
  method: string
  confidence?: number
}

export interface WarehouseQueryParam {
  pageNum?: number
  pageSize?: number
  warehouseId?: number
  capabilityType?: string
  status?: string
}

export function listAIWarehouseRequestsAPI(params: WarehouseQueryParam) {
  return http<{ list: AIWarehouseRequest[]; total: number }>({
    url: '/api/ai-warehouse/requests',
    method: 'get',
    params
  })
}

export function getAIWarehouseRequestAPI(id: number) {
  return http<AIWarehouseRequest>({
    url: `/api/ai-warehouse/requests/${id}`,
    method: 'get'
  })
}

export function createAIWarehouseRequestAPI(data: Partial<AIWarehouseRequest>) {
  return http<{ id: number }>({
    url: '/api/ai-warehouse/requests',
    method: 'post',
    data
  })
}

export function updateAIWarehouseRequestAPI(id: number, data: Partial<AIWarehouseRequest>) {
  return http<void>({
    url: `/api/ai-warehouse/requests/${id}`,
    method: 'put',
    data
  })
}

export function deleteAIWarehouseRequestAPI(id: number) {
  return http<void>({
    url: `/api/ai-warehouse/requests/${id}`,
    method: 'delete'
  })
}

export function listAICapabilitiesAPI() {
  return http<AICapability[]>({
    url: '/api/ai-warehouse/capabilities',
    method: 'get'
  })
}

export function enableAICapabilityAPI(id: string, enabled: boolean) {
  return http<void>({
    url: `/api/ai-warehouse/capabilities/${id}/enable`,
    method: 'put',
    data: { enabled }
  })
}

export function getLocationRecommendationAPI(warehouseId: number, params: Record<string, unknown>) {
  return http<{ recommendations: LocationRecommendation }>({
    url: `/api/ai-warehouse/warehouse/${warehouseId}/location-recommendation`,
    method: 'get',
    params
  })
}

export function getDemandForecastAPI(warehouseId: number, params: { historicalData?: string; days?: number }) {
  return http<{ forecasts: DemandForecast }>({
    url: `/api/ai-warehouse/warehouse/${warehouseId}/demand-forecast`,
    method: 'get',
    params
  })
}

export function getRestockSuggestionAPI(warehouseId: number, params: { currentStock?: number; dailyConsumption?: number }) {
  return http<{ suggestions: RestockSuggestion }>({
    url: `/api/ai-warehouse/warehouse/${warehouseId}/restock-suggestion`,
    method: 'get',
    params
  })
}

export function detectAnomaliesAPI(warehouseId: number, params: { sensorData?: string }) {
  return http<{ anomalies: WarehouseAnomaly }>({
    url: `/api/ai-warehouse/warehouse/${warehouseId}/anomaly-detection`,
    method: 'get',
    params
  })
}