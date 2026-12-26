import type { CommonPage } from '@/types/common'
import type { Recommendation, RecommendationRule } from '@/types/recommendation'
import http from '@/utils/http'

export interface RecommendationRuleQueryParams {
  pageNum?: number
  pageSize?: number
  ruleName?: string
  scene?: string
  status?: string
}

export interface CreateRecommendationRuleParams {
  ruleName: string
  scene: string
  type: string
  priority?: number
  maxItems?: number
  conditions?: string
  exclusions?: string
  boostFactor?: number
}

export interface RecommendationQueryParams {
  pageNum?: number
  pageSize?: number
  userId?: number
  scene?: string
}

export interface RecommendationStatistics {
  totalRules: number
  activeRules: number
  totalRecommendations: number
  totalClicks: number
  totalConversions: number
  avgClickThroughRate: number
  avgConversionRate: number
  sceneDistribution: Record<string, number>
  algorithmDistribution: Record<string, number>
}

export function getRecommendationRuleListAPI(params: RecommendationRuleQueryParams) {
  return http<CommonPage<RecommendationRule>>({
    url: '/api/admin/recommendation/rule/list',
    method: 'get',
    params,
  })
}

export function getRecommendationRuleByIdAPI(id: number) {
  return http<RecommendationRule>({
    url: `/api/admin/recommendation/rule/${id}`,
    method: 'get',
  })
}

export function createRecommendationRuleAPI(data: CreateRecommendationRuleParams) {
  return http<RecommendationRule>({
    url: '/api/admin/recommendation/rule',
    method: 'post',
    data,
  })
}

export function updateRecommendationRuleAPI(id: number, data: Partial<CreateRecommendationRuleParams>) {
  return http({
    url: `/api/admin/recommendation/rule/${id}`,
    method: 'put',
    data,
  })
}

export function deleteRecommendationRuleAPI(id: number) {
  return http({
    url: `/api/admin/recommendation/rule/${id}`,
    method: 'delete',
  })
}

export function activateRecommendationRuleAPI(id: number) {
  return http({
    url: `/api/admin/recommendation/rule/${id}/activate`,
    method: 'put',
  })
}

export function pauseRecommendationRuleAPI(id: number) {
  return http({
    url: `/api/admin/recommendation/rule/${id}/pause`,
    method: 'put',
  })
}

export function archiveRecommendationRuleAPI(id: number) {
  return http({
    url: `/api/admin/recommendation/rule/${id}/archive`,
    method: 'put',
  })
}

export function getRecommendationListAPI(params: RecommendationQueryParams) {
  return http<CommonPage<Recommendation>>({
    url: '/api/admin/recommendation/list',
    method: 'get',
    params,
  })
}

export function getRecommendationStatisticsAPI() {
  return http<RecommendationStatistics>({
    url: '/api/admin/recommendation/statistics',
    method: 'get',
  })
}

export type { Recommendation, RecommendationRule }

export interface RecommendationQueryParams {
  userId?: number
  scene?: string
  page?: number
  pageSize?: number
}

export interface RecommendationRuleQueryParams {
  scene?: string
  page?: number
  pageSize?: number
}

export interface GenerateRecommendationParams {
  userId: number
  scene: string
  algorithm: string
  maxItems?: number
}

export interface CreateRuleParams {
  ruleName: string
  scene: string
  type: string
}

export interface RecordBehaviorParams {
  userId: number
  skuCode: string
  behaviorType: string
}

export function getRecommendationByIdAPI(id: number) {
  return http<Recommendation>({
    url: `/api/recommendation/${id}`,
    method: 'get',
  })
}

export function getUserRecommendationsAPI(userId: number, params?: { scene?: string }) {
  return http<Recommendation[]>({
    url: `/api/recommendation/user/${userId}`,
    method: 'get',
    params,
  })
}

export function generateRecommendationAPI(data: GenerateRecommendationParams) {
  return http<{ recommendationId: number }>({
    url: '/api/recommendation/generate',
    method: 'post',
    data,
  })
}

export function recordBehaviorAPI(data: RecordBehaviorParams) {
  return http({
    url: '/api/recommendation/behavior',
    method: 'post',
    data,
  })
}

export function createRuleAPI(data: CreateRuleParams) {
  return http<{ ruleId: number }>({
    url: '/api/recommendation/rule',
    method: 'post',
    data,
  })
}

export function activateRuleAPI(id: number) {
  return http({
    url: `/api/recommendation/rule/${id}/activate`,
    method: 'post',
  })
}

export function deleteRuleAPI(id: number) {
  return http({
    url: `/api/recommendation/rule/${id}`,
    method: 'delete',
  })
}

export function getRulesBySceneAPI(scene: string) {
  return http<RecommendationRule[]>({
    url: `/api/recommendation/rule/scene/${scene}`,
    method: 'get',
  })
}
