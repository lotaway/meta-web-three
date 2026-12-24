import { apiClient } from './client'
import {
  type Query,
  type Mutation,
  type QueryRecommendationsArgs,
  type QueryRecommendationsBySceneArgs,
  type QueryRecommendationMetricsArgs,
  type QueryUserBehaviorHistoryArgs,
  type MutationGenerateRecommendationArgs,
  type MutationRecordBehaviorArgs,
  type MutationMarkRecommendationClickedArgs,
  type MutationMarkRecommendationPurchasedArgs,
  type Maybe,
} from '@/src/generated/graphql/types'

type RecommendationsQuery = Pick<Query, 'recommendations'>
type RecommendationsQueryVariables = QueryRecommendationsArgs

type RecommendationsBySceneQuery = Pick<Query, 'recommendationsByScene'>
type RecommendationsBySceneQueryVariables = QueryRecommendationsBySceneArgs

type RecommendationMetricsQuery = Pick<Query, 'recommendationMetrics'>
type RecommendationMetricsQueryVariables = QueryRecommendationMetricsArgs

type UserBehaviorHistoryQuery = Pick<Query, 'userBehaviorHistory'>
type UserBehaviorHistoryQueryVariables = QueryUserBehaviorHistoryArgs

type GenerateRecommendationMutation = Pick<Mutation, 'generateRecommendation'>
type GenerateRecommendationMutationVariables = MutationGenerateRecommendationArgs

type RecordBehaviorMutation = Pick<Mutation, 'recordBehavior'>
type RecordBehaviorMutationVariables = MutationRecordBehaviorArgs

type MarkRecommendationClickedMutation = Pick<Mutation, 'markRecommendationClicked'>
type MarkRecommendationClickedMutationVariables = MutationMarkRecommendationClickedArgs

type MarkRecommendationPurchasedMutation = Pick<Mutation, 'markRecommendationPurchased'>
type MarkRecommendationPurchasedMutationVariables = MutationMarkRecommendationPurchasedArgs

// These mutations don't exist in the current schema; use void/any shapes if needed
type MarkPurchasedByProductMutation = Record<string, never>
type MarkPurchasedByProductMutationVariables = Record<string, unknown>
type MarkPurchasedByProductsMutation = Record<string, never>
type MarkPurchasedByProductsMutationVariables = Record<string, unknown>

interface GraphQLResponse<T> {
  data?: T
  errors?: Array<{ message: string }>
}

async function query<TData, TVariables>(
  queryStr: string,
  variables: TVariables,
): Promise<TData> {
  const res = await apiClient.post<GraphQLResponse<TData>>('/graphql', { query: queryStr, variables })
  if (res.errors) throw new Error(res.errors[0].message)
  return res.data as TData
}

async function mutate<TData, TVariables>(
  mutationStr: string,
  variables: TVariables,
): Promise<TData> {
  return query<TData, TVariables>(mutationStr, variables)
}

const GET_RECOMMENDATIONS = `query Recommendations($userId: ID!, $limit: Int) {
  recommendations(userId: $userId, limit: $limit) {
    id userId productId score algorithm reason position isClicked isPurchased createdAt
  }
}`

const GET_RECOMMENDATIONS_BY_SCENE = `query RecommendationsByScene($userId: ID!, $scene: String!, $limit: Int) {
  recommendationsByScene(userId: $userId, scene: $scene, limit: $limit) {
    id userId productId score algorithm reason position isClicked isPurchased createdAt
  }
}`

const GET_RECOMMENDATION_METRICS = `query RecommendationMetrics($userId: ID!) {
  recommendationMetrics(userId: $userId) {
    totalRecommendations clickedCount purchasedCount clickThroughRate conversionRate
  }
}`

const GET_BEHAVIOR_HISTORY = `query UserBehaviorHistory($userId: ID!, $limit: Int) {
  userBehaviorHistory(userId: $userId, limit: $limit) {
    id userId productId behaviorType behaviorValue timestamp sessionId source
  }
}`

const MUTATE_GENERATE = `mutation GenerateRecommendation($userId: ID!, $scene: String!, $algorithm: String!, $maxItems: Int) {
  generateRecommendation(userId: $userId, scene: $scene, algorithm: $algorithm, maxItems: $maxItems) {
    id userId scene algorithm score status items { skuCode skuName score rank reason }
    clickCount conversionCount impressionCount createdAt expiresAt
  }
}`

const MUTATE_RECORD_BEHAVIOR = `mutation RecordBehavior($userId: ID!, $skuCode: String!, $behaviorType: String!) {
  recordBehavior(userId: $userId, skuCode: $skuCode, behaviorType: $behaviorType)
}`

const MUTATE_CLICK = `mutation MarkRecommendationClicked($id: ID!) {
  markRecommendationClicked(id: $id)
}`

const MUTATE_PURCHASE = `mutation MarkRecommendationPurchased($id: ID!) {
  markRecommendationPurchased(id: $id)
}`

const MUTATE_PURCHASE_BY_PRODUCT = `mutation MarkPurchasedByProduct($userId: ID!, $productId: ID!) {
  markPurchasedByProduct(userId: $userId, productId: $productId)
}`

const MUTATE_PURCHASE_BY_PRODUCTS = `mutation MarkPurchasedByProducts($userId: ID!, $productIds: [ID!]!) {
  markPurchasedByProducts(userId: $userId, productIds: $productIds)
}`

export const recommendationHooks = {
  getRecommendations: (userId: number, limit = 10) =>
    query<RecommendationsQuery, RecommendationsQueryVariables>(GET_RECOMMENDATIONS, { userId: String(userId), limit }),

  getRecommendationsByScene: (userId: number, scene: string, limit = 10) =>
    query<RecommendationsBySceneQuery, RecommendationsBySceneQueryVariables>(
      GET_RECOMMENDATIONS_BY_SCENE, { userId: String(userId), scene, limit }),

  getMetrics: (userId: number) =>
    query<RecommendationMetricsQuery, RecommendationMetricsQueryVariables>(
      GET_RECOMMENDATION_METRICS, { userId: String(userId) }),

  getBehaviorHistory: (userId: number, limit = 50) =>
    query<UserBehaviorHistoryQuery, UserBehaviorHistoryQueryVariables>(
      GET_BEHAVIOR_HISTORY, { userId: String(userId), limit }),

  generateRecommendation: (userId: number, scene: string, algorithm: string, maxItems = 10) =>
    mutate<GenerateRecommendationMutation, GenerateRecommendationMutationVariables>(
      MUTATE_GENERATE, { userId: String(userId), scene, algorithm, maxItems }),

  recordBehavior: (userId: number, skuCode: string, behaviorType: string) =>
    mutate<RecordBehaviorMutation, RecordBehaviorMutationVariables>(
      MUTATE_RECORD_BEHAVIOR, { userId: String(userId), skuCode, behaviorType }),

  markClicked: (id: number) =>
    mutate<MarkRecommendationClickedMutation, MarkRecommendationClickedMutationVariables>(
      MUTATE_CLICK, { id: String(id) }),

  markPurchased: (id: number) =>
    mutate<MarkRecommendationPurchasedMutation, MarkRecommendationPurchasedMutationVariables>(
      MUTATE_PURCHASE, { id: String(id) }),

  markPurchasedByProduct: (userId: number, productId: number) =>
    mutate<MarkPurchasedByProductMutation, MarkPurchasedByProductMutationVariables>(
      MUTATE_PURCHASE_BY_PRODUCT, { userId: String(userId), productId: String(productId) }),

  markPurchasedByProducts: (userId: number, productIds: number[]) =>
    mutate<MarkPurchasedByProductsMutation, MarkPurchasedByProductsMutationVariables>(
      MUTATE_PURCHASE_BY_PRODUCTS, { userId: String(userId), productIds: productIds.map(id => String(id)) }),
}
