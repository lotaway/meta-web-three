import { apiClient } from '@/src/lib/api'
import type { RefundHistoryItem } from '@/components/refund/RefundHistoryList'

export type OrderId = string | string[] | undefined

export function normalizeOrderId(value: OrderId): number | null {
  const raw = Array.isArray(value) ? value[0] : value
  const parsed = Number(raw)
  return Number.isSafeInteger(parsed) && parsed > 0 ? parsed : null
}

export function fetchRefundOrder(orderId: number) {
  return apiClient.get<unknown>(`/mall-trade-service/order/${orderId}`)
}

export function toRefundHistoryItem(value: unknown): RefundHistoryItem | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null
  const item = value as Record<string, unknown>
  const id = item.id
  const createTime = item.createTime
  const status = Number(item.status)
  const refundAmount = item.refundAmount
  if ((typeof id !== 'number' && typeof id !== 'string') || typeof createTime !== 'string' || !Number.isFinite(status)) return null
  if (typeof refundAmount !== 'number' && typeof refundAmount !== 'string') return null
  return { id, status, createTime, refundAmount }
}

export function buildRefundPayload(
  orderId: number,
  reason: string,
  refundAmount: string,
  description: string,
  proofImages: string[],
  refundType: number
) {
  return {
    orderId,
    reason,
    returnAmount: parseFloat(refundAmount),
    description,
    proofPics: proofImages.join(','),
    refundType,
  }
}
