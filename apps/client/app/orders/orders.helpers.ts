import { Colors } from '@/constants/Colors'
import { useTranslation } from 'react-i18next'
import { apiClient } from '@/src/lib/api'
import { normalizeOrderList, type OrderDetailViewModel } from '@/adapters/orderAdapter'

type Translate = ReturnType<typeof useTranslation>['t']
type AppColors = typeof Colors.light

export const PAGE_SIZE = 10

export type OrderStatus = 'all' | 'unpaid' | 'undelivered' | 'received' | 'completed' | 'refund'

export const STATUS_TABS: OrderStatus[] = ['all', 'unpaid', 'undelivered', 'received', 'completed', 'refund']

export const STATUS_MAP: Record<OrderStatus, number | undefined> = {
  all: undefined,
  unpaid: 0,
  undelivered: 1,
  received: 2,
  completed: 3,
  refund: 4,
}

export function getStatusText(status: number, t: Translate): string {
  const statusTexts: Record<number, string> = {
    0: t('orders.status_unpaid'),
    1: t('orders.status_undelivered'),
    2: t('orders.status_received'),
    3: t('orders.status_completed'),
    4: t('orders.status_refund'),
  }
  return statusTexts[status] || t('orders.status_unknown')
}

export function getStatusColor(status: number, colors: AppColors): string {
  const statusColors: Record<number, string> = {
    0: '#FF6B35',
    1: '#4A90E2',
    2: '#5fcda2',
    3: '#8E8E93',
    4: '#FF3B30',
  }
  return statusColors[status] || colors.textSecondary
}


export async function fetchOrderPage(
  userId: number,
  status: number | undefined,
  pageNum: number
): Promise<OrderDetailViewModel[] | undefined> {
  if (!userId) return undefined
  const response = await apiClient.get<unknown>('/mall-trade-service/order/list', {
    params: { status, pageNum, pageSize: PAGE_SIZE },
  })
  return normalizeOrderList(response)
}

