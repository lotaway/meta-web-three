import type { CreateGroupBuyActivityParams, GroupBuyActivity } from '@/apis/groupBuying'

type Translate = (key: string) => string

export const getActivityFormValidationError = (form: CreateGroupBuyActivityParams): string | null => {
  if (!form.activityName.trim() || !form.productName.trim()) return 'groupBuying.fillRequiredFields'
  if (!Number.isSafeInteger(form.productId) || form.productId <= 0) return 'groupBuying.invalidProductId'
  if (!Number.isFinite(form.singlePrice) || form.singlePrice <= 0 ||
      !Number.isFinite(form.groupPrice) || form.groupPrice <= 0 || form.groupPrice >= form.singlePrice) {
    return 'groupBuying.invalidPriceRange'
  }
  if (!Number.isSafeInteger(form.requiredQuantity) || form.requiredQuantity < 2 || form.requiredQuantity > 100) {
    return 'groupBuying.invalidRequiredQuantity'
  }
  if (!Number.isSafeInteger(form.validityHours) || form.validityHours < 1 || form.validityHours > 168) {
    return 'groupBuying.invalidValidityHours'
  }
  const start = new Date(form.startTime).getTime()
  const end = new Date(form.endTime).getTime()
  return Number.isFinite(start) && Number.isFinite(end) && end > start
    ? null
    : 'groupBuying.invalidTimeRange'
}

export const toActivityFormData = (
  row: GroupBuyActivity,
  parseDate: (value: string) => string
): CreateGroupBuyActivityParams => ({
  activityName: row.activityName,
  productId: row.productId,
  productName: row.productName,
  singlePrice: row.singlePrice,
  groupPrice: row.groupPrice,
  requiredQuantity: row.requiredQuantity,
  validityHours: row.validityHours,
  startTime: parseDate(row.startTime),
  endTime: parseDate(row.endTime),
  status: row.status
})

export const getTeamStatusTagType = (status: string): 'success' | 'info' | 'danger' | 'warning' => {
  if (status === 'SUCCESS') return 'success'
  if (status === 'PENDING' || status === 'ACTIVE' || status === 'FORMING') return 'warning'
  if (status === 'FAILED' || status === 'CANCELLED') return 'danger'
  return 'info'
}

export const getOrderStatusTagType = (status: string): 'success' | 'info' | 'danger' | 'warning' => {
  if (status === 'SUCCESS' || status === 'PAID') return 'success'
  if (status === 'PENDING' || status === 'CREATED') return 'warning'
  if (status === 'FAILED' || status === 'CANCELLED') return 'danger'
  return 'info'
}

const teamStatusLabels: Record<string, string> = {
  PENDING: 'teamPending',
  FORMING: 'teamForming',
  SUCCESS: 'teamSuccess',
  FAILED: 'teamFailed',
  EXPIRED: 'teamExpired',
  CANCELLED: 'teamCancelled'
}

const orderStatusLabels: Record<string, string> = {
  PENDING: 'orderPending',
  CREATED: 'orderPending',
  PAID: 'orderPaid',
  SUCCESS: 'orderSuccess',
  FAILED: 'orderFailed',
  CANCELLED: 'orderCancelled',
  REFUNDED: 'orderRefunded'
}

export const getTeamStatusText = (status: string, translate: Translate) =>
  teamStatusLabels[status] ? translate(`groupBuying.${teamStatusLabels[status]}`) : status

export const getOrderStatusText = (status: string, translate: Translate) =>
  orderStatusLabels[status] ? translate(`groupBuying.${orderStatusLabels[status]}`) : status
