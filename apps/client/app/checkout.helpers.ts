import type { OrderItemCreate } from '@/src/generated/api/models'

export interface OrderInfo {
  orderId: number
  amount: number
  couponDiscount: number
  payAmount: number
  productIds: number[]
  items: Array<{
    name: string
    price: number
    quantity: number
  }>
}

export interface CheckoutItemParam {
  id: number
  productName: string
  productPic: string
  price: number
  quantity: number
}

export interface AvailableCoupon {
  id: number
  name: string
  amount: number
  minPoint: number
  endTime: string
  useType: number
}

export interface CheckoutOrderDetail {
  order?: {
    orderAmount?: number | string | null
  }
  items?: Array<{
    productId?: number | string | null
    productName?: string | null
    productPic?: string | null
    unitPrice?: number | string | null
    quantity?: number | null
  }>
}

function isCheckoutItemParam(value: unknown): value is CheckoutItemParam {
  if (!value || typeof value !== 'object') return false
  const item = value as Record<string, unknown>
  return typeof item.id === 'number'
    && Number.isInteger(item.id)
    && typeof item.productName === 'string'
    && typeof item.productPic === 'string'
    && typeof item.price === 'number'
    && Number.isFinite(item.price)
    && typeof item.quantity === 'number'
    && Number.isInteger(item.quantity)
    && item.quantity > 0
}

export function parseCheckoutItems(itemsParam: string | string[] | undefined): CheckoutItemParam[] {
  if (typeof itemsParam !== 'string' || itemsParam.length === 0) return []
  try {
    const parsed: unknown = JSON.parse(itemsParam)
    return Array.isArray(parsed) ? parsed.filter(isCheckoutItemParam) : []
  } catch {
    return []
  }
}

export function parseOrderId(orderIdParam: string | string[] | undefined): number | null {
  const value = Array.isArray(orderIdParam) ? orderIdParam[0] : orderIdParam
  const orderId = Number(value)
  return Number.isInteger(orderId) && orderId > 0 ? orderId : null
}

export function isSuccessCode(code?: string): boolean {
  return code === '0000'
}

export function mapItemsToOrderCreate(items: CheckoutItemParam[]): OrderItemCreate[] {
  return items.map(item => ({
    productId: item.id,
    productName: item.productName,
    skuId: item.id,
    quantity: item.quantity,
    unitPrice: item.price,
    imageUrl: item.productPic
  }))
}

function mapItemsForView(items: CheckoutItemParam[]): OrderInfo['items'] {
  return items.map(item => ({
    name: item.productName,
    price: item.price,
    quantity: item.quantity
  }))
}

export function buildOrderInfo(orderId: number, detail: CheckoutOrderDetail, fallbackItems: CheckoutItemParam[]): OrderInfo {
  const items = detail.items?.map(item => ({
    name: item.productName ?? '',
    price: Number(item.unitPrice ?? 0),
    quantity: Number(item.quantity ?? 0)
  })) ?? mapItemsForView(fallbackItems)
  const productIds = detail.items?.map(item => Number(item.productId)).filter(id => Number.isInteger(id) && id > 0)
    ?? fallbackItems.map(item => item.id)
  const amount = Number(detail.order?.orderAmount ?? 0)
  return {
    orderId,
    amount,
    couponDiscount: 0,
    payAmount: amount,
    productIds,
    items
  }
}
