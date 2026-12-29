export interface OrderItemViewModel {
  productId: number
  productName: string
  productPic: string
  productPrice: number
  productQuantity: number
  productAttr?: string
}

export interface OrderDetailViewModel {
  id: number
  orderSn: string
  status: number
  totalAmount: number
  freightAmount: number
  couponAmount: number
  promotionAmount?: number
  integrationAmount?: number
  discountAmount?: number
  payAmount: number
  orderItems: OrderItemViewModel[]
  createTime?: string
  paymentTime?: string
  payType?: number
  note?: string
  receiverName?: string
  receiverPhone?: string
  receiverPostCode?: string
  receiverProvince?: string
  receiverCity?: string
  receiverRegion?: string
  receiverDetailAddress?: string
  deliveryCompanyName?: string
  deliveryCompanyPhone?: string
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null
}

function toNumber(value: unknown, fallback = 0): number {
  if (typeof value === 'number' && Number.isFinite(value)) return value
  if (typeof value === 'string' && value.trim() && Number.isFinite(Number(value))) return Number(value)
  return fallback
}

function toText(value: unknown): string | undefined {
  return typeof value === 'string' && value.length > 0 ? value : undefined
}

function toOrderStatus(value: unknown): number {
  switch (value) {
    case 'CREATED':
    case 'PENDING_PAYMENT':
      return 0
    case 'PAID':
      return 1
    case 'SHIPPED':
      return 2
    case 'DELIVERED':
    case 'COMPLETED':
      return 3
    case 'CANCELED':
    case 'CANCELLED':
    case 'CLOSED':
      return 4
    case 'REFUNDING':
    case 'REFUNDED':
    case 'FAILED':
      return 5
    default:
      return -1
  }
}

function mapOrderItem(value: unknown): OrderItemViewModel | null {
  const item = asRecord(value)
  if (!item) return null
  const productId = toNumber(item.productId)
  const productName = toText(item.productName)
  if (!productId || !productName) return null
  const productQuantity = toNumber(item.quantity ?? item.productQuantity)
  const lineTotal = toNumber(item.totalPrice)
  const productPrice = toNumber(
    item.unitPrice ?? item.productPrice,
    productQuantity > 0 ? lineTotal / productQuantity : lineTotal
  )
  return {
    productId,
    productName,
    productPic: toText(item.imageUrl) ?? toText(item.productPic) ?? '',
    productPrice,
    productQuantity,
    productAttr: toText(item.productAttr),
  }
}

export function unwrapApiData(value: unknown): unknown {
  const response = asRecord(value)
  if (response && typeof response.code === 'string' && response.code !== '0000') {
    const message = toText(response.message) ?? `API request failed (${response.code})`
    throw new Error(message)
  }
  return response?.data ?? value
}

export function normalizeOrderDetail(value: unknown): OrderDetailViewModel | null {
  const data = asRecord(unwrapApiData(value))
  if (!data) return null
  const order = asRecord(data.order) ?? data
  const id = toNumber(order.id)
  if (!id) return null
  const rawItems = Array.isArray(data.items)
    ? data.items
    : Array.isArray(data.orderItems)
      ? data.orderItems
      : []
  const orderItems = rawItems.map(mapOrderItem).filter((item): item is OrderItemViewModel => item !== null)
  const itemTotal = orderItems.reduce((sum, item) => sum + item.productPrice * item.productQuantity, 0)
  const totalAmount = toNumber(order.totalAmount, itemTotal || toNumber(order.orderAmount ?? data.totalPrice))
  const payAmount = toNumber(order.payAmount ?? order.orderAmount, totalAmount)
  return {
    id,
    orderSn: toText(order.orderNo) ?? toText(order.orderSn) ?? String(id),
    status: toOrderStatus(order.orderStatus ?? order.status),
    totalAmount,
    freightAmount: toNumber(order.freightAmount ?? data.freightAmount),
    couponAmount: toNumber(order.couponAmount ?? data.couponAmount),
    promotionAmount: toNumber(order.promotionAmount),
    integrationAmount: toNumber(order.integrationAmount),
    discountAmount: toNumber(order.discountAmount),
    payAmount,
    orderItems,
    createTime: toText(order.createdAt) ?? toText(order.createTime),
    paymentTime: toText(order.paymentTime),
    payType: toNumber(order.paymentType ?? order.payType),
    note: toText(order.orderRemark) ?? toText(order.note),
    receiverName: toText(order.receiverName),
    receiverPhone: toText(order.receiverPhone),
    receiverPostCode: toText(order.receiverPostCode),
    receiverProvince: toText(order.receiverProvince),
    receiverCity: toText(order.receiverCity),
    receiverRegion: toText(order.receiverRegion),
    receiverDetailAddress: toText(order.receiverDetailAddress),
    deliveryCompanyName: toText(order.deliveryCompany) ?? toText(order.deliveryCompanyName),
    deliveryCompanyPhone: toText(order.deliveryPhone) ?? toText(order.deliveryCompanyPhone),
  }
}

export function normalizeOrderList(value: unknown): OrderDetailViewModel[] {
  const data = unwrapApiData(value)
  if (!Array.isArray(data)) throw new TypeError('Invalid order list response')
  return data
    .map(item => normalizeOrderDetail(item))
    .filter((item): item is OrderDetailViewModel => item !== null)
}
