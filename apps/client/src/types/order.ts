export interface OrderItemView {
  id: number
  productId: number
  productName: string
  productPic: string | null
  productPrice: number
  productQuantity: number
}

export interface OrderView {
  id: number
  orderSn: string
  status: number
  orderStatus: string
  createTime: string | null
  paymentTime: string | null
  payType: number | null
  note: string | null
  totalAmount: number
  freightAmount: number
  couponAmount: number
  payAmount: number
  receiverName?: string | null
  receiverPhone?: string | null
  receiverProvince?: string | null
  receiverCity?: string | null
  receiverRegion?: string | null
  receiverDetailAddress?: string | null
  deliveryCompanyName?: string | null
  deliveryCompanyPhone?: string | null
  orderItems: OrderItemView[]
}
