import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react'
import { Alert } from 'react-native'
import { router, useLocalSearchParams, useFocusEffect } from 'expo-router'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { pay, type PayResult, type PaySuccessResult } from '@/lib/payment'
import { orderApi, payApi, addressApi, couponApi } from '@/api/generated'
import type { ApiResponseLong, ApiResponseMapStringObject, ApiResponseMapStringString, OrderItemCreate, MemberAddress } from '@/src/generated/api/models'
import { recommendationHooks } from '@/lib/api/graphql-hooks'
import { useAuth } from '@/contexts/AuthContext'
import type { WechatPayParams } from 'wechat-pay-module'

type PayMethod = 'wechat' | 'alipay' | 'stripe'
export type CheckoutColors = typeof Colors.light
type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>

interface PayMethodOption {
  id: PayMethod
  name: string
  icon: string
}

const PAY_METHODS: PayMethodOption[] = [
  { id: 'wechat', name: '微信支付', icon: 'weixin' },
  { id: 'alipay', name: '支付宝', icon: 'alipay' },
  { id: 'stripe', name: '银行卡', icon: 'creditcard' },
]

interface OrderInfo {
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

interface CheckoutItemParam {
  id: number
  productName: string
  productPic: string
  price: number
  quantity: number
}

interface AvailableCoupon {
  id: number
  name: string
  amount: number
  minPoint: number
  endTime: string
  useType: number
}

type PaymentParams = ApiResponseMapStringString['data']

interface PaymentContext {
  checkoutItems: CheckoutItemParam[]
  selectedAddress: MemberAddress | null
  selectedCoupon: AvailableCoupon | null
  orderRemark: string
  selectedMethod: PayMethod
}

interface CheckoutState {
  orderInfo: OrderInfo | null
  setOrderInfo: React.Dispatch<React.SetStateAction<OrderInfo | null>>
  selectedMethod: PayMethod
  setSelectedMethod: React.Dispatch<React.SetStateAction<PayMethod>>
  paying: boolean
  setPaying: SetBoolean
  loading: boolean
  setLoading: SetBoolean
  selectedAddress: MemberAddress | null
  setSelectedAddress: React.Dispatch<React.SetStateAction<MemberAddress | null>>
  couponModalVisible: boolean
  setCouponModalVisible: SetBoolean
  availableCoupons: AvailableCoupon[]
  setAvailableCoupons: React.Dispatch<React.SetStateAction<AvailableCoupon[]>>
  selectedCoupon: AvailableCoupon | null
  setSelectedCoupon: React.Dispatch<React.SetStateAction<AvailableCoupon | null>>
  loadingCoupons: boolean
  setLoadingCoupons: SetBoolean
  orderRemark: string
  setOrderRemark: React.Dispatch<React.SetStateAction<string>>
}

export interface CheckoutViewProps {
  colors: CheckoutColors
  isExistingOrder: boolean
  orderInfo: OrderInfo
  checkoutItems: CheckoutItemParam[]
  selectedAddress: MemberAddress | null
  selectedMethod: PayMethod
  paying: boolean
  couponModalVisible: boolean
  availableCoupons: AvailableCoupon[]
  loadingCoupons: boolean
  selectedCoupon: AvailableCoupon | null
  onSelectAddress: () => void
  onSelectMethod: (method: PayMethod) => void
  onOpenCouponSelector: () => void
  onSelectCoupon: (coupon: AvailableCoupon) => void
  onClearCoupon: () => void
  onCloseCouponModal: () => void
  onPay: () => void
}

function parseCheckoutItems(itemsParam: string | string[] | undefined): CheckoutItemParam[] {
  if (typeof itemsParam !== 'string' || itemsParam.length === 0) {
    return []
  }
  try {
    const parsed = JSON.parse(itemsParam)
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

function isSuccessCode(code?: string) {
  return code === '0000'
}

function mapItemsToOrderCreate(items: CheckoutItemParam[]): OrderItemCreate[] {
  return items.map((item) => ({
    productId: item.id,
    productName: item.productName,
    skuId: item.id,
    quantity: item.quantity,
    unitPrice: item.price,
    imageUrl: item.productPic,
  }))
}

function mapItemsForView(items: CheckoutItemParam[]): OrderInfo['items'] {
  return items.map((item) => ({
    name: item.productName,
    price: item.price,
    quantity: item.quantity,
  }))
}

interface CheckoutOrderDetail {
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

function parseOrderId(orderIdParam: string | string[] | undefined): number | null {
  const value = Array.isArray(orderIdParam) ? orderIdParam[0] : orderIdParam
  const orderId = Number(value)
  return Number.isInteger(orderId) && orderId > 0 ? orderId : null
}

async function createOrder(
  items: CheckoutItemParam[],
  addressId: number | undefined,
  userId: number,
  couponId?: number,
  remark?: string
): Promise<ApiResponseLong> {
  const orderCreateRequest: Parameters<typeof orderApi.create2>[0]['orderCreateRequest'] = {
    items: mapItemsToOrderCreate(items),
    memberReceiveAddressId: addressId,
    couponId,
    remark
  }
  return orderApi.create2({ xUserId: userId, orderCreateRequest })
}

async function getPaymentParams(orderId: number, method: PayMethod, userId: number): Promise<PaymentParams> {
  const request = {
    xUserId: userId,
    requestBody: { orderId }
  }
  const response = method === 'wechat'
    ? await payApi.getWechatParams(request)
    : method === 'alipay'
      ? await payApi.getAlipayParams(request)
      : await payApi.getStripeParams(request)
  if (!isSuccessCode(response.code) || !response.data) {
    throw new Error(response.message || 'Failed to get payment parameters')
  }
  return response.data
}

async function verifyPayment(orderId: number, transactionId: string, userId: number): Promise<ApiResponseMapStringObject> {
  return payApi.verifyPayment({
    xUserId: userId,
    requestBody: {
      orderId: String(orderId),
      transactionId
    }
  })
}

async function loadDefaultAddress(userId: number): Promise<MemberAddress | null> {
  try {
    const response = await addressApi.list3({ xUserId: userId })
    if (!Array.isArray(response.data)) return null
    return response.data.find((address: MemberAddress) => address.defaultStatus === true) ?? response.data[0] ?? null
  } catch {
    Alert.alert('Error', 'Failed to load the address.')
    return null
  }
}

async function loadAvailableCoupons(
  setLoadingCoupons: SetBoolean,
  setAvailableCoupons: React.Dispatch<React.SetStateAction<AvailableCoupon[]>>
): Promise<void> {
  setLoadingCoupons(true)
  try {
    const response = await couponApi.listCoupons({ useStatus: 0 })
    if (Array.isArray(response.data)) {
      setAvailableCoupons(response.data as AvailableCoupon[])
    }
  } catch {
    Alert.alert('Error', 'Failed to load coupons.')
  } finally {
    setLoadingCoupons(false)
  }
}

function buildOrderInfo(
  orderId: number,
  detail: CheckoutOrderDetail,
  fallbackItems: CheckoutItemParam[]
): OrderInfo {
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

async function loadOrderDetail(
  orderId: number,
  checkoutItems: CheckoutItemParam[],
  setOrderInfo: React.Dispatch<React.SetStateAction<OrderInfo | null>>,
  userId: number
): Promise<void> {
  const detailResponse = await orderApi.detail1({ xUserId: userId, id: orderId })
  if (!isSuccessCode(detailResponse.code) || !detailResponse.data) {
    throw new Error(detailResponse.message || 'Failed to load order details')
  }
  setOrderInfo(buildOrderInfo(orderId, detailResponse.data as CheckoutOrderDetail, checkoutItems))
}

async function loadOrderBase(checkoutItems: CheckoutItemParam[], selectedAddress: MemberAddress | null, userId: number): Promise<number> {
  const orderResponse = await createOrder(checkoutItems, selectedAddress?.id, userId)
  if (!isSuccessCode(orderResponse.code) || !orderResponse.data) {
    throw new Error(orderResponse.message || 'Failed to create order')
  }
  return orderResponse.data
}

async function loadOrder(
  checkoutItems: CheckoutItemParam[],
  selectedAddress: MemberAddress | null,
  setOrderInfo: React.Dispatch<React.SetStateAction<OrderInfo | null>>,
  setLoading: SetBoolean,
  userId: number
): Promise<void> {
  try {
    if (checkoutItems.length === 0) {
      throw new Error('No products selected')
    }
    const orderId = await loadOrderBase(checkoutItems, selectedAddress, userId)
    await loadOrderDetail(orderId, checkoutItems, setOrderInfo, userId)
  } catch {
    Alert.alert('Error', 'Failed to load order.')
    router.back()
  } finally {
    setLoading(false)
  }
}

async function loadExistingOrder(
  orderId: number,
  setOrderInfo: React.Dispatch<React.SetStateAction<OrderInfo | null>>,
  setLoading: SetBoolean,
  userId: number
): Promise<void> {
  try {
    await loadOrderDetail(orderId, [], setOrderInfo, userId)
  } catch {
    Alert.alert('Error', 'Failed to load order.')
    router.back()
  } finally {
    setLoading(false)
  }
}

function selectCoupon(
  coupon: AvailableCoupon,
  setSelectedCoupon: React.Dispatch<React.SetStateAction<AvailableCoupon | null>>,
  setCouponModalVisible: SetBoolean
): void {
  setSelectedCoupon(coupon)
  setCouponModalVisible(false)
}

function openCouponSelector(
  setLoadingCoupons: SetBoolean,
  setAvailableCoupons: React.Dispatch<React.SetStateAction<AvailableCoupon[]>>,
  setCouponModalVisible: SetBoolean
): void {
  void loadAvailableCoupons(setLoadingCoupons, setAvailableCoupons)
  setCouponModalVisible(true)
}

async function createOrderWithCoupon(
  context: PaymentContext,
  setOrderInfo: React.Dispatch<React.SetStateAction<OrderInfo | null>>,
  userId: number
): Promise<number> {
  const orderResponse = await createOrder(
    context.checkoutItems,
    context.selectedAddress?.id,
    userId,
    context.selectedCoupon?.id,
    context.orderRemark
  )
  if (!isSuccessCode(orderResponse.code) || !orderResponse.data) {
    throw new Error(orderResponse.message || 'Failed to create order')
  }
  await loadOrderDetail(orderResponse.data, context.checkoutItems, setOrderInfo, userId)
  return orderResponse.data
}

async function processPayment(method: PayMethod, params: PaymentParams): Promise<PayResult> {
  switch (method) {
    case 'wechat':
      if (!params) throw new Error('Failed to get WeChat payment parameters')
      return pay('wechat', params as WechatPayParams)
    case 'alipay':
      if (!params?.orderString) throw new Error('Failed to get Alipay payment parameters')
      return pay('alipay', params.orderString)
    case 'stripe':
      if (!params?.clientSecret) throw new Error('Failed to get card payment parameters')
      return pay('stripe', { clientSecret: params.clientSecret, returnURL: params.returnURL || 'app://payment' })
  }
}

async function verifySuccessfulPayment(orderId: number, result: PaySuccessResult, userId: number): Promise<void> {
  if (!result.transactionId) {
    throw new Error('Payment result is missing a transaction voucher')
  }
  const verification = await verifyPayment(orderId, result.transactionId, userId)
  const verificationData = verification.data as Record<string, unknown> | undefined
  if (!isSuccessCode(verification.code) || verificationData?.valid !== true) {
    throw new Error('Payment verification failed')
  }
}

async function processPaymentAndVerify(orderId: number, selectedMethod: PayMethod, userId: number): Promise<PayResult> {
  const params = await getPaymentParams(orderId, selectedMethod, userId)
  const result = await processPayment(selectedMethod, params)
  if (result.status === 'success') {
    await verifySuccessfulPayment(orderId, result, userId)
  }
  return result
}

async function handlePaymentWithOrder(
  orderInfo: OrderInfo,
  context: PaymentContext,
  setOrderInfo: React.Dispatch<React.SetStateAction<OrderInfo | null>>,
  userId: number
): Promise<{ orderId: number; result: PayResult }> {
  const orderId = context.selectedCoupon
    ? await createOrderWithCoupon(context, setOrderInfo, userId)
    : orderInfo.orderId
  const result = await processPaymentAndVerify(orderId, context.selectedMethod, userId)
  return { orderId, result }
}

async function markPurchased(productIds: number[], userId: number): Promise<void> {
  if (productIds.length === 0) return
  await recommendationHooks.markPurchasedByProducts(userId, productIds).catch(() => undefined)
}

function handlePayResult(result: PayResult, orderId: number, productIds: number[], userId: number): void {
  switch (result.status) {
    case 'success':
      void markPurchased(productIds, userId)
      Alert.alert('Payment successful', `Order: ${orderId}`, [
        { text: 'OK', onPress: () => router.replace('/(tabs)/cart') }
      ])
      break
    case 'cancel':
      Alert.alert('Payment cancelled', 'You cancelled the payment.')
      break
    case 'fail':
      Alert.alert('Payment failed', result.message || 'Please try again.')
      break
  }
}

async function handlePay(
  orderInfo: OrderInfo | null,
  paying: boolean,
  setPaying: SetBoolean,
  context: PaymentContext,
  setOrderInfo: React.Dispatch<React.SetStateAction<OrderInfo | null>>,
  userId: number
): Promise<void> {
  if (!orderInfo || paying) return
  setPaying(true)
  try {
    const outcome = await handlePaymentWithOrder(orderInfo, context, setOrderInfo, userId)
    handlePayResult(outcome.result, outcome.orderId, orderInfo.productIds, userId)
  } catch (error) {
    Alert.alert('Payment error', error instanceof Error ? error.message : 'Please try again later.')
  } finally {
    setPaying(false)
  }
}

function createCheckoutActions(state: CheckoutState, checkoutItems: CheckoutItemParam[], userId: number | null) {
  const context: PaymentContext = {
    checkoutItems,
    selectedAddress: state.selectedAddress,
    selectedCoupon: state.selectedCoupon,
    orderRemark: state.orderRemark,
    selectedMethod: state.selectedMethod
  }
  return {
    onSelectMethod: state.setSelectedMethod,
    onSelectCoupon: (coupon: AvailableCoupon) => selectCoupon(coupon, state.setSelectedCoupon, state.setCouponModalVisible),
    onClearCoupon: () => state.setSelectedCoupon(null),
    onOpenCouponSelector: () => openCouponSelector(state.setLoadingCoupons, state.setAvailableCoupons, state.setCouponModalVisible),
    onCloseCouponModal: () => state.setCouponModalVisible(false),
    onPay: () => {
      if (!userId) {
        Alert.alert('Error', 'Please sign in before paying.')
        return
      }
      return handlePay(state.orderInfo, state.paying, state.setPaying, context, state.setOrderInfo, userId)
    }
  }
}

function useCheckoutState(): CheckoutState {
  const [orderInfo, setOrderInfo] = useState<OrderInfo | null>(null)
  const [selectedMethod, setSelectedMethod] = useState<PayMethod>('wechat')
  const [paying, setPaying] = useState(false)
  const [loading, setLoading] = useState(true)
  const [selectedAddress, setSelectedAddress] = useState<MemberAddress | null>(null)
  const [couponModalVisible, setCouponModalVisible] = useState(false)
  const [availableCoupons, setAvailableCoupons] = useState<AvailableCoupon[]>([])
  const [selectedCoupon, setSelectedCoupon] = useState<AvailableCoupon | null>(null)
  const [loadingCoupons, setLoadingCoupons] = useState(false)
  const [orderRemark, setOrderRemark] = useState('')
  return {
    orderInfo, setOrderInfo, selectedMethod, setSelectedMethod, paying, setPaying,
    loading, setLoading, selectedAddress, setSelectedAddress, couponModalVisible,
    setCouponModalVisible, availableCoupons, setAvailableCoupons, selectedCoupon,
    setSelectedCoupon, loadingCoupons, setLoadingCoupons, orderRemark, setOrderRemark
  }
}

export function useCheckoutController() {
  const { items: itemsParam, orderId: orderIdParam } = useLocalSearchParams<{ items?: string; orderId?: string | string[] }>()
  const { userId, isLoading: authLoading } = useAuth()
  const colors = Colors[useColorScheme() ?? 'light']
  const checkoutItems = useMemo(() => parseCheckoutItems(itemsParam), [itemsParam])
  const existingOrderId = parseOrderId(orderIdParam)
  const state = useCheckoutState()
  const initialLoadCompleted = useRef(false)

  useEffect(() => {
    if (authLoading) return
    if (!userId) {
      state.setLoading(false)
      Alert.alert('Error', 'Please sign in before checkout.')
      router.back()
      return
    }
    if (existingOrderId) {
      void loadExistingOrder(existingOrderId, state.setOrderInfo, state.setLoading, userId)
      return
    }
    void (async () => {
      const address = await loadDefaultAddress(userId)
      state.setSelectedAddress(address)
      await loadOrder(checkoutItems, address, state.setOrderInfo, state.setLoading, userId)
      initialLoadCompleted.current = true
    })()
  }, [authLoading, userId, existingOrderId, checkoutItems, state.setLoading, state.setOrderInfo, state.setSelectedAddress])

  useFocusEffect(useCallback(() => {
    if (initialLoadCompleted.current && !authLoading && userId && !existingOrderId) {
      void loadDefaultAddress(userId).then(state.setSelectedAddress)
    }
  }, [authLoading, userId, existingOrderId, state.setSelectedAddress]))

  const actions = createCheckoutActions(state, checkoutItems, userId)
  return { colors, checkoutItems, state, actions, isExistingOrder: existingOrderId !== null }
}
