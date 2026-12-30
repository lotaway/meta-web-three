import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react'
import { Alert } from 'react-native'
import { router, useLocalSearchParams, useFocusEffect } from 'expo-router'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { pay, type PayResult, type PaySuccessResult } from '@/lib/payment'
import { orderApi, payApi, addressApi, couponApi } from '@/api/generated'
import type { ApiResponseLong, ApiResponseMapStringObject, ApiResponseMapStringString, MemberAddress } from '@/src/generated/api/models'
import { parseCheckoutItems, parseOrderId, isSuccessCode, mapItemsToOrderCreate, buildOrderInfo, type OrderInfo, type CheckoutItemParam, type AvailableCoupon, type CheckoutOrderDetail } from './checkout.helpers'
import { recommendationHooks } from '@/lib/api/graphql-hooks'
import { useAuth } from '@/contexts/AuthContext'
import { useTranslation } from 'react-i18next'
import type { WechatPayParams } from 'wechat-pay-module'

type PayMethod = 'wechat' | 'alipay' | 'stripe'
export type CheckoutColors = typeof Colors.light
type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>
type Translate = ReturnType<typeof useTranslation>['t']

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
    throw new Error(response.message || '')
  }
  return response.data
}

async function verifyPayment(
  orderId: number,
  transactionId: string,
  userId: number,
  paymentMethod: PaySuccessResult['type']
): Promise<ApiResponseMapStringObject> {
  return payApi.verifyPayment({
    xUserId: userId,
    requestBody: {
      orderId: String(orderId),
      transactionId,
      paymentMethod
    }
  })
}

async function loadDefaultAddress(userId: number, t: Translate): Promise<MemberAddress | null> {
  try {
    const response = await addressApi.list3({ xUserId: userId })
    if (!Array.isArray(response.data)) throw new TypeError('Invalid checkout address response')
    return response.data.find((address: MemberAddress) => address.defaultStatus === true) ?? response.data[0] ?? null
  } catch (error: unknown) {
    console.error('Failed to load checkout address:', error)
    Alert.alert(t('common.error'), t('orders.address_load_failed'))
    return null
  }
}

async function loadAvailableCoupons(
  setLoadingCoupons: SetBoolean,
  setAvailableCoupons: React.Dispatch<React.SetStateAction<AvailableCoupon[]>>,
  t: Translate
): Promise<void> {
  setLoadingCoupons(true)
  try {
    const response = await couponApi.listCoupons({ useStatus: 0 })
    if (!Array.isArray(response.data)) throw new TypeError('Invalid checkout coupon response')
    setAvailableCoupons(response.data as AvailableCoupon[])
  } catch (error: unknown) {
    console.error('Failed to load checkout coupons:', error)
    Alert.alert(t('common.error'), t('orders.coupons_load_failed'))
  } finally {
    setLoadingCoupons(false)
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

function requireCheckoutItems(items: CheckoutItemParam[]) {
  if (items.length === 0) throw new Error('No products selected')
}

function reportOrderLoadFailure(error: unknown, t: Translate) {
  console.error('Failed to load checkout order:', error)
  Alert.alert(t('common.error'), t('orders.load_failed'))
  router.back()
}

async function loadOrder(
  checkoutItems: CheckoutItemParam[],
  selectedAddress: MemberAddress | null,
  setOrderInfo: React.Dispatch<React.SetStateAction<OrderInfo | null>>,
  setLoading: SetBoolean,
  userId: number,
  t: Translate
): Promise<void> {
  try {
    requireCheckoutItems(checkoutItems)
    const orderId = await loadOrderBase(checkoutItems, selectedAddress, userId)
    await loadOrderDetail(orderId, checkoutItems, setOrderInfo, userId)
  } catch (error: unknown) {
    reportOrderLoadFailure(error, t)
  } finally {
    setLoading(false)
  }
}

async function loadExistingOrder(
  orderId: number,
  setOrderInfo: React.Dispatch<React.SetStateAction<OrderInfo | null>>,
  setLoading: SetBoolean,
  userId: number,
  t: Translate
): Promise<void> {
  try {
    await loadOrderDetail(orderId, [], setOrderInfo, userId)
  } catch (error: unknown) {
    console.error('Failed to load checkout order:', error)
    Alert.alert(t('common.error'), t('orders.load_failed'))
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
  setCouponModalVisible: SetBoolean,
  t: Translate
): void {
  void loadAvailableCoupons(setLoadingCoupons, setAvailableCoupons, t)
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
  const transactionId = result.type === 'wechat' ? '' : result.transactionId
  if (!transactionId && result.type !== 'wechat') {
    throw new Error('Payment result is missing a transaction voucher')
  }
  const verification = await verifyPayment(orderId, transactionId ?? '', userId, result.type)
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
  await recommendationHooks.markPurchasedByProducts(userId, productIds).catch(error => {
    console.error('Failed to record purchased recommendations:', error)
  })
}

function handleSuccessfulPayment(orderId: number, productIds: number[], userId: number, t: Translate) {
  void markPurchased(productIds, userId)
  Alert.alert(t('common.success'), t('orders.payment_success_message', { orderId }), [
    { text: t('common.ok'), onPress: () => router.replace('/(tabs)/cart') }
  ])
}

function handlePendingPayment(orderId: number, t: Translate) {
  Alert.alert(t('orders.payment_pending'), t('orders.payment_pending_message', { orderId }), [
    { text: t('common.ok'), onPress: () => router.replace('/orders') }
  ])
}

function handlePayResult(result: PayResult, orderId: number, productIds: number[], userId: number, t: Translate): void {
  if (result.status === 'success') return handleSuccessfulPayment(orderId, productIds, userId, t)
  if (result.status === 'cancel') return void Alert.alert(t('orders.payment_cancelled'), t('orders.payment_cancelled_message'))
  if (result.status === 'pending') return handlePendingPayment(orderId, t)
  Alert.alert(t('orders.payment_failed'), t('orders.payment_retry'))
}

function reportPaymentFailure(error: unknown, t: Translate) {
  console.error('Failed to process checkout payment:', error)
  Alert.alert(t('common.error'), t('orders.payment_error'))
}

async function handlePay(
  orderInfo: OrderInfo | null,
  paying: boolean,
  setPaying: SetBoolean,
  context: PaymentContext,
  setOrderInfo: React.Dispatch<React.SetStateAction<OrderInfo | null>>,
  userId: number,
  t: Translate
): Promise<void> {
  if (!orderInfo || paying) return
  setPaying(true)
  try {
    const outcome = await handlePaymentWithOrder(orderInfo, context, setOrderInfo, userId)
    handlePayResult(outcome.result, outcome.orderId, orderInfo.productIds, userId, t)
  } catch (error: unknown) {
    reportPaymentFailure(error, t)
  } finally {
    setPaying(false)
  }
}

function createPaymentContext(state: CheckoutState, checkoutItems: CheckoutItemParam[]): PaymentContext {
  return {
    checkoutItems,
    selectedAddress: state.selectedAddress,
    selectedCoupon: state.selectedCoupon,
    orderRemark: state.orderRemark,
    selectedMethod: state.selectedMethod
  }
}

function createPayAction(state: CheckoutState, context: PaymentContext, userId: number | null, t: Translate) {
  return () => {
    if (!userId) return Alert.alert(t('common.error'), t('orders.sign_in_to_pay'))
    return handlePay(state.orderInfo, state.paying, state.setPaying, context, state.setOrderInfo, userId, t)
  }
}

function createCheckoutActions(state: CheckoutState, checkoutItems: CheckoutItemParam[], userId: number | null, t: Translate) {
  const context = createPaymentContext(state, checkoutItems)
  return {
    onSelectMethod: state.setSelectedMethod,
    onSelectCoupon: (coupon: AvailableCoupon) => selectCoupon(coupon, state.setSelectedCoupon, state.setCouponModalVisible),
    onClearCoupon: () => state.setSelectedCoupon(null),
    onOpenCouponSelector: () => openCouponSelector(state.setLoadingCoupons, state.setAvailableCoupons, state.setCouponModalVisible, t),
    onCloseCouponModal: () => state.setCouponModalVisible(false),
    onPay: createPayAction(state, context, userId, t)
  }
}

function useCheckoutState(): CheckoutState {
  const [orderInfo, setOrderInfo] = useState<OrderInfo | null>(null)
  const [selectedMethod, setSelectedMethod] = useState<PayMethod>('alipay')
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

async function loadNewCheckout(checkoutItems: CheckoutItemParam[], state: CheckoutState, userId: number, t: Translate, initialLoadCompleted: React.MutableRefObject<boolean>) {
  const address = await loadDefaultAddress(userId, t)
  state.setSelectedAddress(address)
  await loadOrder(checkoutItems, address, state.setOrderInfo, state.setLoading, userId, t)
  initialLoadCompleted.current = true
}

function useCheckoutInitialLoad(authLoading: boolean, userId: number | null, existingOrderId: number | null, checkoutItems: CheckoutItemParam[], state: CheckoutState, initialLoadCompleted: React.MutableRefObject<boolean>, t: Translate) {
  useEffect(() => {
    if (authLoading) return
    if (!userId) {
      state.setLoading(false)
      Alert.alert(t('common.error'), t('orders.sign_in_to_checkout'))
      router.back()
      return
    }
    if (existingOrderId) {
      void loadExistingOrder(existingOrderId, state.setOrderInfo, state.setLoading, userId, t)
      return
    }
    void loadNewCheckout(checkoutItems, state, userId, t, initialLoadCompleted)
  }, [authLoading, userId, existingOrderId, checkoutItems, state.setLoading, state.setOrderInfo, state.setSelectedAddress, t])
}

function useCheckoutFocusRefresh(authLoading: boolean, userId: number | null, existingOrderId: number | null, initialLoadCompleted: React.MutableRefObject<boolean>, setSelectedAddress: CheckoutState['setSelectedAddress'], t: Translate) {
  useFocusEffect(useCallback(() => {
    if (!initialLoadCompleted.current || authLoading || !userId || existingOrderId) return
    void loadDefaultAddress(userId, t).then(setSelectedAddress)
  }, [authLoading, userId, existingOrderId, setSelectedAddress, t]))
}

export function useCheckoutController() {
  const { items: itemsParam, orderId: orderIdParam } = useLocalSearchParams<{ items?: string; orderId?: string | string[] }>()
  const { userId, isLoading: authLoading } = useAuth()
  const { t } = useTranslation()
  const colors = Colors[useColorScheme() ?? 'light']
  const checkoutItems = useMemo(() => parseCheckoutItems(itemsParam), [itemsParam])
  const existingOrderId = parseOrderId(orderIdParam)
  const state = useCheckoutState()
  const initialLoadCompleted = useRef(false)
  useCheckoutInitialLoad(authLoading, userId, existingOrderId, checkoutItems, state, initialLoadCompleted, t)
  useCheckoutFocusRefresh(authLoading, userId, existingOrderId, initialLoadCompleted, state.setSelectedAddress, t)
  const actions = createCheckoutActions(state, checkoutItems, userId, t)
  return { colors, checkoutItems, state, actions, isExistingOrder: existingOrderId !== null }
}
