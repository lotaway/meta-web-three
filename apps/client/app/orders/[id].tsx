import React, { useState, useEffect, useRef } from 'react'
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  TouchableOpacity,
  ActivityIndicator,
  Alert,
  Linking,
} from 'react-native'
import { useRouter, useLocalSearchParams } from 'expo-router'
import { SafeAreaView } from 'react-native-safe-area-context'
import { useTranslation } from 'react-i18next'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { apiClient } from '@/src/lib/api'
import { normalizeOrderDetail, unwrapApiData, type OrderDetailViewModel, type OrderItemViewModel } from '@/adapters/orderAdapter'
import { useAuth } from '@/contexts/AuthContext'
import { showCancelConfirm, showReceiveConfirm } from '@/features/order/orderActions'
import { OrderInfo } from '@/components/order/OrderInfo'
import { ProductList } from '@/components/order/ProductList'
import { AddressInfo } from '@/components/order/AddressInfo'
import { PaymentInfo } from '@/components/order/PaymentInfo'
import { ActionButtons } from '@/components/order/ActionButtons'

type Translate = ReturnType<typeof useTranslation>['t']
type AppColors = typeof Colors.light
type AppRouter = ReturnType<typeof useRouter>

function getStatusText(status: number, t: Translate): string {
  const statusTexts: Record<number, string> = {
    0: t('orders.status_unpaid'),
    1: t('orders.status_undelivered'),
    2: t('orders.status_received'),
    3: t('orders.status_completed'),
    4: t('orders.status_cancelled'),
    5: t('orders.status_refund'),
  }
  return statusTexts[status] || t('orders.status_unknown')
}

function getStatusColor(status: number, colors: AppColors): string {
  const statusColors: Record<number, string> = {
    0: '#FF6B35',
    1: '#4A90E2',
    2: '#5fcda2',
    3: '#8E8E93',
    4: '#8E8E93',
    5: '#FF3B30',
  }
  return statusColors[status] || colors.textSecondary
}

async function loadOrderDetail(
  orderId: number,
  setOrder: React.Dispatch<React.SetStateAction<OrderDetailViewModel | null>>,
  setLoading: React.Dispatch<React.SetStateAction<boolean>>,
  t: Translate,
  isCurrent: () => boolean
): Promise<void> {
  setLoading(true)
  try {
    const response = await apiClient.get<unknown>(`/mall-trade-service/order/${orderId}`)
    if (isCurrent()) setOrder(normalizeOrderDetail(response))
  } catch (error: unknown) {
    if (isCurrent()) {
      console.error('Failed to load order:', error)
      Alert.alert(t('common.error'), t('orders.load_failed'))
    }
  } finally {
    if (isCurrent()) setLoading(false)
  }
}

function parseOrderId(value: string | string[] | undefined): number {
  const raw = Array.isArray(value) ? value[0] : value
  const parsed = Number(raw)
  return Number.isSafeInteger(parsed) && parsed > 0 ? parsed : 0
}

async function contactDelivery(order: OrderDetailViewModel | null, t: Translate): Promise<void> {
  const phone = order?.deliveryCompanyPhone
  if (!phone) return
  try {
    await Linking.openURL(`tel:${phone}`)
  } catch (error: unknown) {
    console.error('Failed to contact delivery:', error)
    Alert.alert(t('common.error'), t('orders.contact_delivery_failed'))
  }
}

async function createOrderConversation(orderId: number, router: AppRouter, t: Translate): Promise<void> {
  try {
    const response = await apiClient.post<unknown>('/cs/conversation/create', { channel: 'ORDER', orderId })
    const data = unwrapApiData(response)
    if (typeof data === 'object' && data !== null && 'sessionId' in data && typeof data.sessionId === 'string' && data.sessionId.length > 0) {
      router.push(`/cs/${data.sessionId}`)
    }
  } catch (error: unknown) {
    console.error('Failed to create order conversation:', error)
    Alert.alert(t('common.error'), t('orders.create_conversation_failed'))
  }
}

function navigateToReview(orderId: number, router: AppRouter, item: OrderItemViewModel) {
  router.push({
    pathname: '/orders/[id]/review',
    params: {
      id: orderId,
      productId: item.productId,
      productName: item.productName,
      productPic: item.productPic,
    },
  })
}

function createDetailActions(router: AppRouter, t: Translate, orderId: number, order: OrderDetailViewModel | null, reload: () => void) {
  return {
    onBack: () => router.back(),
    onPay: () => router.push({ pathname: '/checkout', params: { orderId } }),
    onViewLogistics: () => router.push({ pathname: '/orders/[id]/logistics', params: { id: orderId } }),
    onRefund: () => router.push({ pathname: '/orders/[id]/refund', params: { id: orderId } }),
    onReview: (item: OrderItemViewModel) => navigateToReview(orderId, router, item),
    onCancel: () => showCancelConfirm(orderId, reload, t),
    onConfirmReceive: () => showReceiveConfirm(orderId, reload, t),
    onContactDelivery: () => contactDelivery(order, t),
    onReviewItem: () => {
      const item = order?.orderItems[0]
      if (item) navigateToReview(orderId, router, item)
    },
    onContactService: () => createOrderConversation(orderId, router, t),
  }
}

type DetailActions = ReturnType<typeof createDetailActions>

function useDetailState() {
  const [order, setOrder] = useState<OrderDetailViewModel | null>(null)
  const [loading, setLoading] = useState(true)
  return { order, setOrder, loading, setLoading }
}

type DetailState = ReturnType<typeof useDetailState>

function createOrderLoader(
  orderId: number,
  state: DetailState,
  t: Translate,
  requestId: React.MutableRefObject<number>
) {
  return () => {
    const currentRequestId = ++requestId.current
    return loadOrderDetail(orderId, state.setOrder, state.setLoading, t, () => currentRequestId === requestId.current)
  }
}

function useOrderLoadEffect(
  userId: ReturnType<typeof useAuth>['userId'],
  orderId: number,
  state: DetailState,
  loadOrder: () => Promise<void>,
  requestId: React.MutableRefObject<number>
) {
  useEffect(() => {
    if (userId && orderId > 0) loadOrder()
    else {
      state.setOrder(null)
      state.setLoading(false)
    }
    return () => {
      requestId.current += 1
    }
  }, [orderId, userId])
}

function useOrderDetailController() {
  const { t } = useTranslation()
  const router = useRouter()
  const colors = Colors[useColorScheme() ?? 'light']
  const { userId } = useAuth()
  const params = useLocalSearchParams()
  const orderId = parseOrderId(params.id)
  const state = useDetailState()
  const requestId = useRef(0)
  const loadOrder = createOrderLoader(orderId, state, t, requestId)
  useOrderLoadEffect(userId, orderId, state, loadOrder, requestId)
  const actions = createDetailActions(router, t, orderId, state.order, loadOrder)
  return { t, colors, ...state, ...actions }
}

interface DetailHeaderProps {
  title: string
  t: Translate
  colors: AppColors
  onBack: () => void
  colored?: boolean
  showRight?: boolean
}

function DetailHeader({ title, colors, onBack, colored, showRight, t }: DetailHeaderProps) {
  const headerStyle = colored
    ? [styles.header, { backgroundColor: colors.background, borderBottomColor: colors.border }]
    : styles.header
  return (
    <View style={headerStyle}>
      <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('common.back')} style={styles.backBtn} onPress={onBack}>
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{title}</Text>
      {showRight && <View style={styles.headerRight} />}
    </View>
  )
}

function LoadingView({ colors }: { colors: AppColors }) {
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color={colors.primary} />
      </View>
    </SafeAreaView>
  )
}

function NotFoundView({ colors, t, onBack }: { colors: AppColors; t: Translate; onBack: () => void }) {
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <DetailHeader title={t('orders.detail_title')} colors={colors} onBack={onBack} t={t} />
      <View style={styles.emptyContainer}>
        <Text style={[styles.emptyText, { color: colors.textSecondary }]}>{t('orders.not_found')}</Text>
      </View>
    </SafeAreaView>
  )
}

interface StatusSectionProps {
  status: number
  deliveryCompanyName?: string
  colors: AppColors
  t: Translate
  onViewLogistics: () => void
}

function LogisticsButton({ deliveryCompanyName, t, onPress }: {
  deliveryCompanyName: string
  t: Translate
  onPress: () => void
}) {
  return (
    <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('orders.view_logistics')} style={styles.logisticsBtn} onPress={onPress}>
      <Text style={styles.logisticsBtnText}>
        {t('orders.view_logistics')} ({deliveryCompanyName})
      </Text>
      <IconSymbol name="chevron.right" size={16} color="#fff" />
    </TouchableOpacity>
  )
}

function StatusSection({ status, deliveryCompanyName, colors, t, onViewLogistics }: StatusSectionProps) {
  const statusColor = getStatusColor(status, colors)
  return (
    <View style={[styles.statusSection, { backgroundColor: colors.card }]}>
      <IconSymbol
        name={status === 0 ? 'creditcard' : status === 3 ? 'checkmark.seal.fill' : 'shippingbox'}
        size={40}
        color={statusColor}
      />
      <Text style={[styles.statusText, { color: statusColor }]}>
        {getStatusText(status, t)}
      </Text>
      {status === 2 && !!deliveryCompanyName && (
        <LogisticsButton deliveryCompanyName={deliveryCompanyName} t={t} onPress={onViewLogistics} />
      )}
    </View>
  )
}

function ReceiverAddress({ order }: { order: OrderDetailViewModel }) {
  if (!order.receiverName) return null
  return (
    <AddressInfo
      receiverName={order.receiverName}
      receiverPhone={order.receiverPhone ?? ''}
      receiverProvince={order.receiverProvince ?? ''}
      receiverCity={order.receiverCity ?? ''}
      receiverRegion={order.receiverRegion ?? ''}
      receiverDetailAddress={order.receiverDetailAddress ?? ''}
    />
  )
}

interface OrderDetailViewProps extends DetailActions {
  colors: AppColors
  t: Translate
  order: OrderDetailViewModel
}

function OrderPayment({ order }: { order: OrderDetailViewModel }) {
  return (
    <PaymentInfo
      totalAmount={order.totalAmount}
      freightAmount={order.freightAmount}
      couponAmount={order.couponAmount}
      integrationAmount={order.integrationAmount ?? 0}
      payAmount={order.payAmount}
    />
  )
}

function OrderSections(props: OrderDetailViewProps) {
  const { order, colors, t, onViewLogistics, onReview } = props
  return (
    <ScrollView style={styles.content}>
      <StatusSection status={order.status} deliveryCompanyName={order.deliveryCompanyName} colors={colors} t={t} onViewLogistics={onViewLogistics} />
      <ReceiverAddress order={order} />
      <ProductList orderItems={order.orderItems} status={order.status} onReview={onReview} />
      <OrderInfo order={order} />
      <OrderPayment order={order} />
      <View style={styles.bottomSpacer} />
    </ScrollView>
  )
}

function DetailActionBar(props: OrderDetailViewProps) {
  const { order, colors } = props
  if (order.status === 4) return null
  return (
    <ActionButtons
      status={order.status}
      orderId={order.id}
      onPay={props.onPay}
      onCancel={props.onCancel}
      onConfirmReceive={props.onConfirmReceive}
      onRefund={props.onRefund}
      onContactDelivery={props.onContactDelivery}
      onReview={props.onReviewItem}
      onContactService={props.onContactService}
    />
  )
}

function OrderDetailView(props: OrderDetailViewProps) {
  const { colors, t, onBack } = props
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <DetailHeader title={t('orders.detail_title')} colors={colors} onBack={onBack} t={t} colored showRight />
      <OrderSections {...props} />
      <DetailActionBar {...props} />
    </SafeAreaView>
  )
}

export default function OrderDetailScreen() {
  const controller = useOrderDetailController()
  if (controller.loading) {
    return <LoadingView colors={controller.colors} />
  }
  if (!controller.order) {
    return <NotFoundView colors={controller.colors} t={controller.t} onBack={controller.onBack} />
  }
  return <OrderDetailView {...controller} order={controller.order} />
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 12,
    paddingVertical: 12,
    borderBottomWidth: 1,
  },
  backBtn: { padding: 8 },
  headerTitle: {
    flex: 1,
    fontSize: 18,
    fontWeight: '600',
    textAlign: 'center',
    marginRight: 40,
  },
  headerRight: { width: 40 },
  loadingContainer: { flex: 1, justifyContent: 'center', alignItems: 'center' },
  emptyContainer: { flex: 1, justifyContent: 'center', alignItems: 'center' },
  emptyText: { fontSize: 14 },
  content: { flex: 1 },
  statusSection: {
    alignItems: 'center',
    paddingVertical: 30,
    marginBottom: 10,
  },
  statusText: {
    fontSize: 20,
    fontWeight: 'bold',
    marginTop: 12,
  },
  logisticsBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    marginTop: 16,
    backgroundColor: '#5fcda2',
    paddingHorizontal: 20,
    paddingVertical: 8,
    borderRadius: 20,
    gap: 8,
  },
  logisticsBtnText: { color: '#fff', fontSize: 14 },
  bottomSpacer: { height: 80 },
})
