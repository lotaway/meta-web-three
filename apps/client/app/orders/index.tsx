import React, { useState, useCallback, useRef } from 'react'
import {
  View,
  Text,
  FlatList,
  TouchableOpacity,
  ActivityIndicator,
  Image,
  Alert,
} from 'react-native'
import { useRouter, useLocalSearchParams } from 'expo-router'
import { SafeAreaView } from 'react-native-safe-area-context'
import { useTranslation } from 'react-i18next'
import { useFocusEffect } from '@react-navigation/native'
import { Colors } from '@/constants/Colors'
import { styles } from './orders.styles'
import { useColorScheme } from '@/hooks/useColorScheme'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { apiClient } from '@/src/lib/api'
import { normalizeOrderList, type OrderDetailViewModel, type OrderItemViewModel } from '@/adapters/orderAdapter'
import { useAuth } from '@/contexts/AuthContext'
import { showCancelConfirm, showReceiveConfirm } from '@/features/order/orderActions'

type OrderStatus = 'all' | 'unpaid' | 'undelivered' | 'received' | 'completed' | 'refund'
type Translate = ReturnType<typeof useTranslation>['t']
type AppColors = typeof Colors.light
type AppRouter = ReturnType<typeof useRouter>
type UserId = NonNullable<ReturnType<typeof useAuth>['userId']>
type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>
type SetOrders = React.Dispatch<React.SetStateAction<OrderDetailViewModel[]>>
type PageNumRef = React.MutableRefObject<number>

const STATUS_TABS: OrderStatus[] = ['all', 'unpaid', 'undelivered', 'received', 'completed', 'refund']

const STATUS_MAP: Record<OrderStatus, number | undefined> = {
  all: undefined,
  unpaid: 0,
  undelivered: 1,
  received: 2,
  completed: 3,
  refund: 4,
}

const PAGE_SIZE = 10

function getStatusText(status: number, t: Translate): string {
  const statusTexts: Record<number, string> = {
    0: t('orders.status_unpaid'),
    1: t('orders.status_undelivered'),
    2: t('orders.status_received'),
    3: t('orders.status_completed'),
    4: t('orders.status_refund'),
  }
  return statusTexts[status] || ''
}

function getStatusColor(status: number, colors: AppColors): string {
  const statusColors: Record<number, string> = {
    0: '#FF6B35',
    1: '#4A90E2',
    2: '#5fcda2',
    3: '#8E8E93',
    4: '#FF3B30',
  }
  return statusColors[status] || colors.textSecondary
}

async function fetchOrderPage(
  userId: UserId,
  status: number | undefined,
  pageNum: number
): Promise<OrderDetailViewModel[] | undefined> {
  if (!userId) return undefined
  const response = await apiClient.get<unknown>('/mall-trade-service/order/list', {
    params: { status, pageNum, pageSize: PAGE_SIZE },
  })
  return normalizeOrderList(response)
}

function beginOrdersLoad(
  isRefresh: boolean,
  hasMore: boolean,
  setLoading: SetBoolean,
  setLoadingMore: SetBoolean,
  pageNumRef: PageNumRef,
  loadingRef: React.MutableRefObject<boolean>,
  loadingMoreRef: React.MutableRefObject<boolean>
): boolean {
  if (isRefresh) {
    loadingRef.current = true
    loadingMoreRef.current = false
    setLoading(true)
    setLoadingMore(false)
    pageNumRef.current = 1
    return true
  }
  if (!hasMore) return false
  loadingMoreRef.current = true
  setLoadingMore(true)
  return true
}

function applyLoadedOrders(
  newOrders: OrderDetailViewModel[],
  isRefresh: boolean,
  setOrders: SetOrders,
  setHasMore: SetBoolean,
  pageNumRef: PageNumRef
) {
  if (isRefresh) {
    setOrders(newOrders)
  } else {
    setOrders(prev => [...prev, ...newOrders])
  }
  setHasMore(newOrders.length >= PAGE_SIZE)
  pageNumRef.current += 1
}

interface OrdersLoadContext {
  userId: UserId | undefined
  status: number | undefined
  isRefresh: boolean
  hasMore: boolean
  loadingRef: React.MutableRefObject<boolean>
  loadingMoreRef: React.MutableRefObject<boolean>
  pageNumRef: PageNumRef
  isCurrent: () => boolean
  setOrders: SetOrders
  setHasMore: SetBoolean
  setLoading: SetBoolean
  setLoadingMore: SetBoolean
  t: Translate
}

async function runOrdersLoad(ctx: OrdersLoadContext): Promise<void> {
  if (!ctx.userId) {
    if (ctx.isCurrent()) ctx.setOrders([])
    ctx.loadingRef.current = false
    ctx.loadingMoreRef.current = false
    ctx.setLoading(false)
    ctx.setLoadingMore(false)
    return
  }
  if (!ctx.isRefresh && (ctx.loadingRef.current || ctx.loadingMoreRef.current)) return
  if (!beginOrdersLoad(ctx.isRefresh, ctx.hasMore, ctx.setLoading, ctx.setLoadingMore, ctx.pageNumRef, ctx.loadingRef, ctx.loadingMoreRef)) return
  try {
    const newOrders = await fetchOrderPage(ctx.userId, ctx.status, ctx.pageNumRef.current)
    if (ctx.isCurrent() && newOrders) applyLoadedOrders(newOrders, ctx.isRefresh, ctx.setOrders, ctx.setHasMore, ctx.pageNumRef)
  } catch (error: unknown) {
    if (!ctx.isCurrent()) return
    console.error('Failed to load orders:', error)
    Alert.alert(ctx.t('common.error'), ctx.t('orders.load_failed'))
  } finally {
    if (ctx.isCurrent()) {
      ctx.loadingRef.current = false
      ctx.loadingMoreRef.current = false
      ctx.setLoading(false)
      ctx.setLoadingMore(false)
    }
  }
}

function useListState(initialStatus: OrderStatus) {
  const [activeTab, setActiveTab] = useState<OrderStatus>(initialStatus)
  const [orders, setOrders] = useState<OrderDetailViewModel[]>([])
  const [loading, setLoading] = useState(true)
  const [loadingMore, setLoadingMore] = useState(false)
  const [hasMore, setHasMore] = useState(true)
  const pageNumRef = useRef(1)
  const requestIdRef = useRef(0)
  const loadingRef = useRef(false)
  const loadingMoreRef = useRef(false)
  const activeUserIdRef = useRef<number | null | undefined>(undefined)
  return { activeTab, setActiveTab, orders, setOrders, loading, setLoading, loadingMore, setLoadingMore, hasMore, setHasMore, pageNumRef, requestIdRef, loadingRef, loadingMoreRef, activeUserIdRef }
}

type ListState = ReturnType<typeof useListState>

function buildLoadContext(userId: number | null, status: number | undefined, isRefresh: boolean, state: ListState, t: Translate, isCurrent: () => boolean): OrdersLoadContext {
  return {
    userId: userId ?? undefined, status, isRefresh,
    hasMore: state.hasMore, loadingRef: state.loadingRef, loadingMoreRef: state.loadingMoreRef,
    pageNumRef: state.pageNumRef, isCurrent, setOrders: state.setOrders, setHasMore: state.setHasMore,
    setLoading: state.setLoading, setLoadingMore: state.setLoadingMore, t,
  }
}

function createListActions(router: AppRouter, setActiveTab: (tab: OrderStatus) => void, loadOrders: (isRefresh?: boolean) => void, t: Translate) {
  return {
    onSelectTab: setActiveTab,
    onOrderPress: (orderId: number) => router.push({ pathname: '/orders/[id]', params: { id: orderId } }),
    onLoadMore: () => loadOrders(false),
    onGoShopping: () => router.replace('/(tabs)'),
    onCancel: (orderId: number) => showCancelConfirm(orderId, () => { void loadOrders(true) }, t),
    onPay: (orderId: number) => router.push({ pathname: '/checkout', params: { orderId } }),
    onConfirmReceive: (orderId: number) => showReceiveConfirm(orderId, () => { void loadOrders(true) }, t),
    onRefund: (orderId: number) => router.push({ pathname: '/orders/[id]/refund', params: { id: orderId } }),
  }
}

type ListActions = ReturnType<typeof createListActions>

function useOrdersController() {
  const { t } = useTranslation()
  const router = useRouter()
  const colorScheme = useColorScheme() ?? 'light'
  const colors = Colors[colorScheme]
  const { userId } = useAuth()
  const params = useLocalSearchParams()
  const state = useListState((params.status as OrderStatus) || 'all')
  const stateRef = useRef(state)
  stateRef.current = state
  const loadOrders = useCallback((isRefresh = false) => {
    const currentState = stateRef.current
    if (currentState.activeUserIdRef.current !== userId) {
      currentState.activeUserIdRef.current = userId
      currentState.setOrders([])
      currentState.setHasMore(true)
      currentState.pageNumRef.current = 1
    }
    if (!isRefresh && (currentState.loadingRef.current || currentState.loadingMoreRef.current || !currentState.hasMore)) return
    const requestId = ++currentState.requestIdRef.current
    void runOrdersLoad(buildLoadContext(
      userId,
      STATUS_MAP[currentState.activeTab],
      isRefresh,
      currentState,
      t,
      () => requestId === currentState.requestIdRef.current
    ))
  }, [userId, t])
  useFocusEffect(useCallback(() => {
    void loadOrders(true)
    return () => {
      state.requestIdRef.current += 1
      state.loadingRef.current = false
      state.loadingMoreRef.current = false
      state.setLoading(false)
      state.setLoadingMore(false)
    }
  }, [loadOrders, state.activeTab, state.requestIdRef, state.loadingRef, state.loadingMoreRef, state.setLoading, state.setLoadingMore]))
  return { t, colors, router, ...state, ...createListActions(router, state.setActiveTab, loadOrders, t) }
}

interface OrdersViewProps extends ListActions {
  colors: AppColors
  t: Translate
  router: AppRouter
  activeTab: OrderStatus
  orders: OrderDetailViewModel[]
  loading: boolean
  loadingMore: boolean
  hasMore: boolean
}

function OrdersHeader({ colors, t, router }: Pick<OrdersViewProps, 'colors' | 't' | 'router'>) {
  return (
    <View style={[styles.header, { backgroundColor: colors.background, borderBottomColor: colors.border }]}>
      <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('common.back')} style={styles.backBtn} onPress={() => router.back()}>
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{t('orders.title')}</Text>
      <View style={styles.headerRight} />
    </View>
  )
}

interface OrderTabProps {
  tab: OrderStatus
  activeTab: OrderStatus
  colors: AppColors
  t: Translate
  onSelectTab: (tab: OrderStatus) => void
}

function OrderTab({ tab, activeTab, colors, t, onSelectTab }: OrderTabProps) {
  return (
    <TouchableOpacity
      accessibilityRole="tab"
      accessibilityLabel={t(`orders.tab_${tab}`)}
      accessibilityState={{ selected: activeTab === tab }}
      style={[styles.tab, activeTab === tab && styles.tabActive]}
      onPress={() => onSelectTab(tab)}
    >
      <Text style={[styles.tabText, { color: activeTab === tab ? colors.primary : colors.textSecondary }]}>
        {t(`orders.tab_${tab}`)}
      </Text>
      {activeTab === tab && <View style={[styles.tabIndicator, { backgroundColor: colors.primary }]} />}
    </TouchableOpacity>
  )
}

function OrderTabBar({ activeTab, colors, t, onSelectTab }: Pick<OrdersViewProps, 'activeTab' | 'colors' | 't' | 'onSelectTab'>) {
  return (
    <View style={[styles.tabBar, { backgroundColor: colors.background, borderBottomColor: colors.border }]}>
      {STATUS_TABS.map(tab => (
        <OrderTab key={tab} tab={tab} activeTab={activeTab} colors={colors} t={t} onSelectTab={onSelectTab} />
      ))}
    </View>
  )
}

function LoadingState({ colors, t }: { colors: AppColors; t: Translate }) {
  return (
    <View style={styles.loadingContainer}>
      <ActivityIndicator accessibilityLabel={t('common.loading')} size="large" color={colors.primary} />
    </View>
  )
}

function EmptyState({ colors, t, onGoShopping }: Pick<OrdersViewProps, 'colors' | 't' | 'onGoShopping'>) {
  return (
    <View style={styles.emptyContainer}>
      <IconSymbol name="list.bullet.rectangle" size={60} color={colors.textSecondary} />
      <Text style={[styles.emptyText, { color: colors.textSecondary }]}>{t('orders.no_orders')}</Text>
      <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('orders.go_shopping')} style={[styles.goShoppingBtn, { backgroundColor: colors.primary }]} onPress={onGoShopping}>
        <Text style={styles.goShoppingBtnText}>{t('orders.go_shopping')}</Text>
      </TouchableOpacity>
    </View>
  )
}

function BorderActionButton({ label, colors, onPress, accessibilityLabel }: {
  label: string
  colors: AppColors
  onPress: () => void
  accessibilityLabel: string
}) {
  return (
    <TouchableOpacity
      accessibilityRole="button"
      accessibilityLabel={accessibilityLabel}
      style={[styles.actionBtn, { borderColor: colors.border }]}
      onPress={event => {
        event.stopPropagation()
        onPress()
      }}
    >
      <Text style={[styles.actionBtnText, { color: colors.text }]}>{label}</Text>
    </TouchableOpacity>
  )
}

function PayActionButton({ label, colors, onPress }: { label: string; colors: AppColors; onPress: () => void }) {
  return (
    <TouchableOpacity
      accessibilityRole="button"
      accessibilityLabel={label}
      style={[styles.actionBtn, styles.payBtn, { backgroundColor: colors.primary }]}
      onPress={event => {
        event.stopPropagation()
        onPress()
      }}
    >
      <Text style={styles.payBtnText}>{label}</Text>
    </TouchableOpacity>
  )
}

function ConfirmActionButton({ label, colors, onPress }: { label: string; colors: AppColors; onPress: () => void }) {
  return (
    <TouchableOpacity
      accessibilityRole="button"
      accessibilityLabel={label}
      style={[styles.actionBtn, styles.confirmBtn, { backgroundColor: colors.primary }]}
      onPress={event => {
        event.stopPropagation()
        onPress()
      }}
    >
      <Text style={styles.confirmBtnText}>{label}</Text>
    </TouchableOpacity>
  )
}

function OrderFooterActions({ item, colors, t, onCancel, onPay, onConfirmReceive, onRefund }: Pick<OrdersViewProps, 'colors' | 't' | 'onCancel' | 'onPay' | 'onConfirmReceive' | 'onRefund'> & { item: OrderDetailViewModel }) {
  return (
    <View style={styles.orderActions}>
      {item.status === 0 && (
        <>
          <BorderActionButton label={t('orders.cancel')} accessibilityLabel={t('orders.cancel')} colors={colors} onPress={() => onCancel(item.id)} />
          <PayActionButton label={t('orders.pay')} colors={colors} onPress={() => onPay(item.id)} />
        </>
      )}
      {item.status === 2 && (
        <ConfirmActionButton label={t('orders.confirm_receive')} colors={colors} onPress={() => onConfirmReceive(item.id)} />
      )}
      {(item.status === 1 || item.status === 2) && (
        <BorderActionButton label={t('orders.refund')} accessibilityLabel={t('orders.refund')} colors={colors} onPress={() => onRefund(item.id)} />
      )}
    </View>
  )
}

function OrderCardFooter({ item, colors, t, onCancel, onPay, onConfirmReceive, onRefund }: Pick<OrdersViewProps, 'colors' | 't' | 'onCancel' | 'onPay' | 'onConfirmReceive' | 'onRefund'> & { item: OrderDetailViewModel }) {
  return (
    <View style={[styles.orderFooter, { borderTopColor: colors.border }]}>
      <Text style={[styles.totalText, { color: colors.text }]}>
        {t('orders.total')}: <Text style={[styles.totalPrice, { color: colors.primary }]}>¥{item.payAmount || item.totalAmount}</Text>
      </Text>
      <OrderFooterActions item={item} colors={colors} t={t} onCancel={onCancel} onPay={onPay} onConfirmReceive={onConfirmReceive} onRefund={onRefund} />
    </View>
  )
}

function OrderProductRow({ product, colors }: { product: OrderItemViewModel; colors: AppColors }) {
  return (
    <View style={styles.orderItemRow}>
      <Image accessible accessibilityLabel={product.productName} source={{ uri: product.productPic || '' }} style={styles.productImage} />
      <View style={styles.productInfo}>
        <Text numberOfLines={2} style={[styles.productName, { color: colors.text }]}>
          {product.productName}
        </Text>
        <View style={styles.productFooter}>
          <Text style={[styles.productPrice, { color: colors.primary }]}>¥{product.productPrice}</Text>
          <Text style={[styles.productQty, { color: colors.textSecondary }]}>x{product.productQuantity}</Text>
        </View>
      </View>
    </View>
  )
}

function OrderProductList({ item, colors, t }: { item: OrderDetailViewModel; colors: AppColors; t: Translate }) {
  return (
    <View style={styles.orderContent}>
      {item.orderItems.slice(0, 3).map((product, index) => (
        <OrderProductRow key={index} product={product} colors={colors} />
      ))}
      {item.orderItems.length > 3 && (
        <Text style={[styles.moreText, { color: colors.textSecondary }]}>
          {t('orders.more_items', { count: item.orderItems.length - 3 })}
        </Text>
      )}
    </View>
  )
}

function OrderCardHeader({ item, colors, t }: { item: OrderDetailViewModel; colors: AppColors; t: Translate }) {
  return (
    <View style={styles.orderHeader}>
      <Text style={[styles.orderNo, { color: colors.text }]}>
        {t('orders.order_no')}: {item.orderSn || item.id}
      </Text>
      <Text style={[styles.statusText, { color: getStatusColor(item.status, colors) }]}>
        {getStatusText(item.status, t)}
      </Text>
    </View>
  )
}

function OrderCard({ item, colors, t, onPress, onCancel, onPay, onConfirmReceive, onRefund }: Pick<OrdersViewProps, 'colors' | 't' | 'onCancel' | 'onPay' | 'onConfirmReceive' | 'onRefund'> & { item: OrderDetailViewModel; onPress: () => void }) {
  return (
    <View style={[styles.orderCard, { backgroundColor: colors.card, borderColor: colors.border }]}>
      <TouchableOpacity
        accessibilityRole="button"
        accessibilityLabel={t('orders.open_order', { orderNo: item.orderSn || item.id })}
        onPress={onPress}
      >
        <OrderCardHeader item={item} colors={colors} t={t} />
        <OrderProductList item={item} colors={colors} t={t} />
      </TouchableOpacity>
      <OrderCardFooter item={item} colors={colors} t={t} onCancel={onCancel} onPay={onPay} onConfirmReceive={onConfirmReceive} onRefund={onRefund} />
    </View>
  )
}

function ListFooterMessage({ colors, t }: { colors: AppColors; t: Translate }) {
  return (
    <View style={styles.footer}>
      <Text style={{ color: colors.textSecondary }}>{t('common.no_more_data')}</Text>
    </View>
  )
}

function ListFooter({ loadingMore, hasMore, ordersLength, colors, t }: {
  loadingMore: boolean
  hasMore: boolean
  ordersLength: number
  colors: AppColors
  t: Translate
}) {
  if (loadingMore) {
    return (
      <View style={styles.footer}>
        <ActivityIndicator accessibilityLabel={t('common.loading')} size="small" color={colors.primary} />
      </View>
    )
  }
  if (!hasMore && ordersLength > 0) return <ListFooterMessage colors={colors} t={t} />
  return null
}

function OrderList(props: OrdersViewProps) {
  const { orders, colors, t, onOrderPress, onLoadMore } = props
  return (
    <FlatList
      data={orders}
      keyExtractor={(item) => String(item.id)}
      renderItem={({ item }) => (
        <OrderCard item={item} colors={colors} t={t} onPress={() => onOrderPress(item.id)} onCancel={props.onCancel} onPay={props.onPay} onConfirmReceive={props.onConfirmReceive} onRefund={props.onRefund} />
      )}
      contentContainerStyle={styles.listContent}
      onEndReached={onLoadMore}
      onEndReachedThreshold={0.5}
      ListFooterComponent={<ListFooter {...props} ordersLength={orders.length} />}
    />
  )
}

function OrdersView(props: OrdersViewProps) {
  const { colors, orders, loading } = props
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <OrdersHeader {...props} />
      <OrderTabBar {...props} />
      {loading ? (
        <LoadingState colors={colors} t={props.t} />
      ) : orders.length === 0 ? (
        <EmptyState {...props} />
      ) : (
        <OrderList {...props} />
      )}
    </SafeAreaView>
  )
}

export default function OrdersScreen() {
  const controller = useOrdersController()
  return <OrdersView {...controller} />
}

