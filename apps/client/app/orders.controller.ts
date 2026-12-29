import React, { useCallback, useRef, useState } from 'react'
import { Alert } from 'react-native'
import { useRouter, useLocalSearchParams } from 'expo-router'
import { useFocusEffect } from '@react-navigation/native'
import { useTranslation } from 'react-i18next'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { useAuth } from '@/contexts/AuthContext'
import type { OrderDetailViewModel } from '@/adapters/orderAdapter'
import { fetchOrderPage, PAGE_SIZE, STATUS_MAP, type OrderStatus } from './orders.helpers'
import { showCancelConfirm, showReceiveConfirm } from '@/features/order/orderActions'

type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>
type SetOrders = React.Dispatch<React.SetStateAction<OrderDetailViewModel[]>>
type PageNumRef = React.MutableRefObject<number>
type Translate = ReturnType<typeof useTranslation>['t']
type AppRouter = ReturnType<typeof useRouter>
type UserId = number | null

interface OrdersLoadContext {
  userId: UserId
  status: number | undefined
  isRefresh: boolean
  hasMoreRef: React.MutableRefObject<boolean>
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
  const hasMoreRef = useRef(true)
  const activeUserIdRef = useRef<UserId | undefined>(undefined)
  return { activeTab, setActiveTab, orders, setOrders, loading, setLoading, loadingMore, setLoadingMore, hasMore, setHasMore, pageNumRef, requestIdRef, loadingRef, loadingMoreRef, hasMoreRef, activeUserIdRef }
}

type ListState = ReturnType<typeof useListState>

function resetOrdersForUser(state: ListState, userId: UserId) {
  if (state.activeUserIdRef.current === userId) return
  state.activeUserIdRef.current = userId
  state.setOrders([])
  state.hasMoreRef.current = true
  state.setHasMore(true)
  state.pageNumRef.current = 1
}

function clearOrdersLoad(ctx: OrdersLoadContext) {
  ctx.loadingRef.current = false
  ctx.loadingMoreRef.current = false
  ctx.setLoading(false)
  ctx.setLoadingMore(false)
}

function beginRefreshOrdersLoad(ctx: OrdersLoadContext) {
  ctx.loadingRef.current = true
  ctx.loadingMoreRef.current = false
  ctx.setLoading(true)
  ctx.setLoadingMore(false)
  ctx.pageNumRef.current = 1
  return true
}

function beginNextOrdersLoad(ctx: OrdersLoadContext) {
  if (!ctx.hasMoreRef.current) return false
  ctx.loadingMoreRef.current = true
  ctx.setLoadingMore(true)
  return true
}

function beginOrdersLoad(ctx: OrdersLoadContext) {
  return ctx.isRefresh ? beginRefreshOrdersLoad(ctx) : beginNextOrdersLoad(ctx)
}

function applyLoadedOrders(
  newOrders: OrderDetailViewModel[],
  isRefresh: boolean,
  setOrders: SetOrders,
  setHasMore: SetBoolean,
  pageNumRef: PageNumRef,
  hasMoreRef: React.MutableRefObject<boolean>
) {
  setOrders(previous => isRefresh ? newOrders : [...previous, ...newOrders])
  hasMoreRef.current = newOrders.length >= PAGE_SIZE
  setHasMore(hasMoreRef.current)
  pageNumRef.current += 1
}

function reportOrdersLoadFailure(error: unknown, t: Translate) {
  console.error('Failed to load orders:', error)
  Alert.alert(t('common.error'), t('orders.load_failed'))
}

async function runOrdersLoad(ctx: OrdersLoadContext): Promise<void> {
  if (!ctx.userId) {
    if (ctx.isCurrent()) ctx.setOrders([])
    clearOrdersLoad(ctx)
    return
  }
  if (!ctx.isRefresh && (ctx.loadingRef.current || ctx.loadingMoreRef.current)) return
  if (!beginOrdersLoad(ctx)) return
  try {
    const newOrders = await fetchOrderPage(ctx.userId, ctx.status, ctx.pageNumRef.current)
    if (ctx.isCurrent() && newOrders) applyLoadedOrders(newOrders, ctx.isRefresh, ctx.setOrders, ctx.setHasMore, ctx.pageNumRef, ctx.hasMoreRef)
  } catch (error: unknown) {
    if (ctx.isCurrent()) reportOrdersLoadFailure(error, ctx.t)
  } finally {
    if (ctx.isCurrent()) clearOrdersLoad(ctx)
  }
}

function buildLoadContext(
  userId: UserId,
  status: number | undefined,
  isRefresh: boolean,
  state: ListState,
  t: Translate,
  isCurrent: () => boolean
): OrdersLoadContext {
  return {
    userId, status, isRefresh,
    hasMoreRef: state.hasMoreRef, loadingRef: state.loadingRef, loadingMoreRef: state.loadingMoreRef,
    pageNumRef: state.pageNumRef, isCurrent, setOrders: state.setOrders, setHasMore: state.setHasMore,
    setLoading: state.setLoading, setLoadingMore: state.setLoadingMore, t
  }
}

function createOrdersLoadCallback(userId: UserId, stateRef: React.MutableRefObject<ListState>, t: Translate) {
  return useCallback((isRefresh = false) => {
    const state = stateRef.current
    resetOrdersForUser(state, userId)
    if (!isRefresh && (state.loadingRef.current || state.loadingMoreRef.current || !state.hasMoreRef.current)) return
    const requestId = ++state.requestIdRef.current
    void runOrdersLoad(buildLoadContext(userId, STATUS_MAP[state.activeTab], isRefresh, state, t, () => requestId === state.requestIdRef.current))
  }, [userId, t])
}

function invalidateOrdersLoad(state: ListState) {
  state.requestIdRef.current += 1
  clearOrdersLoad({
    userId: null,
    status: undefined,
    isRefresh: false,
    hasMoreRef: state.hasMoreRef,
    loadingRef: state.loadingRef,
    loadingMoreRef: state.loadingMoreRef,
    pageNumRef: state.pageNumRef,
    isCurrent: () => true,
    setOrders: state.setOrders,
    setHasMore: state.setHasMore,
    setLoading: state.setLoading,
    setLoadingMore: state.setLoadingMore,
    t: key => key
  })
}

function useOrdersFocusRefresh(loadOrders: (isRefresh?: boolean) => void, state: ListState) {
  useFocusEffect(useCallback(() => {
    void loadOrders(true)
    return () => invalidateOrdersLoad(state)
  }, [loadOrders, state.activeTab, state.requestIdRef, state.loadingRef, state.loadingMoreRef, state.setLoading, state.setLoadingMore]))
}

function createListActions(
  router: AppRouter,
  setActiveTab: (tab: OrderStatus) => void,
  loadOrders: (isRefresh?: boolean) => void,
  t: Translate
) {
  return {
    onSelectTab: setActiveTab,
    onOrderPress: (orderId: number) => router.push({ pathname: '/orders/[id]', params: { id: orderId } }),
    onLoadMore: () => loadOrders(false),
    onGoShopping: () => router.replace('/(tabs)'),
    onCancel: (orderId: number) => showCancelConfirm(orderId, () => { void loadOrders(true) }, t),
    onPay: (orderId: number) => router.push({ pathname: '/checkout', params: { orderId } }),
    onConfirmReceive: (orderId: number) => showReceiveConfirm(orderId, () => { void loadOrders(true) }, t),
    onRefund: (orderId: number) => router.push({ pathname: '/orders/[id]/refund', params: { id: orderId } })
  }
}

export function useOrdersController() {
  const { t } = useTranslation()
  const router = useRouter()
  const colors = Colors[useColorScheme() ?? 'light']
  const { userId } = useAuth()
  const params = useLocalSearchParams<{ status?: string | string[] }>()
  const rawStatus = Array.isArray(params.status) ? params.status[0] : params.status
  const state = useListState((rawStatus as OrderStatus) || 'all')
  const stateRef = useRef(state)
  stateRef.current = state
  const loadOrders = createOrdersLoadCallback(userId, stateRef, t)
  useOrdersFocusRefresh(loadOrders, state)
  return { t, colors, router, ...state, ...createListActions(router, state.setActiveTab, loadOrders, t) }
}

export type OrdersController = ReturnType<typeof useOrdersController>
