import { useCallback, useRef, useState, type Dispatch, type MutableRefObject, type SetStateAction } from 'react'
import { Alert } from 'react-native'
import { useFocusEffect, useRouter } from 'expo-router'
import { useTranslation } from 'react-i18next'
import { notificationApi } from '@/api/generated'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { useAuth } from '@/contexts/AuthContext'

export interface NotificationItem {
  id: number
  userId: number
  title: string
  content: string
  icon: string
  imageUrl: string
  type: string
  relatedId: string
  readStatus: number
  createTime: string
}

type Translate = ReturnType<typeof useTranslation>['t']
type UserId = number | null
type NotificationErrorKey = 'notifications.load_failed' | 'notifications.unread_count_failed' | 'notifications.mark_read_failed' | 'notifications.mark_all_failed' | 'notifications.delete_failed'

interface NotificationState {
  notifications: NotificationItem[]
  setNotifications: Dispatch<SetStateAction<NotificationItem[]>>
  loading: boolean
  setLoading: Dispatch<SetStateAction<boolean>>
  selectedType: string | null
  setSelectedType: Dispatch<SetStateAction<string | null>>
  unreadCount: number
  setUnreadCount: Dispatch<SetStateAction<number>>
  currentUserId: MutableRefObject<UserId>
  notificationRequestId: MutableRefObject<number>
  unreadRequestId: React.MutableRefObject<number>
}

async function fetchNotificationItems(userId: number, selectedType: string | null): Promise<NotificationItem[]> {
  const response = await notificationApi.listNotifications({ xUserId: userId, type: selectedType ?? undefined })
  if (!Array.isArray(response.data)) throw new TypeError('Invalid notification list response')
  return response.data as NotificationItem[]
}

async function fetchUnreadNotificationCount(userId: number): Promise<number> {
  const response = await notificationApi.getUnreadCount({ xUserId: userId })
  if (typeof response.data !== 'number' || !Number.isSafeInteger(response.data) || response.data < 0) {
    throw new TypeError('Invalid unread notification count response')
  }
  return response.data
}

function isCurrentNotificationRequest(requestId: number, currentRequestId: number, currentUserId: UserId, requestUserId: UserId) {
  return requestId === currentRequestId && currentUserId === requestUserId
}

function reportNotificationFailure(error: unknown, t: Translate, messageKey: NotificationErrorKey) {
  console.error('Notification operation failed:', error)
  Alert.alert(t('common.error'), t(messageKey))
}

interface NotificationLoadContext {
  userId: UserId
  selectedType: string | null
  setNotifications: NotificationState['setNotifications']
  setLoading: NotificationState['setLoading']
  t: Translate
  isCurrent: () => boolean
}

async function runNotificationLoad(context: NotificationLoadContext) {
  if (!context.userId) {
    context.setNotifications([])
    context.setLoading(false)
    return
  }
  context.setLoading(true)
  try {
    const items = await fetchNotificationItems(context.userId, context.selectedType)
    if (context.isCurrent()) context.setNotifications(items)
  } catch (error: unknown) {
    if (!context.isCurrent()) return
    context.setNotifications([])
    reportNotificationFailure(error, context.t, 'notifications.load_failed')
  } finally {
    if (context.isCurrent()) context.setLoading(false)
  }
}

function useNotificationState(userId: UserId): NotificationState {
  const [notifications, setNotifications] = useState<NotificationItem[]>([])
  const [loading, setLoading] = useState(true)
  const [selectedType, setSelectedType] = useState<string | null>(null)
  const [unreadCount, setUnreadCount] = useState(0)
  const currentUserId = useRef(userId)
  currentUserId.current = userId
  const notificationRequestId = useRef(0)
  const unreadRequestId = useRef(0)
  return {
    notifications, setNotifications, loading, setLoading, selectedType, setSelectedType,
    unreadCount, setUnreadCount, currentUserId, notificationRequestId, unreadRequestId
  }
}

function useNotificationListLoader(userId: UserId, state: NotificationState, t: Translate) {
  return useCallback(() => {
    const requestId = ++state.notificationRequestId.current
    const requestUserId = userId
    void runNotificationLoad({
      userId: requestUserId,
      selectedType: state.selectedType,
      setNotifications: state.setNotifications,
      setLoading: state.setLoading,
      t,
      isCurrent: () => isCurrentNotificationRequest(
        requestId, state.notificationRequestId.current, state.currentUserId.current, requestUserId
      )
    })
  }, [state.selectedType, state.setNotifications, state.setLoading, state.notificationRequestId, state.currentUserId, t, userId])
}

function useUnreadCountLoader(userId: UserId, state: NotificationState, t: Translate) {
  return useCallback(async () => {
    const requestId = ++state.unreadRequestId.current
    const requestUserId = userId
    state.setUnreadCount(0)
    if (!requestUserId) return
    try {
      const count = await fetchUnreadNotificationCount(requestUserId)
      if (isCurrentNotificationRequest(requestId, state.unreadRequestId.current, state.currentUserId.current, requestUserId)) state.setUnreadCount(count)
    } catch (error: unknown) {
      if (isCurrentNotificationRequest(requestId, state.unreadRequestId.current, state.currentUserId.current, requestUserId)) {
        reportNotificationFailure(error, t, 'notifications.unread_count_failed')
      }
    }
  }, [state.unreadRequestId, state.setUnreadCount, state.currentUserId, t, userId])
}

function resetNotificationState(state: NotificationState) {
  state.setNotifications([])
  state.setUnreadCount(0)
  state.setLoading(false)
}

function createNotificationFocusEffect(
  authLoading: boolean,
  userId: UserId,
  state: NotificationState,
  loadNotifications: () => void,
  loadUnreadCount: () => void
) {
  if (authLoading) return
  if (!userId) {
    resetNotificationState(state)
    return
  }
  loadNotifications()
  void loadUnreadCount()
  return () => {
    state.notificationRequestId.current += 1
    state.unreadRequestId.current += 1
  }
}

function useNotificationFocusRefresh(
  authLoading: boolean,
  userId: UserId,
  state: NotificationState,
  loadNotifications: () => void,
  loadUnreadCount: () => void
) {
  useFocusEffect(useCallback(
    () => createNotificationFocusEffect(authLoading, userId, state, loadNotifications, loadUnreadCount),
    [authLoading, loadNotifications, loadUnreadCount, state.setNotifications, state.setUnreadCount, state.setLoading, state.notificationRequestId, state.unreadRequestId, userId]
  ))
}

function useMarkNotificationRead(userId: UserId, state: NotificationState, t: Translate) {
  return useCallback(async (notificationId: number) => {
    if (!userId) return
    try {
      await notificationApi.markAsRead({ xUserId: userId, notificationId })
      if (state.currentUserId.current !== userId) return
      state.setNotifications(previous => previous.map(item => item.id === notificationId ? { ...item, readStatus: 1 } : item))
      state.setUnreadCount(previous => Math.max(0, previous - 1))
    } catch (error: unknown) {
      if (state.currentUserId.current === userId) reportNotificationFailure(error, t, 'notifications.mark_read_failed')
    }
  }, [state.currentUserId, state.setNotifications, state.setUnreadCount, t, userId])
}

function useMarkAllNotificationsRead(userId: UserId, state: NotificationState, t: Translate) {
  return useCallback(async () => {
    if (!userId) return
    try {
      await notificationApi.markAllAsRead({ xUserId: userId })
      if (state.currentUserId.current !== userId) return
      state.setNotifications(previous => previous.map(item => ({ ...item, readStatus: 1 })))
      state.setUnreadCount(0)
      Alert.alert(t('common.tip'), t('notifications.mark_all_success'))
    } catch (error: unknown) {
      if (state.currentUserId.current === userId) reportNotificationFailure(error, t, 'notifications.mark_all_failed')
    }
  }, [state.currentUserId, state.setNotifications, state.setUnreadCount, t, userId])
}

function useDeleteNotification(userId: UserId, state: NotificationState, t: Translate) {
  return useCallback(async (notificationId: number) => {
    if (!userId) return
    const notification = state.notifications.find(item => item.id === notificationId)
    try {
      await notificationApi.deleteNotification({ xUserId: userId, notificationId })
      if (state.currentUserId.current !== userId) return
      state.setNotifications(previous => previous.filter(item => item.id !== notificationId))
      if (notification?.readStatus === 0) state.setUnreadCount(previous => Math.max(0, previous - 1))
    } catch (error: unknown) {
      if (state.currentUserId.current === userId) reportNotificationFailure(error, t, 'notifications.delete_failed')
    }
  }, [state.notifications, state.currentUserId, state.setNotifications, state.setUnreadCount, t, userId])
}

function useConfirmNotificationDelete(deleteNotification: (notificationId: number) => void, t: Translate) {
  return useCallback((notificationId: number) => {
    Alert.alert(t('notifications.delete_confirm_title'), t('notifications.delete_confirm_message'), [
      { text: t('common.cancel'), style: 'cancel' },
      { text: t('notifications.delete'), style: 'destructive', onPress: () => void deleteNotification(notificationId) }
    ])
  }, [deleteNotification, t])
}

function useNotificationNavigation(router: ReturnType<typeof useRouter>, markNotificationRead: (notificationId: number) => void) {
  return useCallback((item: NotificationItem) => {
    if (item.readStatus === 0) void markNotificationRead(item.id)
    if (item.type === 'ORDER' && item.relatedId) router.push({ pathname: '/orders/[id]', params: { id: item.relatedId } })
    else if (item.type === 'PROMOTION' && item.relatedId) router.push({ pathname: '/product/[id]', params: { id: item.relatedId } })
  }, [markNotificationRead, router])
}

function useNotificationActions(userId: UserId, state: NotificationState, t: Translate, router: ReturnType<typeof useRouter>) {
  const markNotificationRead = useMarkNotificationRead(userId, state, t)
  const markAllNotificationsRead = useMarkAllNotificationsRead(userId, state, t)
  const deleteNotification = useDeleteNotification(userId, state, t)
  const confirmDelete = useConfirmNotificationDelete(deleteNotification, t)
  const onPress = useNotificationNavigation(router, markNotificationRead)
  return { onMarkAllRead: markAllNotificationsRead, onPress, onLongPress: confirmDelete }
}

export const useNotificationsController = () => {
  const { t, i18n } = useTranslation()
  const { userId, isLoading: authLoading } = useAuth()
  const colors = Colors[useColorScheme() ?? 'light']
  const router = useRouter()
  const state = useNotificationState(userId)
  const loadNotifications = useNotificationListLoader(userId, state, t)
  const loadUnreadCount = useUnreadCountLoader(userId, state, t)
  useNotificationFocusRefresh(authLoading, userId, state, loadNotifications, loadUnreadCount)
  const actions = useNotificationActions(userId, state, t, router)
  return {
    colors, notifications: state.notifications, loading: state.loading,
    selectedType: state.selectedType, unreadCount: state.unreadCount,
    locale: i18n.language, t, onBack: () => router.back(),
    onSelectType: state.setSelectedType, ...actions
  }
}
