import { useCallback, useRef, useState, type Dispatch, type SetStateAction } from 'react'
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

async function fetchNotificationItems(userId: number, selectedType: string | null): Promise<NotificationItem[]> {
  const response = await notificationApi.listNotifications({ xUserId: userId, type: selectedType ?? undefined })
  if (!Array.isArray(response.data)) throw new TypeError('Invalid notification list response')
  return response.data as NotificationItem[]
}

function isCurrentNotificationRequest(requestId: number, currentRequestId: number, currentUserId: number | null, requestUserId: number) {
  return requestId === currentRequestId && currentUserId === requestUserId
}

function reportNotificationLoadFailure(error: unknown, t: ReturnType<typeof useTranslation>['t']) {
  console.error('Failed to load notifications:', error)
  Alert.alert(t('common.error'), t('notifications.load_failed'))
}

async function fetchUnreadNotificationCount(userId: number): Promise<number> {
  const response = await notificationApi.getUnreadCount({ xUserId: userId })
  if (typeof response.data !== 'number' || !Number.isSafeInteger(response.data) || response.data < 0) {
    throw new TypeError('Invalid unread notification count response')
  }
  return response.data
}

function reportUnreadCountFailure(error: unknown, t: ReturnType<typeof useTranslation>['t']) {
  console.error('Failed to load unread notification count:', error)
  Alert.alert(t('common.error'), t('notifications.unread_count_failed'))
}

interface NotificationLoadContext {
  userId: number | null
  selectedType: string | null
  setNotifications: Dispatch<SetStateAction<NotificationItem[]>>
  setLoading: Dispatch<SetStateAction<boolean>>
  t: ReturnType<typeof useTranslation>['t']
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
    reportNotificationLoadFailure(error, context.t)
  } finally {
    if (context.isCurrent()) context.setLoading(false)
  }
}

export const useNotificationsController = () => {
  const { t, i18n } = useTranslation()
  const { userId, isLoading: authLoading } = useAuth()
  const colorScheme = useColorScheme() ?? 'light'
  const colors = Colors[colorScheme]
  const router = useRouter()
  const [notifications, setNotifications] = useState<NotificationItem[]>([])
  const [loading, setLoading] = useState(true)
  const [selectedType, setSelectedType] = useState<string | null>(null)
  const [unreadCount, setUnreadCount] = useState(0)
  const currentUserId = useRef(userId)
  currentUserId.current = userId
  const notificationRequestId = useRef(0)
  const unreadRequestId = useRef(0)

  const loadNotifications = useCallback(() => {
    const requestId = ++notificationRequestId.current
    const requestUserId = userId
    void runNotificationLoad({
      userId: requestUserId,
      selectedType,
      setNotifications,
      setLoading,
      t,
      isCurrent: () => isCurrentNotificationRequest(requestId, notificationRequestId.current, currentUserId.current, requestUserId)
    })
  }, [selectedType, t, userId])

  const loadUnreadCount = useCallback(async () => {
    const requestId = ++unreadRequestId.current
    const requestUserId = userId
    setUnreadCount(0)
    if (!requestUserId) return
    try {
      const count = await fetchUnreadNotificationCount(requestUserId)
      if (isCurrentNotificationRequest(requestId, unreadRequestId.current, currentUserId.current, requestUserId)) setUnreadCount(count)
    } catch (error: unknown) {
      if (isCurrentNotificationRequest(requestId, unreadRequestId.current, currentUserId.current, requestUserId)) reportUnreadCountFailure(error, t)
    }
  }, [t, userId])

  useFocusEffect(
    useCallback(() => {
      if (authLoading) return

      if (!userId) {
        setNotifications([])
        setUnreadCount(0)
        setLoading(false)
        return
      }

      void loadNotifications()
      void loadUnreadCount()
      return () => {
        notificationRequestId.current += 1
        unreadRequestId.current += 1
      }
    }, [authLoading, loadNotifications, loadUnreadCount, userId])
  )

  const markNotificationRead = useCallback(async (notificationId: number) => {
    const requestUserId = userId
    if (!requestUserId) return

    try {
      await notificationApi.markAsRead({ xUserId: requestUserId, notificationId })
      if (currentUserId.current !== requestUserId) return
      setNotifications(previous => previous.map(item => (
        item.id === notificationId ? { ...item, readStatus: 1 } : item
      )))
      setUnreadCount(previous => Math.max(0, previous - 1))
    } catch (error: unknown) {
      if (currentUserId.current === requestUserId) {
        console.error('Failed to mark notification as read:', error)
        Alert.alert(t('common.error'), t('notifications.mark_read_failed'))
      }
    }
  }, [t, userId])

  const markAllNotificationsRead = useCallback(async () => {
    const requestUserId = userId
    if (!requestUserId) return

    try {
      await notificationApi.markAllAsRead({ xUserId: requestUserId })
      if (currentUserId.current !== requestUserId) return
      setNotifications(previous => previous.map(item => ({ ...item, readStatus: 1 })))
      setUnreadCount(0)
      Alert.alert(t('common.tip'), t('notifications.mark_all_success'))
    } catch (error: unknown) {
      if (currentUserId.current === requestUserId) {
        console.error('Failed to mark all notifications as read:', error)
        Alert.alert(t('common.error'), t('notifications.mark_all_failed'))
      }
    }
  }, [t, userId])

  const deleteNotification = useCallback(async (notificationId: number) => {
    const requestUserId = userId
    if (!requestUserId) return

    const notification = notifications.find(item => item.id === notificationId)

    try {
      await notificationApi.deleteNotification({ xUserId: requestUserId, notificationId })
      if (currentUserId.current !== requestUserId) return
      setNotifications(previous => previous.filter(item => item.id !== notificationId))
      if (notification?.readStatus === 0) {
        setUnreadCount(previous => Math.max(0, previous - 1))
      }
    } catch (error: unknown) {
      if (currentUserId.current === requestUserId) {
        console.error('Failed to delete notification:', error)
        Alert.alert(t('common.error'), t('notifications.delete_failed'))
      }
    }
  }, [notifications, t, userId])

  const confirmDelete = useCallback((notificationId: number) => {
    Alert.alert(t('notifications.delete_confirm_title'), t('notifications.delete_confirm_message'), [
      { text: t('common.cancel'), style: 'cancel' },
      {
        text: t('notifications.delete'),
        style: 'destructive',
        onPress: () => void deleteNotification(notificationId)
      }
    ])
  }, [deleteNotification, t])

  const onPress = useCallback((item: NotificationItem) => {
    if (item.readStatus === 0) void markNotificationRead(item.id)

    if (item.type === 'ORDER' && item.relatedId) {
      router.push({ pathname: '/orders/[id]', params: { id: item.relatedId } })
    } else if (item.type === 'PROMOTION' && item.relatedId) {
      router.push({ pathname: '/product/[id]', params: { id: item.relatedId } })
    }
  }, [markNotificationRead, router])

  return {
    colors,
    notifications,
    loading,
    selectedType,
    unreadCount,
    locale: i18n.language,
    t,
    onBack: () => router.back(),
    onMarkAllRead: markAllNotificationsRead,
    onSelectType: setSelectedType,
    onPress,
    onLongPress: confirmDelete
  }
}
