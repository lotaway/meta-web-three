import { useCallback, useState } from 'react'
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

  const loadNotifications = useCallback(async () => {
    if (!userId) {
      setNotifications([])
      setLoading(false)
      return
    }

    setLoading(true)

    try {
      const response = await notificationApi.listNotifications({
        xUserId: userId,
        type: selectedType ?? undefined
      })
      setNotifications(Array.isArray(response.data) ? response.data as NotificationItem[] : [])
    } catch {
      Alert.alert(t('common.error'), t('notifications.load_failed'))
    } finally {
      setLoading(false)
    }
  }, [selectedType, t, userId])

  const loadUnreadCount = useCallback(async () => {
    if (!userId) {
      setUnreadCount(0)
      return
    }

    try {
      const response = await notificationApi.getUnreadCount({ xUserId: userId })
      if (response.data != null) setUnreadCount(response.data as number)
    } catch {
      Alert.alert(t('common.error'), t('notifications.unread_count_failed'))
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
    }, [authLoading, loadNotifications, loadUnreadCount, userId])
  )

  const markNotificationRead = useCallback(async (notificationId: number) => {
    if (!userId) return

    try {
      await notificationApi.markAsRead({ xUserId: userId, notificationId })
      setNotifications(previous => previous.map(item => (
        item.id === notificationId ? { ...item, readStatus: 1 } : item
      )))
      setUnreadCount(previous => Math.max(0, previous - 1))
    } catch {
      Alert.alert(t('common.error'), t('notifications.mark_read_failed'))
    }
  }, [t, userId])

  const markAllNotificationsRead = useCallback(async () => {
    if (!userId) return

    try {
      await notificationApi.markAllAsRead({ xUserId: userId })
      setNotifications(previous => previous.map(item => ({ ...item, readStatus: 1 })))
      setUnreadCount(0)
      Alert.alert(t('common.tip'), t('notifications.mark_all_success'))
    } catch {
      Alert.alert(t('common.error'), t('notifications.mark_all_failed'))
    }
  }, [t, userId])

  const deleteNotification = useCallback(async (notificationId: number) => {
    if (!userId) return

    const notification = notifications.find(item => item.id === notificationId)

    try {
      await notificationApi.deleteNotification({ xUserId: userId, notificationId })
      setNotifications(previous => previous.filter(item => item.id !== notificationId))
      if (notification?.readStatus === 0) {
        setUnreadCount(previous => Math.max(0, previous - 1))
      }
    } catch {
      Alert.alert(t('common.error'), t('notifications.delete_failed'))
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
