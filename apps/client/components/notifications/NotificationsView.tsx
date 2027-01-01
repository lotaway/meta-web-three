import React from 'react'
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  TouchableOpacity,
  FlatList,
  ActivityIndicator,
  Image
} from 'react-native'
import { SafeAreaView } from 'react-native-safe-area-context'
import { IconSymbol, type IconSymbolName } from '@/components/ui/IconSymbol'
import type { NotificationItem, useNotificationsController } from '@/hooks/useNotificationsController'

type NotificationsViewProps = ReturnType<typeof useNotificationsController>
type AppColors = NotificationsViewProps['colors']

function formatNotificationTime(timeStr: string, t: NotificationsViewProps['t'], locale: string) {
  const date = new Date(timeStr)
  const diff = Date.now() - date.getTime()
  const minutes = Math.floor(diff / 60000)
  const hours = Math.floor(diff / 3600000)
  const days = Math.floor(diff / 86400000)

  if (minutes < 1) return t('notifications.just_now')
  if (minutes < 60) return t('notifications.minutes_ago', { count: minutes })
  if (hours < 24) return t('notifications.hours_ago', { count: hours })
  if (days < 7) return t('notifications.days_ago', { count: days })

  const dateLocale = locale.startsWith('zh') ? 'zh-CN' : 'en-US'
  return date.toLocaleDateString(dateLocale, {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit'
  })
}

function getTypeIcon(type: string): IconSymbolName {
  const icons: Partial<Record<string, IconSymbolName>> = {
    SYSTEM: 'gear',
    ORDER: 'shippingbox',
    PROMOTION: 'tag.fill'
  }
  return icons[type] || 'bell.fill'
}

const supportedIconNames = new Set<string>([
  'house.fill', 'paperplane.fill', 'chevron.left.forwardslash.chevron.right',
  'chevron.right', 'arrow.up.circle.fill', 'arrow.down.circle.fill',
  'clock.arrow.circlepath', 'ticket', 'message.fill', 'wallet.pass', 'creditcard',
  'list.bullet.rectangle', 'shippingbox', 'arrow.counterclockwise',
  'chevron.left', 'gear', 'tag.fill', 'bell', 'bell.fill', 'bell.slash'
])

function isIconSymbolName(value: string): value is IconSymbolName {
  return supportedIconNames.has(value)
}

function getNotificationIcon(icon: string | undefined, type: string): IconSymbolName {
  return icon && isIconSymbolName(icon) ? icon : getTypeIcon(type)
}

function getTypeColor(type: string, colors: AppColors) {
  const colorsByType: Record<string, string> = {
    SYSTEM: '#4A90E2',
    ORDER: '#5fcda2',
    PROMOTION: '#FF6B35'
  }
  return colorsByType[type] || colors.fontColorDisabled
}

function MarkAllReadButton({ colors, onPress, label }: { colors: AppColors; onPress: () => void; label: string }) {
  return (
    <TouchableOpacity style={styles.markAllBtn} onPress={onPress} accessibilityRole="button" accessibilityLabel={label}>
      <Text style={[styles.markAllText, { color: colors.primary }]}>{label}</Text>
    </TouchableOpacity>
  )
}

function NotificationsHeader({ colors, unreadCount, onMarkAllRead, onBack, t }: Pick<NotificationsViewProps, 'colors' | 'unreadCount' | 'onMarkAllRead' | 'onBack' | 't'>) {
  return (
    <View style={[styles.header, { backgroundColor: colors.background, borderBottomColor: colors.border }]}>
      <TouchableOpacity style={styles.backBtn} onPress={onBack} accessibilityRole="button" accessibilityLabel={t('notifications.back')}>
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{t('notifications.title')}</Text>
      {unreadCount > 0 ? <MarkAllReadButton colors={colors} onPress={onMarkAllRead} label={t('notifications.mark_all_read')} /> : <View style={styles.headerRight} />}
    </View>
  )
}

function TypeTab({ label, icon, selected, colors, onPress }: {
  label: string
  icon: IconSymbolName
  selected: boolean
  colors: AppColors
  onPress: () => void
}) {
  return (
    <TouchableOpacity
      style={[styles.tab, { borderColor: selected ? colors.primary : colors.border }, selected && { backgroundColor: colors.primary + '10' }]}
      onPress={onPress}
      accessibilityRole="button"
      accessibilityLabel={label}
      accessibilityState={{ selected }}
    >
      <IconSymbol name={icon} size={14} color={selected ? colors.primary : colors.textSecondary} />
      <Text style={[styles.tabText, { color: selected ? colors.primary : colors.textSecondary }]}>{label}</Text>
    </TouchableOpacity>
  )
}

function notificationTypeTabs(t: NotificationsViewProps['t']) {
  return [
    { value: null, label: t('notifications.all'), icon: 'bell.fill' },
    { value: 'SYSTEM', label: t('notifications.system'), icon: 'gear' },
    { value: 'ORDER', label: t('notifications.orders'), icon: 'shippingbox' },
    { value: 'PROMOTION', label: t('notifications.promotions'), icon: 'tag.fill' }
  ] as const
}

function TypeTabs({ selectedType, colors, onSelectType, t }: Pick<NotificationsViewProps, 'selectedType' | 'colors' | 'onSelectType' | 't'>) {
  return (
    <ScrollView horizontal showsHorizontalScrollIndicator={false} style={styles.tabContainer}>
      {notificationTypeTabs(t).map(tab => (
        <TypeTab key={tab.value || 'all'} label={tab.label} icon={tab.icon} selected={selectedType === tab.value} colors={colors} onPress={() => onSelectType(tab.value)} />
      ))}
    </ScrollView>
  )
}

function LoadingState({ colors }: { colors: AppColors }) {
  return (
    <View style={styles.loadingContainer}>
      <ActivityIndicator size="large" color={colors.primary} />
    </View>
  )
}

function EmptyNotifications({ colors, t }: Pick<NotificationsViewProps, 'colors' | 't'>) {
  return (
    <View style={styles.emptyContainer}>
      <IconSymbol name="bell.slash" size={48} color={colors.textSecondary} />
      <Text style={[styles.emptyText, { color: colors.textSecondary }]}>{t('notifications.empty')}</Text>
    </View>
  )
}

type NotificationContentProps = { item: NotificationItem; colors: AppColors; t: NotificationsViewProps['t']; locale: string }

type NotificationItemViewProps = NotificationContentProps & { onPress: () => void; onLongPress: () => void }

type NotificationListProps = { notifications: NotificationItem[]; colors: AppColors; onPress: (item: NotificationItem) => void; onLongPress: (id: number) => void; t: NotificationsViewProps['t']; locale: string }

function NotificationContent({ item, colors, t, locale }: NotificationContentProps) {
  return (
    <View style={styles.notificationContent}>
      <View style={styles.notificationHeader}>
        <Text style={[styles.notificationTitle, { color: colors.text }]} numberOfLines={1}>{item.title}</Text>
        {item.readStatus === 0 && <View style={styles.unreadDot} />}
      </View>
      <Text style={[styles.notificationText, { color: colors.textSecondary }]} numberOfLines={2}>{item.content}</Text>
      <Text style={[styles.notificationTime, { color: colors.textSecondary }]}>{formatNotificationTime(item.createTime, t, locale)}</Text>
    </View>
  )
}

function NotificationItemView({ item, colors, onPress, onLongPress, t, locale }: NotificationItemViewProps) {
  const typeColor = getTypeColor(item.type, colors)
  return (
    <TouchableOpacity
      style={[styles.notificationItem, { backgroundColor: item.readStatus === 0 ? colors.card : colors.background, borderColor: colors.border }]}
      onPress={onPress}
      onLongPress={onLongPress}
      accessibilityRole="button"
      accessibilityLabel={t('notifications.item_accessibility', { title: item.title, content: item.content })}
      accessibilityHint={t('notifications.long_press_to_delete')}
    >
      <View style={[styles.notificationIcon, { backgroundColor: typeColor + '15' }]}>
        <IconSymbol name={getNotificationIcon(item.icon, item.type)} size={24} color={typeColor} />
      </View>
      <NotificationContent item={item} colors={colors} t={t} locale={locale} />
      {!!item.imageUrl && <Image accessible={false} source={{ uri: item.imageUrl }} style={styles.notificationImage} />}
    </TouchableOpacity>
  )
}

function NotificationRow({ item, colors, onPress, onLongPress, t, locale }: Omit<NotificationListProps, 'notifications'> & { item: NotificationItem }) {
  return <NotificationItemView item={item} colors={colors} onPress={() => onPress(item)} onLongPress={() => onLongPress(item.id)} t={t} locale={locale} />
}

function NotificationList({ notifications, colors, onPress, onLongPress, t, locale }: NotificationListProps) {
  return (
    <FlatList data={notifications} keyExtractor={item => String(item.id)} renderItem={({ item }) => <NotificationRow item={item} colors={colors} onPress={onPress} onLongPress={onLongPress} t={t} locale={locale} />} contentContainerStyle={styles.listContent} />
  )
}

export function NotificationsView(props: NotificationsViewProps) {
  const { colors, notifications, loading, t } = props

  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <NotificationsHeader {...props} />
      <TypeTabs {...props} />
      {loading ? (
        <LoadingState colors={colors} />
      ) : notifications.length === 0 ? (
        <EmptyNotifications colors={colors} t={t} />
      ) : (
        <NotificationList {...props} />
      )}
    </SafeAreaView>
  )
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 12,
    paddingVertical: 12,
    borderBottomWidth: 1
  },
  backBtn: { padding: 8 },
  headerTitle: {
    flex: 1,
    fontSize: 18,
    fontWeight: '600',
    textAlign: 'center',
    marginRight: 40
  },
  headerRight: { width: 40 },
  markAllBtn: { padding: 8 },
  markAllText: { fontSize: 14 },
  tabContainer: {
    paddingVertical: 12,
    paddingHorizontal: 16
  },
  tab: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 20,
    borderWidth: 1,
    marginRight: 10,
    gap: 6
  },
  tabText: { fontSize: 13 },
  listContent: {
    padding: 16,
    paddingBottom: 32
  },
  notificationItem: {
    flexDirection: 'row',
    padding: 14,
    borderRadius: 12,
    borderWidth: 1,
    marginBottom: 12
  },
  notificationIcon: {
    width: 44,
    height: 44,
    borderRadius: 22,
    justifyContent: 'center',
    alignItems: 'center',
    flexShrink: 0
  },
  notificationContent: {
    flex: 1,
    marginLeft: 12,
    justifyContent: 'space-between'
  },
  notificationHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    marginBottom: 4
  },
  notificationTitle: {
    fontSize: 15,
    fontWeight: '600',
    flex: 1
  },
  unreadDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: '#FF3B30',
    marginLeft: 8
  },
  notificationText: {
    fontSize: 13,
    lineHeight: 18,
    marginBottom: 4
  },
  notificationTime: { fontSize: 11 },
  notificationImage: {
    width: 60,
    height: 60,
    borderRadius: 8,
    marginLeft: 8
  },
  loadingContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center'
  },
  emptyContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center'
  },
  emptyText: {
    fontSize: 14,
    marginTop: 12
  }
})
