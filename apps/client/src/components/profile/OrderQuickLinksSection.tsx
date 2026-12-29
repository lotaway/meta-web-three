import React from 'react'
import { View, Text, StyleSheet, TouchableOpacity } from 'react-native'
import { useRouter, type Href } from 'expo-router'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { useTranslation } from 'react-i18next'
import type { IconSymbolName } from '@/components/ui/IconSymbol'
import { Colors } from '@/constants/Colors'

interface OrderQuickLinksSectionProps {
  colors: typeof Colors.light
  isAuthenticated: boolean
  router: ReturnType<typeof useRouter>
}

function requireAuth(authenticated: boolean, router: ReturnType<typeof useRouter>, callback: () => void) {
  if (!authenticated) {
    router.push('/auth/login')
    return
  }
  callback()
}

function buildOrderStatusLinks(
  t: (key: string) => string,
  isAuthenticated: boolean,
  router: ReturnType<typeof useRouter>,
) {
  const navigate = (path: Href) => () => requireAuth(isAuthenticated, router, () => router.push(path))
  return [
    { label: t('profile.orders.all'), icon: 'list.bullet.rectangle', action: navigate('/orders') },
    { label: t('profile.orders.unpaid'), icon: 'creditcard', action: navigate('/orders?status=unpaid') },
    { label: t('profile.orders.undelivered'), icon: 'shippingbox', action: navigate('/orders?status=undelivered') },
    { label: t('profile.orders.refund'), icon: 'arrow.counterclockwise', action: navigate('/orders?status=refund') },
  ] as const
}

function OrderLinksHeader({ colors, t, onSeeAll }: { colors: typeof import('@/constants/Colors').Colors.light; t: (key: string) => string; onSeeAll: () => void }) {
  return (
    <View style={styles.orderHeader}>
      <Text style={[styles.orderTitle, { color: colors.fontColorDark }]} accessibilityRole="header">{t('profile.orders.title')}</Text>
      <TouchableOpacity style={styles.seeAll} onPress={onSeeAll} accessibilityRole="button" accessibilityLabel={t('profile.orders.see_all')}>
        <Text style={{ color: colors.fontColorLight }}>{t('profile.orders.see_all')}</Text>
        <IconSymbol name="chevron.right" size={12} color={colors.fontColorLight} />
      </TouchableOpacity>
    </View>
  )
}

function OrderStatusLinkItem({ item, colors }: { item: { label: string; icon: IconSymbolName; action: () => void }; colors: typeof import('@/constants/Colors').Colors.light }) {
  return (
    <TouchableOpacity style={styles.orderItem} onPress={item.action} accessibilityRole="button" accessibilityLabel={item.label}>
      <IconSymbol name={item.icon} size={28} color={colors.primary} />
      <Text style={[styles.orderLabel, { color: colors.fontColorDark }]}>{item.label}</Text>
    </TouchableOpacity>
  )
}

export default function OrderQuickLinksSection({ colors, isAuthenticated, router }: OrderQuickLinksSectionProps) {
  const { t } = useTranslation()
  const orderStatusLinks = buildOrderStatusLinks(t, isAuthenticated, router)

  return (
    <View style={[styles.orderSection, { backgroundColor: colors.card }]}>
      <OrderLinksHeader
        colors={colors}
        t={t}
        onSeeAll={() => requireAuth(isAuthenticated, router, () => router.push('/orders'))}
      />
      <View style={styles.orderGrid}>
        {orderStatusLinks.map((item, index) => (
          <OrderStatusLinkItem key={index} item={item} colors={colors} />
        ))}
      </View>
    </View>
  )
}

const styles = StyleSheet.create({
  orderSection: {
    marginHorizontal: 15,
    marginTop: 15,
    borderRadius: 8,
    padding: 15,
  },
  orderHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 20,
  },
  orderTitle: {
    fontSize: 16,
    fontWeight: 'bold',
  },
  seeAll: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  orderGrid: {
    flexDirection: 'row',
    justifyContent: 'space-around',
  },
  orderItem: {
    alignItems: 'center',
  },
  orderLabel: {
    fontSize: 12,
    marginTop: 8,
  },
})
