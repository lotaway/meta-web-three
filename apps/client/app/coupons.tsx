import React, { useState, useEffect, useCallback, useRef } from 'react'
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  TouchableOpacity,
  FlatList,
  Alert,
  ActivityIndicator
} from 'react-native'
import { useRouter } from 'expo-router'
import { SafeAreaView } from 'react-native-safe-area-context'
import { useTranslation } from 'react-i18next'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { couponApi } from '@/api/generated'

interface CouponItem {
  code: string
  couponTypeId: number
  couponTypeName: string
  useStatus: number
  minimumOrderAmount: number
  discountAmount: number
  startTime: number | string
  endTime: number | string
}

type AppColors = typeof Colors.light
type AppRouter = ReturnType<typeof useRouter>
type Translate = ReturnType<typeof useTranslation>['t']
type SetCoupons = React.Dispatch<React.SetStateAction<CouponItem[]>>
type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>

function getUseStatusTabs(t: Translate) {
  return [
    { value: null, label: t('coupons.all') },
    { value: 0, label: t('coupons.unused') },
    { value: 1, label: t('coupons.used') },
    { value: 2, label: t('coupons.expired') }
  ]
}

function isCouponItem(value: unknown): value is CouponItem {
  if (typeof value !== 'object' || value === null) return false
  const item = value as Record<string, unknown>
  return typeof item.code === 'string'
    && typeof item.couponTypeId === 'number'
    && typeof item.couponTypeName === 'string'
    && typeof item.useStatus === 'number'
    && typeof item.minimumOrderAmount === 'number'
    && typeof item.discountAmount === 'number'
    && (typeof item.startTime === 'number' || typeof item.startTime === 'string')
    && (typeof item.endTime === 'number' || typeof item.endTime === 'string')
}

function toCouponItems(data: unknown): CouponItem[] {
  if (!Array.isArray(data)) throw new TypeError('Invalid coupon list response')
  const items = data.filter(isCouponItem)
  if (data.length > 0 && items.length === 0) throw new TypeError('Invalid coupon list items')
  return items
}

function getCouponStatusLabel(useStatus: number, t: Translate) {
  if (useStatus === 0) return t('coupons.status_unused')
  if (useStatus === 1) return t('coupons.status_used')
  return t('coupons.status_expired')
}

async function fetchCoupons(selectedTab: number | null): Promise<CouponItem[]> {
  const response = await couponApi.listCoupons({ useStatus: selectedTab ?? undefined })
  return toCouponItems(response.data)
}

function reportCouponLoadFailure(error: unknown, t: Translate, setLoadFailed: SetBoolean) {
  setLoadFailed(true)
  console.error('Failed to load coupons:', error)
  Alert.alert(t('common.error'), t('coupons.load_failed'))
}

interface CouponLoadContext {
  selectedTab: number | null
  setLoading: SetBoolean
  setCoupons: SetCoupons
  setLoadFailed: SetBoolean
  t: Translate
  isCurrent: () => boolean
}

async function loadCouponsData(context: CouponLoadContext) {
  context.setLoading(true)
  context.setCoupons([])
  context.setLoadFailed(false)
  try {
    const coupons = await fetchCoupons(context.selectedTab)
    if (context.isCurrent()) context.setCoupons(coupons)
  } catch (error: unknown) {
    if (!context.isCurrent()) return
    reportCouponLoadFailure(error, context.t, context.setLoadFailed)
  } finally {
    if (context.isCurrent()) context.setLoading(false)
  }
}

function useCouponState() {
  const [coupons, setCoupons] = useState<CouponItem[]>([])
  const [loading, setLoading] = useState(true)
  const [loadFailed, setLoadFailed] = useState(false)
  const [selectedTab, setSelectedTab] = useState<number | null>(null)
  const requestIdRef = useRef(0)
  return { coupons, setCoupons, loading, setLoading, loadFailed, setLoadFailed, selectedTab, setSelectedTab, requestIdRef }
}

type CouponState = ReturnType<typeof useCouponState>

function useCouponLoader(state: CouponState, t: Translate) {
  const loadCoupons = useCallback(() => {
    const requestId = ++state.requestIdRef.current
    void loadCouponsData({
      selectedTab: state.selectedTab,
      setLoading: state.setLoading,
      setCoupons: state.setCoupons,
      setLoadFailed: state.setLoadFailed,
      t,
      isCurrent: () => requestId === state.requestIdRef.current
    })
  }, [state.selectedTab, state.setLoading, state.setCoupons, state.setLoadFailed, state.requestIdRef, t])
  useEffect(() => {
    loadCoupons()
    return () => {
      state.requestIdRef.current += 1
    }
  }, [loadCoupons, state.requestIdRef])
}

function useCouponController() {
  const { t } = useTranslation()
  const router = useRouter()
  const colors = Colors[useColorScheme() ?? 'light']
  const state = useCouponState()
  useCouponLoader(state, t)
  return { t, router, colors, ...state, handleBack: () => router.back() }
}

interface CouponViewProps extends CouponState {
  t: Translate
  router: AppRouter
  colors: AppColors
  handleBack: () => void
}

function CouponHeader({ colors, handleBack, t }: Pick<CouponViewProps, 'colors' | 'handleBack' | 't'>) {
  return (
    <View style={[styles.header, { backgroundColor: colors.background, borderBottomColor: colors.border }]}>
      <TouchableOpacity
        style={styles.backBtn}
        onPress={handleBack}
        accessibilityRole="button"
        accessibilityLabel={t('auth.back')}
      >
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{t('coupons.title')}</Text>
      <View style={styles.headerRight} />
    </View>
  )
}

type CouponStatusTab = ReturnType<typeof getUseStatusTabs>[number]

function CouponStatusTabItem({ tab, selectedTab, setSelectedTab, colors }: {
  tab: CouponStatusTab
  selectedTab: number | null
  setSelectedTab: (value: number | null) => void
  colors: AppColors
}) {
  const selected = selectedTab === tab.value
  return (
    <TouchableOpacity
      accessibilityRole="button"
      accessibilityLabel={tab.label}
      accessibilityState={{ selected }}
      key={String(tab.value)}
      style={[styles.tab, { borderColor: selected ? colors.primary : colors.border }, selected && { backgroundColor: colors.primary + '10' }]}
      onPress={() => setSelectedTab(tab.value)}
    >
      <Text style={[styles.tabText, { color: selected ? colors.primary : colors.textSecondary }]}>{tab.label}</Text>
    </TouchableOpacity>
  )
}

function StatusTabs({ selectedTab, setSelectedTab, colors, t }: Pick<CouponViewProps, 'selectedTab' | 'setSelectedTab' | 'colors' | 't'>) {
  return (
    <ScrollView horizontal showsHorizontalScrollIndicator={false} style={styles.tabContainer}>
      {getUseStatusTabs(t).map(tab => <CouponStatusTabItem key={String(tab.value)} tab={tab} selectedTab={selectedTab} setSelectedTab={setSelectedTab} colors={colors} />)}
    </ScrollView>
  )
}

function CouponValue({ item, colors, t }: Pick<CouponViewProps, 'colors' | 't'> & { item: CouponItem }) {
  return (
    <View style={styles.couponLeft}>
      <Text style={[styles.couponAmount, { color: colors.primary }]}>¥{item.discountAmount}</Text>
      <Text style={[styles.couponCondition, { color: colors.textSecondary }]}>{t('coupons.minimum_order', { amount: item.minimumOrderAmount })}</Text>
    </View>
  )
}

function CouponDetails({ item, colors, t }: Pick<CouponViewProps, 'colors' | 't'> & { item: CouponItem }) {
  return (
    <View style={styles.couponRight}>
      <Text style={[styles.couponName, { color: colors.text }]} numberOfLines={1}>{item.couponTypeName}</Text>
      <Text style={[styles.couponTime, { color: colors.textSecondary }]}>{t('coupons.expires_at', { date: new Date(item.endTime).toLocaleDateString() })}</Text>
      <View style={styles.couponFooter}>
        <Text style={[styles.couponStatus, { color: item.useStatus === 0 ? colors.primary : colors.textSecondary }]}>{getCouponStatusLabel(item.useStatus, t)}</Text>
      </View>
    </View>
  )
}

function CouponItemCard({ item, colors, t }: Pick<CouponViewProps, 'colors' | 't'> & { item: CouponItem }) {
  return (
    <View style={[styles.couponItem, { borderColor: colors.border, backgroundColor: colors.card }]}>
      <CouponValue item={item} colors={colors} t={t} />
      <View style={[styles.couponDivider, { backgroundColor: colors.border }]} />
      <CouponDetails item={item} colors={colors} t={t} />
    </View>
  )
}

function LoadingView({ colors }: { colors: AppColors }) {
  return (
    <View style={styles.loadingContainer}>
      <ActivityIndicator size="large" color={colors.primary} />
    </View>
  )
}

function EmptyCoupons({ colors, t }: { colors: AppColors; t: Translate }) {
  return (
    <View style={styles.emptyContainer}>
      <IconSymbol name="ticket" size={48} color={colors.textSecondary} />
      <Text style={[styles.emptyText, { color: colors.textSecondary }]}>{t('coupons.empty')}</Text>
    </View>
  )
}

function FailedCoupons({ colors, t }: { colors: AppColors; t: Translate }) {
  return (
    <View style={styles.emptyContainer}>
      <Text style={[styles.emptyText, { color: colors.textSecondary }]}>{t('coupons.load_failed')}</Text>
    </View>
  )
}

function CouponContent(props: CouponViewProps) {
  const { colors, loading, loadFailed, coupons, t } = props
  if (loading) return <LoadingView colors={colors} />
  if (loadFailed) return <FailedCoupons colors={colors} t={t} />
  if (coupons.length === 0) return <EmptyCoupons colors={colors} t={t} />
  return (
    <FlatList
      data={coupons}
      keyExtractor={item => item.code}
      renderItem={({ item }) => <CouponItemCard item={item} colors={colors} t={t} />}
      contentContainerStyle={styles.listContent}
    />
  )
}

function CouponView(props: CouponViewProps) {
  const { colors, handleBack } = props
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <CouponHeader colors={colors} handleBack={handleBack} t={props.t} />
      <StatusTabs {...props} />
      <CouponContent {...props} />
    </SafeAreaView>
  )
}

export default function CouponListScreen() {
  const controller = useCouponController()
  return <CouponView {...controller} />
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
  tabContainer: {
    paddingVertical: 12,
    paddingHorizontal: 16
  },
  tab: {
    paddingHorizontal: 16,
    paddingVertical: 8,
    borderRadius: 20,
    borderWidth: 1,
    marginRight: 10
  },
  tabText: {
    fontSize: 14
  },
  listContent: {
    padding: 16
  },
  couponItem: {
    flexDirection: 'row',
    borderRadius: 12,
    borderWidth: 1,
    marginBottom: 12,
    overflow: 'hidden'
  },
  couponLeft: {
    width: 100,
    padding: 16,
    justifyContent: 'center',
    alignItems: 'center'
  },
  couponAmount: {
    fontSize: 24,
    fontWeight: 'bold'
  },
  couponCondition: {
    fontSize: 12,
    marginTop: 4
  },
  couponDivider: {
    width: 1,
    marginVertical: 8
  },
  couponRight: {
    flex: 1,
    padding: 12,
    justifyContent: 'space-between'
  },
  couponName: {
    fontSize: 14,
    fontWeight: '500'
  },
  couponTime: {
    fontSize: 12,
    marginTop: 4
  },
  couponFooter: {
    flexDirection: 'row',
    justifyContent: 'flex-end',
    marginTop: 8
  },
  couponStatus: {
    fontSize: 12,
    fontWeight: '500'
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
