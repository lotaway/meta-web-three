import React, { useState, useEffect, useRef } from 'react'
import {
  View,
  Text,
  StyleSheet,
  FlatList,
  TouchableOpacity,
  ActivityIndicator,
  Alert,
  Linking,
  Share,
} from 'react-native'
import { useRouter, useLocalSearchParams } from 'expo-router'
import { SafeAreaView } from 'react-native-safe-area-context'
import { useTranslation } from 'react-i18next'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { apiClient } from '@/src/lib/api'

type Translate = ReturnType<typeof useTranslation>['t']
type AppColors = typeof Colors.light
type AppRouter = ReturnType<typeof useRouter>
type OrderId = ReturnType<typeof useLocalSearchParams>['id']
type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>
type SetTraces = React.Dispatch<React.SetStateAction<LogisticsTrace[]>>

interface LogisticsTrace {
  id: string
  time: string
  content: string
  status?: number
}

interface LogisticsInfo {
  company: string
  trackingNo: string
  phone: string
}

type SetLogisticsInfo = React.Dispatch<React.SetStateAction<LogisticsInfo>>

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null
}

function toText(value: unknown): string {
  if (typeof value === 'string') return value
  if (typeof value === 'number' && Number.isFinite(value)) return String(value)
  return ''
}

function getLogisticsData(value: unknown) {
  const envelope = asRecord(value)
  if (envelope && envelope.code !== undefined && String(envelope.code) !== '0000') throw new Error(toText(envelope.message))
  return asRecord(envelope?.data ?? value)
}

function mapLogisticsTrace(value: unknown): LogisticsTrace | null {
  const trace = asRecord(value)
  if (!trace) return null
  const id = toText(trace.id)
  const time = toText(trace.time)
  const content = toText(trace.content)
  if (!id || !time || !content) return null
  return { id, time, content, status: typeof trace.status === 'number' ? trace.status : undefined }
}

function mapLogisticsTraces(value: unknown): LogisticsTrace[] {
  return Array.isArray(value) ? value.flatMap(item => {
    const trace = mapLogisticsTrace(item)
    return trace ? [trace] : []
  }) : []
}

function mapLogisticsInfo(data: Record<string, unknown>): LogisticsInfo {
  return { company: toText(data.company), trackingNo: toText(data.trackingNo), phone: toText(data.phone) }
}

function mapUnavailableLogistics(): { available: false; logisticsInfo: LogisticsInfo; traces: LogisticsTrace[] } {
  return { available: false, logisticsInfo: { company: '', trackingNo: '', phone: '' }, traces: [] }
}

function mapLogisticsResponse(value: unknown): { available: boolean; logisticsInfo: LogisticsInfo; traces: LogisticsTrace[] } {
  const data = getLogisticsData(value)
  if (data?.available !== true) return mapUnavailableLogistics()
  return { available: true, logisticsInfo: mapLogisticsInfo(data), traces: mapLogisticsTraces(data.traces) }
}

function normalizeOrderId(orderId: OrderId): string | undefined {
  const value = Array.isArray(orderId) ? orderId[0] : orderId
  const parsed = Number(value)
  return Number.isSafeInteger(parsed) && parsed > 0 ? String(parsed) : undefined
}

function resetLogisticsState(setTraces: SetTraces, setLogisticsInfo: SetLogisticsInfo, setAvailable: SetBoolean) {
  setAvailable(false)
  setLogisticsInfo({ company: '', trackingNo: '', phone: '' })
  setTraces([])
}

function applyLogisticsState(data: ReturnType<typeof mapLogisticsResponse>, setTraces: SetTraces, setLogisticsInfo: SetLogisticsInfo, setAvailable: SetBoolean) {
  setLogisticsInfo(data.logisticsInfo)
  setAvailable(data.available)
  setTraces(data.traces)
}

function reportLogisticsLoadFailure(error: unknown, t: Translate) {
  console.error('Failed to load logistics:', error)
  Alert.alert(t('common.error'), t('logistics.load_failed'))
}

async function loadLogisticsData(
  orderId: OrderId,
  setTraces: SetTraces,
  setLogisticsInfo: SetLogisticsInfo,
  setAvailable: SetBoolean,
  setLoading: SetBoolean,
  t: Translate,
  isCurrent: () => boolean
): Promise<void> {
  const id = normalizeOrderId(orderId)
  if (!id) {
    if (isCurrent()) setLoading(false)
    return
  }
  if (!isCurrent()) return
  resetLogisticsState(setTraces, setLogisticsInfo, setAvailable)
  setLoading(true)
  try {
    const response = await apiClient.get<unknown>(`/mall-trade-service/order/${encodeURIComponent(id)}/logistics`)
    const data = mapLogisticsResponse(response)
    if (isCurrent()) applyLogisticsState(data, setTraces, setLogisticsInfo, setAvailable)
  } catch (error: unknown) {
    if (isCurrent()) reportLogisticsLoadFailure(error, t)
  } finally {
    if (isCurrent()) setLoading(false)
  }
}

function useLogisticsState() {
  const [traces, setTraces] = useState<LogisticsTrace[]>([])
  const [loading, setLoading] = useState(true)
  const [available, setAvailable] = useState(false)
  const [logisticsInfo, setLogisticsInfo] = useState<LogisticsInfo>({ company: '', trackingNo: '', phone: '' })
  return { traces, setTraces, loading, setLoading, available, setAvailable, logisticsInfo, setLogisticsInfo }
}

type LogisticsState = ReturnType<typeof useLogisticsState>

function createShareTrackingAction(state: LogisticsState, t: Translate) {
  return async () => {
    const trackingNo = state.logisticsInfo.trackingNo
    if (!trackingNo) return
    try {
      await Share.share({ message: trackingNo })
    } catch (error: unknown) {
      console.error('Failed to share tracking number:', error)
      Alert.alert(t('common.error'), t('logistics.share_failed'))
    }
  }
}

function createCallDeliveryAction(state: LogisticsState, t: Translate) {
  return async () => {
    const phone = state.logisticsInfo.phone
    if (!phone) return
    try {
      await Linking.openURL(`tel:${phone}`)
    } catch (error: unknown) {
      console.error('Failed to call delivery:', error)
      Alert.alert(t('common.error'), t('logistics.call_failed'))
    }
  }
}

function createLogisticsActions(router: AppRouter, state: LogisticsState, t: Translate) {
  return {
    onBack: () => router.back(),
    onShareTrackingNo: createShareTrackingAction(state, t),
    onCallDelivery: createCallDeliveryAction(state, t)
  }
}

type LogisticsActions = ReturnType<typeof createLogisticsActions>

function useLogisticsController() {
  const { t } = useTranslation()
  const router = useRouter()
  const colorScheme = useColorScheme() ?? 'light'
  const colors = Colors[colorScheme]
  const params = useLocalSearchParams()
  const orderId = params.id
  const state = useLogisticsState()
  const requestId = useRef(0)
  useEffect(() => {
    const currentRequestId = ++requestId.current
    const isCurrent = () => currentRequestId === requestId.current
    loadLogisticsData(orderId, state.setTraces, state.setLogisticsInfo, state.setAvailable, state.setLoading, t, isCurrent)
    return () => {
      requestId.current += 1
    }
  }, [orderId])
  return { t, colors, ...state, ...createLogisticsActions(router, state, t) }
}

interface LogisticsViewProps extends LogisticsActions {
  colors: AppColors
  t: Translate
  traces: LogisticsTrace[]
  loading: boolean
  available: boolean
  logisticsInfo: LogisticsInfo
}

function LogisticsHeader({ colors, t, onBack }: Pick<LogisticsViewProps, 'colors' | 't' | 'onBack'>) {
  return (
    <View style={[styles.header, { backgroundColor: colors.background, borderBottomColor: colors.border }]}>
      <TouchableOpacity style={styles.backBtn} onPress={onBack} accessibilityRole="button" accessibilityLabel={t('auth.back')}>
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{t('logistics.title')}</Text>
      <View style={styles.headerRight} />
    </View>
  )
}

interface LogisticsInfoRowProps {
  icon: 'shippingbox' | 'doc' | 'phone'
  label: string
  value: string
  actionLabel?: string
  onAction?: () => void
  colors: AppColors
}

function LogisticsInfoRow({ icon, label, value, actionLabel, onAction, colors }: LogisticsInfoRowProps) {
  if (!value) return null
  return (
    <View style={styles.logisticsRow}>
      <IconSymbol name={icon} size={20} color={colors.primary} />
      <Text style={[styles.logisticsLabel, { color: colors.textSecondary }]}>{label}</Text>
      <Text style={[styles.logisticsValue, { color: colors.text }]}>{value}</Text>
      {!!actionLabel && (
        <TouchableOpacity style={styles.copyBtn} onPress={onAction} accessibilityRole="button" accessibilityLabel={actionLabel}>
          <Text style={[styles.copyBtnText, { color: colors.primary }]}>{actionLabel}</Text>
        </TouchableOpacity>
      )}
    </View>
  )
}

function LogisticsInfoCard({ colors, t, logisticsInfo, onShareTrackingNo, onCallDelivery }: LogisticsViewProps) {
  return (
    <View style={[styles.logisticsInfo, { backgroundColor: colors.card, borderBottomColor: colors.border }]}>
      <LogisticsInfoRow icon="shippingbox" label={t('logistics.company')} value={logisticsInfo.company} colors={colors} />
      <LogisticsInfoRow icon="doc" label={t('logistics.tracking_no')} value={logisticsInfo.trackingNo} actionLabel={t('logistics.share')} onAction={onShareTrackingNo} colors={colors} />
      <LogisticsInfoRow icon="phone" label={t('logistics.phone')} value={logisticsInfo.phone} actionLabel={t('logistics.call')} onAction={onCallDelivery} colors={colors} />
    </View>
  )
}

function LoadingState({ colors }: { colors: AppColors }) {
  return (
    <View style={styles.loadingContainer}>
      <ActivityIndicator size="large" color={colors.primary} />
    </View>
  )
}

function EmptyTraces({ colors, message }: { colors: AppColors; message: string }) {
  return (
    <View style={styles.emptyContainer}>
      <IconSymbol name="shippingbox" size={60} color={colors.textSecondary} />
      <Text style={[styles.emptyText, { color: colors.textSecondary }]}>{message}</Text>
    </View>
  )
}

function TraceTimeline({ index, total, colors }: { index: number; total: number; colors: AppColors }) {
  const isLatest = index === 0
  return (
    <View style={styles.traceTimeline}>
      <View style={[
        styles.timelineDot,
        isLatest ? styles.timelineDotActive : styles.timelineDotNormal,
        isLatest ? { backgroundColor: colors.primary } : { backgroundColor: colors.textSecondary },
      ]} />
      {index < total - 1 && <View style={[styles.timelineLine, { backgroundColor: colors.border }]} />}
    </View>
  )
}

function TraceItem({ item, index, total, colors }: { item: LogisticsTrace; index: number; total: number; colors: AppColors }) {
  const isLatest = index === 0
  return (
    <View style={styles.traceItem}>
      <TraceTimeline index={index} total={total} colors={colors} />
      <View style={styles.traceContent}>
        <Text style={[styles.traceTime, { color: isLatest ? colors.primary : colors.textSecondary }]}>
          {item.time}
        </Text>
        <Text style={[styles.traceText, { color: isLatest ? colors.text : colors.textSecondary }]}>
          {item.content}
        </Text>
      </View>
    </View>
  )
}

function TraceList({ traces, colors }: { traces: LogisticsTrace[]; colors: AppColors }) {
  return (
    <FlatList
      data={traces}
      keyExtractor={(item) => String(item.id)}
      renderItem={({ item, index }) => (
        <TraceItem item={item} index={index} total={traces.length} colors={colors} />
      )}
      contentContainerStyle={styles.tracesContent}
    />
  )
}

function LogisticsView(props: LogisticsViewProps) {
  const { colors, traces, loading, available, logisticsInfo, t } = props
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <LogisticsHeader {...props} />
      {available && (logisticsInfo.company || logisticsInfo.trackingNo || logisticsInfo.phone) && <LogisticsInfoCard {...props} />}
      {loading ? (
        <LoadingState colors={colors} />
      ) : !available ? (
        <EmptyTraces colors={colors} message={t('logistics.unavailable')} />
      ) : traces.length === 0 ? (
        <EmptyTraces colors={colors} message={t('logistics.no_traces')} />
      ) : (
        <TraceList traces={traces} colors={colors} />
      )}
    </SafeAreaView>
  )
}

export default function LogisticsScreen() {
  const controller = useLogisticsController()
  return <LogisticsView {...controller} />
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
  logisticsInfo: {
    padding: 16,
    borderBottomWidth: 1,
  },
  logisticsRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 8,
    gap: 8,
  },
  logisticsLabel: {
    fontSize: 14,
    width: 70,
  },
  logisticsValue: {
    flex: 1,
    fontSize: 14,
  },
  copyBtn: {
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderWidth: 1,
    borderRadius: 4,
    borderColor: '#333',
  },
  copyBtnText: {
    fontSize: 12,
  },
  loadingContainer: { flex: 1, justifyContent: 'center', alignItems: 'center' },
  emptyContainer: { flex: 1, justifyContent: 'center', alignItems: 'center' },
  emptyText: { marginTop: 12, fontSize: 14 },
  tracesContent: {
    padding: 16,
  },
  traceItem: {
    flexDirection: 'row',
    paddingBottom: 24,
  },
  traceTimeline: {
    alignItems: 'center',
    marginRight: 12,
  },
  timelineDot: {
    width: 12,
    height: 12,
    borderRadius: 6,
  },
  timelineDotActive: {
    width: 14,
    height: 14,
    borderRadius: 7,
  },
  timelineDotNormal: {
    opacity: 0.5,
  },
  timelineLine: {
    width: 2,
    flex: 1,
    marginTop: 4,
  },
  traceContent: {
    flex: 1,
    paddingTop: 2,
  },
  traceTime: {
    fontSize: 12,
    marginBottom: 4,
  },
  traceText: {
    fontSize: 14,
    lineHeight: 20,
  },
})
