import React, { useState, useEffect, useRef } from 'react'
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  TouchableOpacity,
  TextInput,
  Alert,
  ActivityIndicator,
} from 'react-native'
import { useRouter, useLocalSearchParams } from 'expo-router'
import { SafeAreaView } from 'react-native-safe-area-context'
import { useTranslation } from 'react-i18next'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { IconSymbol } from '@/components/ui/IconSymbol'
import * as ImagePicker from 'expo-image-picker'
import { RefundTypeSelector } from '@/components/refund/RefundTypeSelector'
import { ReasonSelector } from '@/components/refund/ReasonSelector'
import { ProofImageUploader } from '@/components/refund/ProofImageUploader'
import { RefundHistoryList } from '@/components/refund/RefundHistoryList'
import { apiClient } from '@/src/lib/api'
import { normalizeOrderDetail, unwrapApiData, type OrderDetailViewModel } from '@/adapters/orderAdapter'
import type { RefundHistoryItem } from '@/components/refund/RefundHistoryList'

type Translate = ReturnType<typeof useTranslation>['t']
type AppColors = typeof Colors.light
type AppRouter = ReturnType<typeof useRouter>
type OrderId = ReturnType<typeof useLocalSearchParams>['id']
type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>
type SetProofImages = React.Dispatch<React.SetStateAction<string[]>>
type SetOrder = React.Dispatch<React.SetStateAction<OrderDetailViewModel | null>>
type SetAmount = React.Dispatch<React.SetStateAction<string>>
type SetHistory = React.Dispatch<React.SetStateAction<RefundHistoryItem[]>>

function normalizeOrderId(value: OrderId): number | null {
  const raw = Array.isArray(value) ? value[0] : value
  const parsed = Number(raw)
  return Number.isSafeInteger(parsed) && parsed > 0 ? parsed : null
}

function fetchRefundOrder(orderId: number) {
  return apiClient.get<unknown>(`/mall-trade-service/order/${orderId}`)
}

async function loadOrderData(orderId: number | null, setOrder: SetOrder, setRefundAmount: SetAmount, setLoading: SetBoolean, t: Translate, isCurrent: () => boolean): Promise<void> {
  if (!orderId) {
    setLoading(false)
    return
  }
  setLoading(true)
  try {
    const response = await fetchRefundOrder(orderId)
    const order = normalizeOrderDetail(response)
    if (isCurrent() && order) {
      setOrder(order)
      setRefundAmount(String(order.payAmount))
    }
  } catch (error: unknown) {
    if (isCurrent()) {
      console.error('Failed to load order:', error)
      Alert.alert(t('common.error'), t('refund.load_order_failed'))
    }
  } finally {
    if (isCurrent()) setLoading(false)
  }
}

function toRefundHistoryItem(value: unknown): RefundHistoryItem | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null
  const item = value as Record<string, unknown>
  const id = item.id
  const createTime = item.createTime
  const status = Number(item.status)
  const refundAmount = item.refundAmount
  if ((typeof id !== 'number' && typeof id !== 'string') || typeof createTime !== 'string' || !Number.isFinite(status)) return null
  if (typeof refundAmount !== 'number' && typeof refundAmount !== 'string') return null
  return { id, status, createTime, refundAmount }
}

async function loadHistoryData(orderId: number | null, setRefundHistory: SetHistory, t: Translate, isCurrent: () => boolean): Promise<void> {
  if (!orderId) return
  try {
    const result = unwrapApiData(await apiClient.get<unknown>(`/mall-trade-service/returnApply/order/${orderId}`))
    const history = Array.isArray(result)
      ? result.map(toRefundHistoryItem).filter((item): item is RefundHistoryItem => item !== null)
      : []
    if (isCurrent()) setRefundHistory(history)
  } catch (error: unknown) {
    if (isCurrent()) {
      console.error('Failed to load refund history:', error)
      Alert.alert(t('common.error'), t('refund.load_history_failed'))
    }
  }
}

async function requestPhotoPermission(t: Translate): Promise<boolean> {
  try {
    const permissionResult = await ImagePicker.requestMediaLibraryPermissionsAsync()
    if (!permissionResult.granted) {
      Alert.alert(t('common.error'), t('refund.photo_permission_required'))
      return false
    }
    return true
  } catch (error: unknown) {
    console.error('Failed to request photo library permission:', error)
    Alert.alert(t('common.error'), t('refund.photo_permission_failed'))
    return false
  }
}

async function pickProofImage(
  proofImages: string[],
  setProofImages: SetProofImages,
  t: Translate
): Promise<void> {
  if (proofImages.length >= 5) {
    Alert.alert(t('common.error'), t('refund.max_proof_images'))
    return
  }
  if (!(await requestPhotoPermission(t))) return
  try {
    const result = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ['images'],
      allowsEditing: false,
      quality: 0.8,
    })
    if (!result.canceled && result.assets.length > 0) {
      setProofImages(prev => [...prev, result.assets[0].uri])
    }
  } catch (error: unknown) {
    console.error('Failed to open photo library:', error)
    Alert.alert(t('common.error'), t('refund.image_picker_failed'))
  }
}

function getReasonText(reasonId: number | null, t: Translate) {
  const reasons = [
    t('refund.reason_quality'),
    t('refund.reason_mismatch'),
    t('refund.reason_shipping_delay'),
    t('refund.reason_seven_day'),
    t('refund.reason_other'),
  ]
  return reasonId != null ? reasons[reasonId] || t('refund.reason_other') : t('refund.reason_other')
}

function buildRefundPayload(
  orderId: number,
  reason: string,
  refundAmount: string,
  description: string,
  proofImages: string[],
  refundType: number
) {
  return {
    orderId: Number(orderId),
    reason,
    returnAmount: parseFloat(refundAmount),
    description,
    proofPics: proofImages.join(','),
    refundType,
  }
}

async function callRefundApi(orderId: number, payload: ReturnType<typeof buildRefundPayload>): Promise<unknown> {
  const response = await apiClient.post<unknown>(`/mall-trade-service/order/${orderId}/refund`, payload)
  unwrapApiData(response)
  return response
}

function showSubmitSuccess(router: AppRouter, t: Translate) {
  Alert.alert(t('common.success'), t('refund.submit_success'), [
    { text: t('common.ok'), onPress: () => router.back() },
  ])
}

interface RefundSubmitContext {
  t: Translate
  router: AppRouter
  orderId: number | null
  selectedReason: number | null
  refundAmount: string
  description: string
  proofImages: string[]
  refundType: number
  setSubmitting: SetBoolean
}

function isRefundInputValid(ctx: RefundSubmitContext): boolean {
  if (!ctx.orderId) {
    Alert.alert(ctx.t('common.error'), ctx.t('refund.invalid_order'))
    return false
  }
  if (ctx.selectedReason === null) {
    Alert.alert(ctx.t('common.error'), ctx.t('refund.reason_required'))
    return false
  }
  if (!ctx.refundAmount || parseFloat(ctx.refundAmount) <= 0) {
    Alert.alert(ctx.t('common.error'), ctx.t('refund.amount_required'))
    return false
  }
  return true
}

async function submitRefund(ctx: RefundSubmitContext): Promise<void> {
  if (!isRefundInputValid(ctx)) return
  const orderId = ctx.orderId
  if (orderId === null) return
  ctx.setSubmitting(true)
  try {
    const payload = buildRefundPayload(
      orderId,
      getReasonText(ctx.selectedReason, ctx.t),
      ctx.refundAmount,
      ctx.description,
      ctx.proofImages,
      ctx.refundType
    )
    await callRefundApi(orderId, payload)
    return showSubmitSuccess(ctx.router, ctx.t)
  } catch (error) {
    Alert.alert(ctx.t('common.error'), ctx.t('refund.submit_failed'))
  } finally {
    ctx.setSubmitting(false)
  }
}

function useRefundState() {
  const [order, setOrder] = useState<OrderDetailViewModel | null>(null)
  const [loading, setLoading] = useState(true)
  const [submitting, setSubmitting] = useState(false)
  const [refundType, setRefundType] = useState(1)
  const [refundAmount, setRefundAmount] = useState('')
  const [selectedReason, setSelectedReason] = useState<number | null>(null)
  const [description, setDescription] = useState('')
  const [showHistory, setShowHistory] = useState(false)
  const [refundHistory, setRefundHistory] = useState<RefundHistoryItem[]>([])
  const [proofImages, setProofImages] = useState<string[]>([])
  return {
    order, setOrder, loading, setLoading, submitting, setSubmitting,
    refundType, setRefundType, refundAmount, setRefundAmount,
    selectedReason, setSelectedReason, description, setDescription,
    showHistory, setShowHistory, refundHistory, setRefundHistory,
    proofImages, setProofImages,
  }
}

type RefundState = ReturnType<typeof useRefundState>

function buildSubmitContext(t: Translate, router: AppRouter, orderId: number | null, state: RefundState): RefundSubmitContext {
  return {
    t, router, orderId,
    selectedReason: state.selectedReason, refundAmount: state.refundAmount,
    description: state.description, proofImages: state.proofImages,
    refundType: state.refundType, setSubmitting: state.setSubmitting,
  }
}

function createRefundActions(t: Translate, router: AppRouter, orderId: number | null, state: RefundState) {
  return {
    onBack: () => router.back(),
    onOpenHistory: () => state.setShowHistory(true),
    onCloseHistory: () => state.setShowHistory(false),
    onSetRefundType: state.setRefundType,
    onSetReason: state.setSelectedReason,
    onSetRefundAmount: state.setRefundAmount,
    onSetDescription: state.setDescription,
    onPickImage: () => pickProofImage(state.proofImages, state.setProofImages, t),
    onRemoveImage: (index: number) => state.setProofImages(prev => prev.filter((_, i) => i !== index)),
    onSubmit: () => submitRefund(buildSubmitContext(t, router, orderId, state)),
  }
}

type RefundActions = ReturnType<typeof createRefundActions>

function useRefundController() {
  const { t } = useTranslation()
  const router = useRouter()
  const colorScheme = useColorScheme() ?? 'light'
  const colors = Colors[colorScheme]
  const params = useLocalSearchParams()
  const orderId = normalizeOrderId(params.id)
  const state = useRefundState()
  const requestId = useRef(0)
  useEffect(() => {
    const currentRequestId = ++requestId.current
    const isCurrent = () => currentRequestId === requestId.current
    loadOrderData(orderId, state.setOrder, state.setRefundAmount, state.setLoading, t, isCurrent)
    loadHistoryData(orderId, state.setRefundHistory, t, isCurrent)
    return () => {
      requestId.current += 1
    }
  }, [orderId])
  return { t, colors, ...state, ...createRefundActions(t, router, orderId, state) }
}

interface RefundViewProps {
  colors: AppColors
  t: Translate
  order: OrderDetailViewModel | null
  loading: boolean
  submitting: boolean
  refundType: number
  refundAmount: string
  selectedReason: number | null
  description: string
  proofImages: string[]
  showHistory: boolean
  refundHistory: RefundHistoryItem[]
  onBack: () => void
  onOpenHistory: () => void
  onCloseHistory: () => void
  onSetRefundType: (type: number) => void
  onSetReason: (reason: number) => void
  onSetRefundAmount: (value: string) => void
  onSetDescription: (value: string) => void
  onPickImage: () => void
  onRemoveImage: (index: number) => void
  onSubmit: () => void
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

function RefundHeader({ colors, t, onBack, onOpenHistory }: Pick<RefundViewProps, 'colors' | 't' | 'onBack' | 'onOpenHistory'>) {
  return (
    <View style={[styles.header, { backgroundColor: colors.background, borderBottomColor: colors.border }]}>
      <TouchableOpacity style={styles.backBtn} onPress={onBack} accessibilityRole="button" accessibilityLabel={t('auth.back')}>
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{t('refund.title')}</Text>
      <TouchableOpacity accessibilityRole="button" style={styles.historyBtn} onPress={onOpenHistory}>
        <IconSymbol name="clock.fill" size={20} color={colors.primary} />
      </TouchableOpacity>
    </View>
  )
}

function AmountInputRow({ colors, refundAmount, onSetRefundAmount }: Pick<RefundViewProps, 'colors' | 'refundAmount' | 'onSetRefundAmount'>) {
  return (
    <View style={styles.amountRow}>
      <Text style={[styles.amountSymbol, { color: colors.primary }]}>¥</Text>
      <TextInput
        style={[styles.amountInput, { color: colors.primary }]}
        value={refundAmount}
        onChangeText={onSetRefundAmount}
        keyboardType="decimal-pad"
        placeholder="0.00"
        accessibilityLabel={t('refund.amount_title')}
        placeholderTextColor={colors.textSecondary}
      />
    </View>
  )
}

function AmountSection({ colors, t, order, refundAmount, onSetRefundAmount }: Pick<RefundViewProps, 'colors' | 't' | 'order' | 'refundAmount' | 'onSetRefundAmount'>) {
  return (
    <View style={[styles.section, { backgroundColor: colors.card }]}>
      <Text style={[styles.sectionTitle, { color: colors.text }]}>{t('refund.amount_title')}</Text>
      <AmountInputRow colors={colors} refundAmount={refundAmount} onSetRefundAmount={onSetRefundAmount} />
      <Text style={[styles.amountHint, { color: colors.textSecondary }]}>
        {t('refund.amount_hint')}: ¥{order?.payAmount}
      </Text>
    </View>
  )
}

function DescriptionSection({ colors, t, description, onSetDescription }: Pick<RefundViewProps, 'colors' | 't' | 'description' | 'onSetDescription'>) {
  return (
    <View style={[styles.section, { backgroundColor: colors.card }]}>
      <Text style={[styles.sectionTitle, { color: colors.text }]}>{t('refund.description_title')}</Text>
      <TextInput
        style={[styles.textArea, { color: colors.text, borderColor: colors.border }]}
        value={description}
        onChangeText={onSetDescription}
        placeholder={t('refund.description_placeholder')}
        accessibilityLabel={t('refund.description_title')}
        placeholderTextColor={colors.textSecondary}
        multiline
        numberOfLines={4}
        textAlignVertical="top"
      />
    </View>
  )
}

function SubmitButton({ colors, t, submitting, onSubmit }: Pick<RefundViewProps, 'colors' | 't' | 'submitting' | 'onSubmit'>) {
  return (
    <TouchableOpacity accessibilityRole="button"
      style={[styles.submitBtn, { backgroundColor: colors.primary }]}
      onPress={onSubmit}
      disabled={submitting}
    >
      {submitting ? (
        <ActivityIndicator color="#fff" />
      ) : (
        <Text style={styles.submitBtnText}>{t('refund.submit')}</Text>
      )}
    </TouchableOpacity>
  )
}

function RefundForm(props: RefundViewProps) {
  return (
    <ScrollView style={styles.content}>
      <RefundTypeSelector refundType={props.refundType} setRefundType={props.onSetRefundType} />
      <ReasonSelector selectedReason={props.selectedReason} setSelectedReason={props.onSetReason} />
      <AmountSection {...props} />
      <DescriptionSection {...props} />
      <ProofImageUploader
        proofImages={props.proofImages}
        onRemoveImage={props.onRemoveImage}
        onPickImage={props.onPickImage}
      />
      <SubmitButton {...props} />
      <View style={styles.bottomSpacer} />
    </ScrollView>
  )
}

function RefundView(props: RefundViewProps) {
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: props.colors.background }]}>
      <RefundHeader {...props} />
      <RefundForm {...props} />
      <RefundHistoryList
        visible={props.showHistory}
        onClose={props.onCloseHistory}
        refundHistory={props.refundHistory}
      />
    </SafeAreaView>
  )
}

export default function RefundScreen() {
  const controller = useRefundController()
  if (controller.loading) {
    return <LoadingView colors={controller.colors} />
  }
  return <RefundView {...controller} />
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
  historyBtn: { padding: 8 },
  content: { flex: 1 },
  loadingContainer: { flex: 1, justifyContent: 'center', alignItems: 'center' },
  section: {
    padding: 16,
    marginTop: 10,
  },
  sectionTitle: {
    fontSize: 16,
    fontWeight: '600',
    marginBottom: 12,
  },
  amountRow: {
    flexDirection: 'row',
    alignItems: 'baseline',
  },
  amountSymbol: {
    fontSize: 20,
    fontWeight: 'bold',
  },
  amountInput: {
    fontSize: 28,
    fontWeight: 'bold',
    flex: 1,
    marginLeft: 4,
  },
  amountHint: {
    fontSize: 12,
    marginTop: 8,
  },
  textArea: {
    borderWidth: 1,
    borderRadius: 8,
    padding: 12,
    minHeight: 100,
    fontSize: 14,
  },
  submitBtn: {
    marginHorizontal: 16,
    marginTop: 24,
    paddingVertical: 14,
    borderRadius: 24,
    alignItems: 'center',
  },
  submitBtnText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: '600',
  },
  bottomSpacer: { height: 40 },
})
