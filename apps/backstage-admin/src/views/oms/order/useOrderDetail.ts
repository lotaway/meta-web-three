import { onMounted, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  getOrderDetailByIdAPI,
  orderUpdateReceiverInfoAPI,
  orderUpdateMoneyInfoAPI,
  orderUpdateCloseAPI,
  orderUpdateNoteAPI,
  orderDeleteByIdsAPI
} from '@/apis/order'
import type { OmsOrder, OmsOrderDetail, OmsReceiverInfoParam } from '@/types/order'
import { getErrorMessage } from '@/utils/errorBoundary'

type Translate = ReturnType<typeof useI18n>['t']
type Router = ReturnType<typeof useRouter>
type Route = ReturnType<typeof useRoute>

function createOrderDetailState() {
  return {
    id: ref<number>(),
    order: ref<OmsOrderDetail>({} as OmsOrderDetail),
    receiverDialogVisible: ref(false),
    receiverInfo: ref<OmsReceiverInfoParam>({} as OmsReceiverInfoParam),
    selectedRegions: ref<string[]>([]),
    moneyDialogVisible: ref(false),
    moneyInfo: ref({ orderId: 0, freightAmount: 0, discountAmount: 0, status: 0 }),
    closeDialogVisible: ref(false),
    closeInfo: ref({ note: '', id: 0 }),
    markOrderDialogVisible: ref(false),
    markInfo: ref({ id: 0, note: '' }),
    logisticsDialogVisible: ref(false)
  }
}

type OrderDetailState = ReturnType<typeof createOrderDetailState>

async function initializeOrderDetail(state: OrderDetailState, route: Route, router: Router, t: Translate, refreshOrder: () => Promise<void>) {
  const routeId = route.query.id
  const parsedId = typeof routeId === 'string' && /^\d+$/.test(routeId) ? Number(routeId) : NaN
  if (!Number.isSafeInteger(parsedId) || parsedId <= 0) {
    ElMessage.error(t('message.operationFailed'))
    router.back()
    return
  }
  state.id.value = parsedId
  try {
    await refreshOrder()
  } catch (error: unknown) {
    ElMessage.error(t('message.operationFailed'))
    console.error('Failed to load order detail:', error)
    router.back()
  }
}

function useOrderDetailLoader(state: OrderDetailState, router: Router, t: Translate) {
  const route = useRoute()
  const refreshOrder = async () => {
    if (!state.id.value) return
    const response = await getOrderDetailByIdAPI(state.id.value)
    state.order.value = response.data
  }
  onMounted(() => { void initializeOrderDetail(state, route, router, t, refreshOrder) })
  return { refreshOrder }
}

function parseOrderProductAttributes(value: string) {
  if (!value) return ''
  try {
    const parsed: unknown = JSON.parse(value)
    if (!Array.isArray(parsed)) return value
    return parsed
      .filter((attribute): attribute is { key: string; value: string } =>
        typeof attribute === 'object' && attribute !== null && 'key' in attribute && 'value' in attribute
        && typeof attribute.key === 'string' && typeof attribute.value === 'string'
      )
      .map(attribute => `${attribute.key}:${attribute.value}`)
      .join(';')
  } catch {
    return value
  }
}

function createOrderTextFormatters(t: Translate) {
  return {
    formatNull: (value: string | undefined) => value || t('oms.order.detail.cellNoData'),
    formatLongText: (value: string | undefined) => !value ? t('oms.order.detail.cellNoData') : value.length > 8 ? `${value.substring(0, 8)}...` : value,
    formatProductAttr: parseOrderProductAttributes
  }
}

function createOrderStatusFormatters(t: Translate) {
  const formatPayType = (value: number) => value === 1 ? t('oms.order.detail.payTypeAlipay') : value === 2 ? t('oms.order.detail.payTypeWechat') : t('oms.order.detail.payTypeUnpaid')
  const formatSourceType = (value: number) => value === 1 ? t('oms.order.detail.sourceTypeAPP') : t('oms.order.detail.sourceTypePC')
  const formatOrderType = (value: number) => value === 1 ? t('oms.order.detail.orderTypeFlash') : t('oms.order.detail.orderTypeNormal')
  const formatStatus = (value: number) => {
    const labels: Record<number, string> = {
      1: t('oms.order.detail.statusPendingDeliver'), 2: t('oms.order.detail.statusDelivered'),
      3: t('oms.order.detail.statusCompleted'), 4: t('oms.order.detail.statusClosed'), 5: t('oms.order.detail.statusInvalid')
    }
    return labels[value] || t('oms.order.detail.statusPendingPay')
  }
  const formatPayStatus = (value: number) => value === 0 ? t('oms.order.detail.payStatusUnpaid') : value === 4 ? t('oms.order.detail.payStatusRefunded') : t('oms.order.detail.payStatusPaid')
  const formatDeliverStatus = (value: number) => value === 0 || value === 1 ? t('oms.order.detail.deliverStatusNotDelivered') : t('oms.order.detail.deliverStatusDelivered')
  const formatStepStatus = (value: number) => value >= 1 && value <= 3 ? value + 1 : 1
  return { formatPayType, formatSourceType, formatOrderType, formatStatus, formatPayStatus, formatDeliverStatus, formatStepStatus }
}

function useOrderDetailFormatters(t: Translate) {
  const formatAddress = (value: OmsOrder) => [value.receiverProvince, value.receiverCity, value.receiverRegion, value.receiverDetailAddress].filter(Boolean).join('  ')
  return { ...createOrderTextFormatters(t), ...createOrderStatusFormatters(t), formatAddress }
}

function confirmOrderAction(message: string, t: Translate) {
  return ElMessageBox.confirm(message, t('oms.order.detail.confirmTitle'), {
    confirmButtonText: t('common.confirmText'), cancelButtonText: t('common.cancelText'), type: 'warning'
  })
}

function handleOrderActionError(error: unknown, t: Translate) {
  if (error !== 'cancel' && error !== 'close') ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
}

function onSelectOrderRegion(state: OrderDetailState) {
  state.receiverInfo.value.receiverProvince = state.selectedRegions.value[0]
  state.receiverInfo.value.receiverCity = state.selectedRegions.value[1]
  state.receiverInfo.value.receiverRegion = state.selectedRegions.value[2]
}

function showOrderReceiverDialog(state: OrderDetailState) {
  state.receiverDialogVisible.value = true
  state.receiverInfo.value = {
    orderId: state.order.value.id, receiverName: state.order.value.receiverName,
    receiverPhone: state.order.value.receiverPhone, receiverPostCode: state.order.value.receiverPostCode,
    receiverDetailAddress: state.order.value.receiverDetailAddress, receiverProvince: state.order.value.receiverProvince,
    receiverCity: state.order.value.receiverCity, receiverRegion: state.order.value.receiverRegion, status: state.order.value.status
  }
  state.selectedRegions.value = [state.receiverInfo.value.receiverProvince!, state.receiverInfo.value.receiverCity!, state.receiverInfo.value.receiverRegion!]
}

async function updateOrderReceiverInfo(state: OrderDetailState, refreshOrder: () => Promise<void>, t: Translate) {
  try {
    await confirmOrderAction(t('oms.order.detail.msgModifyReceiverConfirm'), t)
    await orderUpdateReceiverInfoAPI(state.receiverInfo.value)
    state.receiverDialogVisible.value = false
    ElMessage.success(t('oms.order.detail.msgModifySuccess'))
    await refreshOrder()
  } catch (error: unknown) {
    handleOrderActionError(error, t)
  }
}

function createReceiverActions(state: OrderDetailState, refreshOrder: () => Promise<void>, t: Translate) {
  return {
    onSelectRegionChange: () => onSelectOrderRegion(state),
    showUpdateReceiverDialog: () => showOrderReceiverDialog(state),
    handleUpdateReceiverInfo: () => updateOrderReceiverInfo(state, refreshOrder, t)
  }
}

function showOrderMoneyDialog(state: OrderDetailState) {
  state.moneyDialogVisible.value = true
  state.moneyInfo.value = {
    orderId: state.order.value.id, freightAmount: state.order.value.freightAmount,
    discountAmount: state.order.value.discountAmount, status: state.order.value.status
  }
}

async function updateOrderMoneyInfo(state: OrderDetailState, refreshOrder: () => Promise<void>, t: Translate) {
  try {
    await confirmOrderAction(t('oms.order.detail.msgModifyMoneyConfirm'), t)
    await orderUpdateMoneyInfoAPI(state.moneyInfo.value)
    state.moneyDialogVisible.value = false
    ElMessage.success(t('oms.order.detail.msgModifySuccess'))
    await refreshOrder()
  } catch (error: unknown) {
    handleOrderActionError(error, t)
  }
}

function createMoneyActions(state: OrderDetailState, refreshOrder: () => Promise<void>, t: Translate) {
  return {
    showUpdateMoneyDialog: () => showOrderMoneyDialog(state),
    handleUpdateMoneyInfo: () => updateOrderMoneyInfo(state, refreshOrder, t)
  }
}

function createCloseOrderActions(state: OrderDetailState, refreshOrder: () => Promise<void>, t: Translate) {
  const showCloseOrderDialog = () => {
    state.closeDialogVisible.value = true
    state.closeInfo.value = { note: '', id: state.id.value! }
  }
  const handleCloseOrder = async () => {
    try {
      await confirmOrderAction(t('oms.order.detail.msgCloseOrderConfirm'), t)
      await orderUpdateCloseAPI({ ids: state.closeInfo.value.id.toString(), note: state.closeInfo.value.note })
      state.closeDialogVisible.value = false
      ElMessage.success(t('oms.order.detail.msgCloseSuccess'))
      await refreshOrder()
    } catch (error: unknown) {
      handleOrderActionError(error, t)
    }
  }
  return { showCloseOrderDialog, handleCloseOrder }
}

function createMarkOrderActions(state: OrderDetailState, refreshOrder: () => Promise<void>, t: Translate) {
  const showMarkOrderDialog = () => {
    state.markOrderDialogVisible.value = true
    state.markInfo.value = { id: state.id.value!, note: '' }
  }
  const handleMarkOrder = async () => {
    try {
      await confirmOrderAction(t('oms.order.detail.msgMarkOrderConfirm'), t)
      await orderUpdateNoteAPI({ id: state.markInfo.value.id, note: state.markInfo.value.note, status: state.order.value.status })
      state.markOrderDialogVisible.value = false
      ElMessage.success(t('oms.order.detail.msgMarkSuccess'))
      await refreshOrder()
    } catch (error: unknown) {
      handleOrderActionError(error, t)
    }
  }
  return { showMarkOrderDialog, handleMarkOrder }
}

function createOrderDeleteActions(state: OrderDetailState, router: Router, t: Translate) {
  const handleDeleteOrder = async () => {
    try {
      await confirmOrderAction(t('oms.order.detail.msgDeleteOrderConfirm'), t)
      await orderDeleteByIdsAPI({ ids: state.id.value!.toString() })
      ElMessage.success({ message: t('oms.order.detail.msgDeleteSuccess'), duration: 1000 })
      router.back()
    } catch (error: unknown) {
      handleOrderActionError(error, t)
    }
  }
  return { handleDeleteOrder }
}

function createOrderLogisticsActions(state: OrderDetailState) {
  return { showLogisticsDialog: () => { state.logisticsDialogVisible.value = true } }
}

function useOrderDetailActions(state: OrderDetailState, refreshOrder: () => Promise<void>, router: Router, t: Translate) {
  return {
    ...createReceiverActions(state, refreshOrder, t),
    ...createMoneyActions(state, refreshOrder, t),
    ...createCloseOrderActions(state, refreshOrder, t),
    ...createMarkOrderActions(state, refreshOrder, t),
    ...createOrderDeleteActions(state, router, t),
    ...createOrderLogisticsActions(state)
  }
}

export function useOrderDetail() {
  const { t } = useI18n()
  const router = useRouter()
  const state = createOrderDetailState()
  const { refreshOrder } = useOrderDetailLoader(state, router, t)
  const formatters = useOrderDetailFormatters(t)
  const actions = useOrderDetailActions(state, refreshOrder, router, t)
  return {
    order: state.order, receiverDialogVisible: state.receiverDialogVisible, receiverInfo: state.receiverInfo,
    selectedRegions: state.selectedRegions, moneyDialogVisible: state.moneyDialogVisible, moneyInfo: state.moneyInfo,
    closeDialogVisible: state.closeDialogVisible, closeInfo: state.closeInfo, markOrderDialogVisible: state.markOrderDialogVisible,
    markInfo: state.markInfo, logisticsDialogVisible: state.logisticsDialogVisible, ...formatters, ...actions
  }
}
