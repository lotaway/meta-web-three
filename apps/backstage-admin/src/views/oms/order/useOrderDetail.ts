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

export function useOrderDetail() {
  const { t } = useI18n()
  const router = useRouter()
  const route = useRoute()
  const id = ref<number>()
  const order = ref<OmsOrderDetail>({} as OmsOrderDetail)
  const receiverDialogVisible = ref(false)
  const receiverInfo = ref<OmsReceiverInfoParam>({} as OmsReceiverInfoParam)
  const selectedRegions = ref<string[]>([])
  const moneyDialogVisible = ref(false)
  const moneyInfo = ref({ orderId: 0, freightAmount: 0, discountAmount: 0, status: 0 })
  const closeDialogVisible = ref(false)
  const closeInfo = ref({ note: '', id: 0 })
  const markOrderDialogVisible = ref(false)
  const markInfo = ref({ id: 0, note: '' })
  const logisticsDialogVisible = ref(false)

  const refreshOrder = async () => {
    if (!id.value) return
    const response = await getOrderDetailByIdAPI(id.value)
    order.value = response.data
  }

  onMounted(async () => {
    const routeId = route.query.id
    const parsedId = typeof routeId === 'string' && /^\\d+$/.test(routeId) ? Number(routeId) : NaN
    if (!Number.isSafeInteger(parsedId) || parsedId <= 0) {
      ElMessage.error(t('message.operationFailed'))
      router.back()
      return
    }
    id.value = parsedId
    try {
      await refreshOrder()
    } catch (error: unknown) {
      ElMessage.error(t('message.operationFailed'))
      console.error('Failed to load order detail:', error)
      router.back()
    }
  })

  const formatNull = (value: string | undefined) => value || t('oms.order.detail.cellNoData')

  const formatLongText = (value: string | undefined) => {
    if (!value) return t('oms.order.detail.cellNoData')
    return value.length > 8 ? value.substring(0, 8) + '...' : value
  }

  const formatPayType = (value: number) => {
    if (value === 1) return t('oms.order.detail.payTypeAlipay')
    if (value === 2) return t('oms.order.detail.payTypeWechat')
    return t('oms.order.detail.payTypeUnpaid')
  }

  const formatSourceType = (value: number) => value === 1
    ? t('oms.order.detail.sourceTypeAPP')
    : t('oms.order.detail.sourceTypePC')

  const formatOrderType = (value: number) => value === 1
    ? t('oms.order.detail.orderTypeFlash')
    : t('oms.order.detail.orderTypeNormal')

  const formatAddress = (value: OmsOrder) => [
    value.receiverProvince,
    value.receiverCity,
    value.receiverRegion,
    value.receiverDetailAddress
  ].filter(Boolean).join('  ')

  const formatStatus = (value: number) => {
    if (value === 1) return t('oms.order.detail.statusPendingDeliver')
    if (value === 2) return t('oms.order.detail.statusDelivered')
    if (value === 3) return t('oms.order.detail.statusCompleted')
    if (value === 4) return t('oms.order.detail.statusClosed')
    if (value === 5) return t('oms.order.detail.statusInvalid')
    return t('oms.order.detail.statusPendingPay')
  }

  const formatPayStatus = (value: number) => {
    if (value === 0) return t('oms.order.detail.payStatusUnpaid')
    if (value === 4) return t('oms.order.detail.payStatusRefunded')
    return t('oms.order.detail.payStatusPaid')
  }

  const formatDeliverStatus = (value: number) => value === 0 || value === 1
    ? t('oms.order.detail.deliverStatusNotDelivered')
    : t('oms.order.detail.deliverStatusDelivered')

  const formatProductAttr = (value: string) => {
    if (!value) return ''
    try {
      const parsed: unknown = JSON.parse(value)
      if (!Array.isArray(parsed)) return value
      return parsed
        .filter((attribute): attribute is { key: string; value: string } =>
          typeof attribute === 'object' &&
          attribute !== null &&
          'key' in attribute &&
          'value' in attribute &&
          typeof attribute.key === 'string' &&
          typeof attribute.value === 'string'
        )
        .map(attribute => `${attribute.key}:${attribute.value}`)
        .join(';')
    } catch {
      return value
    }
  }

  const formatStepStatus = (value: number) => {
    if (value === 1) return 2
    if (value === 2) return 3
    if (value === 3) return 4
    return 1
  }

  const onSelectRegionChange = () => {
    receiverInfo.value.receiverProvince = selectedRegions.value[0]
    receiverInfo.value.receiverCity = selectedRegions.value[1]
    receiverInfo.value.receiverRegion = selectedRegions.value[2]
  }

  const showUpdateReceiverDialog = () => {
    receiverDialogVisible.value = true
    receiverInfo.value = {
      orderId: order.value.id,
      receiverName: order.value.receiverName,
      receiverPhone: order.value.receiverPhone,
      receiverPostCode: order.value.receiverPostCode,
      receiverDetailAddress: order.value.receiverDetailAddress,
      receiverProvince: order.value.receiverProvince,
      receiverCity: order.value.receiverCity,
      receiverRegion: order.value.receiverRegion,
      status: order.value.status
    }
    selectedRegions.value = [
      receiverInfo.value.receiverProvince!,
      receiverInfo.value.receiverCity!,
      receiverInfo.value.receiverRegion!
    ]
  }

  const confirmAction = (message: string) => ElMessageBox.confirm(message, t('oms.order.detail.confirmTitle'), {
    confirmButtonText: t('common.confirmText'),
    cancelButtonText: t('common.cancelText'),
    type: 'warning'
  })

  const handleActionError = (error: unknown) => {
    if (error !== 'cancel' && error !== 'close') {
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }

  const handleUpdateReceiverInfo = async () => {
    try {
      await confirmAction(t('oms.order.detail.msgModifyReceiverConfirm'))
      await orderUpdateReceiverInfoAPI(receiverInfo.value)
      receiverDialogVisible.value = false
      ElMessage.success(t('oms.order.detail.msgModifySuccess'))
      await refreshOrder()
    } catch (error: unknown) {
      handleActionError(error)
    }
  }

  const showUpdateMoneyDialog = () => {
    moneyDialogVisible.value = true
    moneyInfo.value = {
      orderId: order.value.id,
      freightAmount: order.value.freightAmount,
      discountAmount: order.value.discountAmount,
      status: order.value.status
    }
  }

  const handleUpdateMoneyInfo = async () => {
    try {
      await confirmAction(t('oms.order.detail.msgModifyMoneyConfirm'))
      await orderUpdateMoneyInfoAPI(moneyInfo.value)
      moneyDialogVisible.value = false
      ElMessage.success(t('oms.order.detail.msgModifySuccess'))
      await refreshOrder()
    } catch (error: unknown) {
      handleActionError(error)
    }
  }

  const showCloseOrderDialog = () => {
    closeDialogVisible.value = true
    closeInfo.value = { note: '', id: id.value! }
  }

  const handleCloseOrder = async () => {
    try {
      await confirmAction(t('oms.order.detail.msgCloseOrderConfirm'))
      await orderUpdateCloseAPI({ ids: closeInfo.value.id.toString(), note: closeInfo.value.note })
      closeDialogVisible.value = false
      ElMessage.success(t('oms.order.detail.msgCloseSuccess'))
      await refreshOrder()
    } catch (error: unknown) {
      handleActionError(error)
    }
  }

  const showMarkOrderDialog = () => {
    markOrderDialogVisible.value = true
    markInfo.value = { id: id.value!, note: '' }
  }

  const handleMarkOrder = async () => {
    try {
      await confirmAction(t('oms.order.detail.msgMarkOrderConfirm'))
      await orderUpdateNoteAPI({ id: markInfo.value.id, note: markInfo.value.note, status: order.value.status })
      markOrderDialogVisible.value = false
      ElMessage.success(t('oms.order.detail.msgMarkSuccess'))
      await refreshOrder()
    } catch (error: unknown) {
      handleActionError(error)
    }
  }

  const handleDeleteOrder = async () => {
    try {
      await confirmAction(t('oms.order.detail.msgDeleteOrderConfirm'))
      await orderDeleteByIdsAPI({ ids: id.value!.toString() })
      ElMessage.success({ message: t('oms.order.detail.msgDeleteSuccess'), duration: 1000 })
      router.back()
    } catch (error: unknown) {
      handleActionError(error)
    }
  }

  const showLogisticsDialog = () => {
    logisticsDialogVisible.value = true
  }

  return {
    order,
    receiverDialogVisible,
    receiverInfo,
    selectedRegions,
    moneyDialogVisible,
    moneyInfo,
    closeDialogVisible,
    closeInfo,
    markOrderDialogVisible,
    markInfo,
    logisticsDialogVisible,
    formatNull,
    formatLongText,
    formatPayType,
    formatSourceType,
    formatOrderType,
    formatAddress,
    formatStatus,
    formatPayStatus,
    formatDeliverStatus,
    formatProductAttr,
    formatStepStatus,
    onSelectRegionChange,
    showUpdateReceiverDialog,
    handleUpdateReceiverInfo,
    showUpdateMoneyDialog,
    handleUpdateMoneyInfo,
    showCloseOrderDialog,
    handleCloseOrder,
    showMarkOrderDialog,
    handleMarkOrder,
    handleDeleteOrder,
    showLogisticsDialog
  }
}
