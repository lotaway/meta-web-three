import { ElMessage, ElMessageBox } from 'element-plus'
import { computed, ref, onMounted, onBeforeUnmount } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import {
  getScheduleOrderListAPI,
  getOverdueOrdersAPI,
  runForwardScheduleAPI,
  runBackwardScheduleAPI,
  startOrderAPI,
  completeOrderAPI,
  cancelOrderAPI,
  addOperationsAPI,
  getResourceListAPI,
  createResourceAPI,
  updateResourceAPI,
  deleteResourceAPI,
  type ScheduleOrder,
  type ScheduleResult,
  type ScheduleResource,
  type OperationRequest,
  type ResourceType,
  type ResourceStatus,
} from '@/apis/scheduling'

export function useScheduling() {
const { t } = useI18n()
const router = useRouter()

const activeTab = ref('orders')
const listLoading = ref(false)
const resourceLoading = ref(false)
let disposed = false
let listRequestId = 0
let overdueRequestId = 0
let resourceRequestId = 0

const listQuery = ref<{
  scheduleNo: string
  status: ScheduleOrder['status'] | ''
  workshopId: string
  page: number
  pageSize: number
}>({
  scheduleNo: '',
  status: '',
  workshopId: '',
  page: 1,
  pageSize: 10,
})

const orderList = ref<ScheduleOrder[]>([])
const filteredOrders = computed(() => orderList.value.filter(order => {
  const scheduleNo = listQuery.value.scheduleNo.trim().toLowerCase()
  return !scheduleNo || order.scheduleNo.toLowerCase().includes(scheduleNo)
}))
const total = computed(() => filteredOrders.value.length)
const pagedOrderList = computed(() => {
  const start = (listQuery.value.page - 1) * listQuery.value.pageSize
  return filteredOrders.value.slice(start, start + listQuery.value.pageSize)
})
const overdueOrders = ref<ScheduleOrder[]>([])
const resourceList = ref<ScheduleResource[]>([])
const lastResult = ref<ScheduleResult | null>(null)
const schedulingForward = ref(false)
const schedulingBackward = ref(false)

const statusOptions = [
  { value: 'PENDING', label: 'mes.scheduling.statusPENDING' },
  { value: 'SCHEDULED', label: 'mes.scheduling.statusSCHEDULED' },
  { value: 'IN_PROGRESS', label: 'mes.scheduling.statusIN_PROGRESS' },
  { value: 'COMPLETED', label: 'mes.scheduling.statusCOMPLETED' },
  { value: 'DELAYED', label: 'mes.scheduling.statusDELAYED' },
  { value: 'CANCELLED', label: 'mes.scheduling.statusCANCELLED' },
]

const resourceTypeOptions = computed<Array<{ value: ResourceType; label: string }>>(() => [
  { value: 'EQUIPMENT', label: t('mes.scheduling.resourceTypeEQUIPMENT') },
  { value: 'WORK_CENTER', label: t('mes.scheduling.resourceTypeWORK_CENTER') },
  { value: 'LABOR', label: t('mes.scheduling.resourceTypeLABOR') },
  { value: 'TOOL', label: t('mes.scheduling.resourceTypeTOOL') },
])
const resourceStatusOptions = computed<Array<{ value: ResourceStatus; label: string }>>(() => [
  { value: 'AVAILABLE', label: t('mes.scheduling.resourceStatusAVAILABLE') },
  { value: 'OCCUPIED', label: t('mes.scheduling.resourceStatusOCCUPIED') },
  { value: 'MAINTENANCE', label: t('mes.scheduling.resourceStatusMAINTENANCE') },
  { value: 'OFFLINE', label: t('mes.scheduling.resourceStatusOFFLINE') },
])

const resultTitle = ref('')
const resultType = ref<'success' | 'warning' | 'error'>('success')

const opsDialogVisible = ref(false)
const opsForm = ref<{ operations: OperationRequest[]; orderId: number | null }>({
  operations: [],
  orderId: null,
})
const opsSubmitting = ref(false)

const resourceDialogVisible = ref(false)
const resourceForm = ref<{
  id?: number
  resourceCode: string
  resourceName: string
  resourceType: ResourceType
  workshopId: string
  capacityPerShift: number
  description: string
  status: ResourceStatus
}>({
  resourceCode: '',
  resourceName: '',
  resourceType: 'EQUIPMENT',
  workshopId: '',
  capacityPerShift: 0,
  description: '',
  status: 'AVAILABLE',
})
const resourceSubmitting = ref(false)

function getStatusType(status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    PENDING: 'info', SCHEDULED: 'primary', IN_PROGRESS: 'warning',
    COMPLETED: 'success', DELAYED: 'danger', CANCELLED: 'info',
  }
  return map[status] || 'info'
}

function getPriorityType(p: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    LOW: 'info', NORMAL: 'primary', HIGH: 'warning', URGENT: 'danger',
  }
  return map[p] || 'info'
}

function getOpStatusType(s: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    PENDING: 'info', SCHEDULED: 'primary', IN_PROGRESS: 'warning',
    COMPLETED: 'success', BLOCKED: 'danger',
  }
  return map[s] || 'info'
}

function getResourceStatusType(s: string): 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'success' | 'warning' | 'info' | 'danger'> = {
    AVAILABLE: 'success', OCCUPIED: 'warning', MAINTENANCE: 'info', OFFLINE: 'danger',
  }
  return map[s] || 'info'
}

function formatDateTime(dateStr: string) {
  if (!dateStr) return '-'
  const d = new Date(dateStr)
  return d.toLocaleString()
}

function formatDate(dateStr: string) {
  if (!dateStr) return '-'
  return new Date(dateStr).toLocaleDateString()
}

async function getList() {
  if (disposed) return
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const params: { status?: ScheduleOrder['status']; workshopId?: string } = {}
    if (listQuery.value.status) params.status = listQuery.value.status
    if (listQuery.value.workshopId) params.workshopId = listQuery.value.workshopId
    const res = await getScheduleOrderListAPI(params)
    if (!disposed && requestId === listRequestId) orderList.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === listRequestId) {
      console.error('Failed to load schedule orders:', error)
      ElMessage.error(t('mes.scheduling.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

async function loadOverdue() {
  if (disposed) return
  const requestId = ++overdueRequestId
  try {
    const res = await getOverdueOrdersAPI()
    if (!disposed && requestId === overdueRequestId) overdueOrders.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === overdueRequestId) {
      console.error('Failed to load overdue schedule orders:', error)
      ElMessage.error(t('mes.scheduling.loadFailed'))
    }
  }
}

async function loadResources() {
  if (disposed) return
  const requestId = ++resourceRequestId
  resourceLoading.value = true
  try {
    const res = await getResourceListAPI()
    if (!disposed && requestId === resourceRequestId) resourceList.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === resourceRequestId) {
      console.error('Failed to load scheduling resources:', error)
      ElMessage.error(t('mes.scheduling.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === resourceRequestId) resourceLoading.value = false
  }
}

function handleFilter() {
  listQuery.value.page = 1
  getList()
}

function handleCreate() {
  router.push({ name: 'schedulingForm' })
}

function handleView(row: ScheduleOrder) {
  router.push({ name: 'schedulingDetail', query: { id: row.id } })
}

function handleAddOps(row: ScheduleOrder) {
  if (!row.id) {
    ElMessage.error(t('common.operationFailed'))
    return
  }
  opsForm.value = { operations: [], orderId: row.id }
  opsDialogVisible.value = true
}

function addOperation() {
  opsForm.value.operations.push({
    operationCode: '',
    operationName: '',
    resourceCode: '',
    resourceName: '',
    setupTimeMinutes: 0,
    processingTimeMinutes: 10,
    teardownTimeMinutes: 0,
  })
}

function removeOperation(idx: number) {
  opsForm.value.operations.splice(idx, 1)
}

async function submitOperations() {
  if (!opsForm.value.orderId || opsForm.value.operations.length === 0) {
    ElMessage.warning(t('mes.scheduling.noOperationsWarning'))
    return
  }
  opsSubmitting.value = true
  try {
    await addOperationsAPI(opsForm.value.orderId, opsForm.value.operations)
    ElMessage.success(t('mes.scheduling.opsAdded'))
    opsDialogVisible.value = false
    getList()
  } catch (error: unknown) {
    console.error('Failed to add schedule operations:', error)
    ElMessage.error(t('mes.scheduling.opsAddFailed'))
  } finally {
    opsSubmitting.value = false
  }
}

async function runForwardSchedule() {
  const workshopId = listQuery.value.workshopId
  if (!workshopId) {
    ElMessage.warning(t('mes.scheduling.workshopRequired'))
    return
  }
  schedulingForward.value = true
  try {
    const res = await runForwardScheduleAPI(workshopId)
    lastResult.value = res.data
    resultTitle.value = res.data.status === 'SUCCESS'
      ? t('mes.scheduling.scheduleSuccess') : res.data.status === 'PARTIAL'
        ? t('mes.scheduling.schedulePartial') : t('mes.scheduling.scheduleFailed')
    resultType.value = res.data.status === 'SUCCESS' ? 'success'
      : res.data.status === 'PARTIAL' ? 'warning' : 'error'
    getList()
    loadResources()
  } catch (error: unknown) {
    console.error('Failed to run schedule:', error)
    ElMessage.error(t('mes.scheduling.scheduleRunFailed'))
  } finally {
    schedulingForward.value = false
  }
}

async function runBackwardSchedule() {
  const workshopId = listQuery.value.workshopId
  if (!workshopId) {
    ElMessage.warning(t('mes.scheduling.workshopRequired'))
    return
  }
  schedulingBackward.value = true
  try {
    const res = await runBackwardScheduleAPI(workshopId)
    lastResult.value = res.data
    resultTitle.value = res.data.status === 'SUCCESS'
      ? t('mes.scheduling.scheduleSuccess') : res.data.status === 'PARTIAL'
        ? t('mes.scheduling.schedulePartial') : t('mes.scheduling.scheduleFailed')
    resultType.value = res.data.status === 'SUCCESS' ? 'success'
      : res.data.status === 'PARTIAL' ? 'warning' : 'error'
    getList()
    loadResources()
  } catch (error: unknown) {
    console.error('Failed to run schedule:', error)
    ElMessage.error(t('mes.scheduling.scheduleRunFailed'))
  } finally {
    schedulingBackward.value = false
  }
}

async function handleStart(row: ScheduleOrder) {
  const id = row.id
  if (!id) return
  try {
    await ElMessageBox.confirm(t('mes.scheduling.confirmStart'), t('common.warning'),
      { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'info' })
    await startOrderAPI(id)
    ElMessage.success(t('mes.scheduling.startSuccess'))
    getList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to update schedule order:', error)
      ElMessage.error(t('common.operationFailed'))
    }
  }
}

async function handleComplete(row: ScheduleOrder) {
  const id = row.id
  if (!id) return
  try {
    await ElMessageBox.confirm(t('mes.scheduling.confirmComplete'), t('common.warning'),
      { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'info' })
    await completeOrderAPI(id)
    ElMessage.success(t('mes.scheduling.completeSuccess'))
    getList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to update schedule order:', error)
      ElMessage.error(t('common.operationFailed'))
    }
  }
}

async function handleCancel(row: ScheduleOrder) {
  const id = row.id
  if (!id) return
  try {
    await ElMessageBox.confirm(t('mes.scheduling.confirmCancel'), t('common.warning'),
      { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' })
    await cancelOrderAPI(id)
    ElMessage.success(t('mes.scheduling.cancelSuccess'))
    getList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to cancel schedule order:', error)
      ElMessage.error(t('common.operationFailed'))
    }
  }
}

function handleCreateResource() {
  resourceForm.value = {
    resourceCode: '',
    resourceName: '',
    resourceType: 'EQUIPMENT',
    workshopId: '',
    capacityPerShift: 0,
    description: '',
    status: 'AVAILABLE',
  }
  resourceDialogVisible.value = true
}

function handleEditResource(row: ScheduleResource) {
  resourceForm.value = {
    id: row.id,
    resourceCode: row.resourceCode,
    resourceName: row.resourceName,
    resourceType: row.resourceType,
    workshopId: row.workshopId,
    capacityPerShift: row.capacityPerShift || 0,
    description: row.description || '',
    status: row.status,
  }
  resourceDialogVisible.value = true
}

async function handleDeleteResource(row: ScheduleResource) {
  if (!row.id) return
  try {
    await ElMessageBox.confirm(t('mes.scheduling.confirmDeleteResource'), t('common.warning'),
      { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' })
    await deleteResourceAPI(row.id)
    ElMessage.success(t('common.deleteSuccess'))
    loadResources()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete scheduling resource:', error)
      ElMessage.error(t('common.operationFailed'))
    }
  }
}

async function submitResource() {
  if (!resourceForm.value.resourceCode || !resourceForm.value.resourceName || !resourceForm.value.workshopId) {
    ElMessage.warning(resourceForm.value.workshopId ? t('mes.scheduling.resourceRequired') : t('mes.scheduling.workshopRequired'))
    return
  }
  resourceSubmitting.value = true
  try {
    if (resourceForm.value.id) {
      await updateResourceAPI(resourceForm.value.id, {
        resourceName: resourceForm.value.resourceName,
        capacityPerShift: resourceForm.value.capacityPerShift,
        status: resourceForm.value.status,
        description: resourceForm.value.description,
      })
      ElMessage.success(t('mes.scheduling.updateResourceSuccess'))
    } else {
      await createResourceAPI({
        resourceCode: resourceForm.value.resourceCode,
        resourceName: resourceForm.value.resourceName,
        resourceType: resourceForm.value.resourceType,
        workshopId: resourceForm.value.workshopId,
        capacityPerShift: resourceForm.value.capacityPerShift,
        description: resourceForm.value.description,
      })
      ElMessage.success(t('mes.scheduling.createResourceSuccess'))
    }
    resourceDialogVisible.value = false
    await loadResources()
  } catch (error: unknown) {
    console.error('Failed to save scheduling resource:', error)
    ElMessage.error(t('common.submitFailed'))
  } finally {
    resourceSubmitting.value = false
  }
}

onMounted(() => {
  getList()
  loadOverdue()
  loadResources()
})

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  overdueRequestId += 1
  resourceRequestId += 1
})

  return {
    activeTab,
    listLoading,
    resourceLoading,
    total,
    listQuery,
    pagedOrderList,
    overdueOrders,
    resourceList,
    lastResult,
    schedulingForward,
    schedulingBackward,
    statusOptions,
    resourceTypeOptions,
    resourceStatusOptions,
    resultTitle,
    resultType,
    opsDialogVisible,
    opsForm,
    opsSubmitting,
    resourceDialogVisible,
    resourceForm,
    resourceSubmitting,
    getStatusType,
    getPriorityType,
    getOpStatusType,
    getResourceStatusType,
    formatDateTime,
    formatDate,
    getList,
    handleFilter,
    handleCreate,
    handleView,
    handleAddOps,
    addOperation,
    removeOperation,
    submitOperations,
    runForwardSchedule,
    runBackwardSchedule,
    handleStart,
    handleComplete,
    handleCancel,
    handleCreateResource,
    handleEditResource,
    handleDeleteResource,
    submitResource
  }
}
